# coding=utf-8

import os
import cv2
import json, re, random, en_vectors_web_lg
import numpy as np
import torch
import torch.utils.data as Data
import torch.distributed as dist
from torch.utils.data.distributed import DistributedSampler
from torch.utils.data import DataLoader
from torchvision.transforms import transforms
from utils.utils import label2yolobox
import pdb
import ast

def get_valid_triples(spatial_ref):
    spatial_refs = None  # 初始化变量
    try:
        spatial_refs = ast.literal_eval(spatial_ref)    # 要求传入一个字符串。如果传入的是其他类型（如整数、列表、字典等），则会抛出 TypeError。
    except Exception as e:
        list_strs = re.findall(r'\[.*?\]', spatial_ref) # 提取并修正可能的列表结构
        for list_str in list_strs:
            try:
                # 更全面的字符串修复
                list_str_fixed = list_str
                
                # 改进的修复逻辑：先处理引号，再处理 <img> 标签
                def fix_quotes(match):
                    content = match.group(1)
                    # 使用更智能的分割方法，避免破坏已有的引号
                    parts = []
                    current_part = ""
                    in_quotes = False
                    quote_char = None
                    
                    for char in content:
                        if char in ['"', "'"] and not in_quotes:
                            in_quotes = True
                            quote_char = char
                            current_part += char
                        elif char == quote_char and in_quotes:
                            in_quotes = False
                            current_part += char
                            quote_char = None
                        elif char == ',' and not in_quotes:
                            parts.append(current_part.strip())
                            current_part = ""
                        else:
                            current_part += char
                    
                    # 添加最后一个部分
                    if current_part.strip():
                        parts.append(current_part.strip())
                    
                    # 修复每个部分
                    fixed_parts = []
                    for part in parts:
                        part = part.strip()
                        # 如果已经有引号，保持不变
                        if (part.startswith('"') and part.endswith('"')) or \
                           (part.startswith("'") and part.endswith("'")):
                            fixed_parts.append(part)
                        else:
                            # 否则添加引号
                            fixed_parts.append(f'"{part}"')
                    
                    return '[' + ', '.join(fixed_parts) + ']'
                
                # 1. 先修复引号问题
                list_str_fixed = re.sub(r'\[(.*?)\]', fix_quotes, list_str_fixed)
                # 2. 再处理 <img> 标签（确保没有被引号包围的 <img>）
                list_str_fixed = re.sub(r'(?<!")<img>(?!")', r'"<img>"', list_str_fixed)
                
                # 使用 ast.literal_eval 而不是 json.loads
                spatial_refs = ast.literal_eval(list_str_fixed)
                break  # 成功解析后跳出循环
                
            except Exception as e2:
                print(f"Sub-error: {e2}")
                print(f"list_str:\n{list_str}")
                continue
    return spatial_refs


class RefCOCODataSet(Data.Dataset):
    def __init__(self, __C,split, ref_pth=None):
        super(RefCOCODataSet, self).__init__()
        self.__C = __C
        self.split=split
        assert  __C.DATASET in ['refcoco', 'refcoco+', 'refcocog','referit']
        
        if not ref_pth:
            stat_refs_list=json.load(open(__C.ANN_PATH[__C.DATASET], 'r'))
        else:
            stat_refs_list=json.load(open(ref_pth, 'r'))
        total_refs_list=[]
        self.ques_list = []
        splits=split.split('+')
        self.refs_anno=[]
        
        for split_ in splits:
            self.refs_anno+= stat_refs_list[split_]
        refs=[]
        for split in stat_refs_list:
            for ann in stat_refs_list[split]:
                for ref in ann['refs']:
                    refs.append(ref)
        for split in total_refs_list:
            for ann in total_refs_list[split]:
                for ref in ann['refs']:
                    refs.append(ref)

        self.image_path=__C.IMAGE_PATH[__C.DATASET]
        self.input_shape=__C.INPUT_SHAPE
        # Define run data size
        self.data_size = len(self.refs_anno)

        print(' ========== Dataset size:', self.data_size)
        # ------------------------
        # ---- Data statistic ----
        # ------------------------
        # Tokenize
        self.token_to_ix,self.ix_to_token, self.pretrained_emb, max_token = self.tokenize(stat_refs_list, __C.USE_GLOVE)
        self.token_size = self.token_to_ix.__len__()
        print(' ========== Question token vocab size:', self.token_size)

        self.max_token = __C.MAX_TOKEN
        if self.max_token == -1:
            self.max_token = max_token
        print('Max token length:', max_token, 'Trimmed to:', self.max_token)
        print('Finished!')
        print('')

        self.candidate_transforms ={}
        self.transforms=transforms.Compose([transforms.ToTensor(), transforms.Normalize(__C.MEAN, __C.STD)])
        self.reverse_position_map = {
            "top_left": (0, 0),
            "top_right": (2, 0),
            "bottom_left": (0, 2),
            "bottom_right": (2, 2),
            "top": (1, 0),
            "left": (0, 1),
            "middle": (1, 1),
            "right": (2, 1),
            "bottom": (1, 2),
            "None": (-1, -1)}



    def tokenize(self, stat_refs_list, use_glove):
        token_to_ix = {
            'PAD': 0,
            'UNK': 1,
            'CLS': 2,
        }

        spacy_tool = None
        pretrained_emb = []
        if use_glove:
            spacy_tool = en_vectors_web_lg.load()
            pretrained_emb.append(spacy_tool('PAD').vector)
            pretrained_emb.append(spacy_tool('UNK').vector)
            pretrained_emb.append(spacy_tool('CLS').vector)

        max_token = 0

        for split in stat_refs_list:
            for ann in stat_refs_list[split]:
                for ref in ann['refs']:
                    words = re.sub(
                        r"([.,'!?\"()*#:;])",
                        '',
                        ref.lower()
                    ).replace('-', ' ').replace('/', ' ').split()

                    if len(words) > max_token:
                        max_token = len(words)

                    for word in words:
                        if word not in token_to_ix:
                            token_to_ix[word] = len(token_to_ix)
                            if use_glove:
                                pretrained_emb.append(spacy_tool(word).vector)

        pretrained_emb = np.array(pretrained_emb)
        ix_to_token={}
        for item in token_to_ix:
            ix_to_token[token_to_ix[item]]=item

        return token_to_ix, ix_to_token,pretrained_emb, max_token


    def proc_ref(self, ref, token_to_ix, max_token):
        ques_ix = np.zeros(max_token, np.int64)

        words = re.sub(
            r"([.,'!?\"()*#:;])",
            '',
            ref.lower()
        ).replace('-', ' ').replace('/', ' ').split()

        for ix, word in enumerate(words):
            if word in token_to_ix:
                ques_ix[ix] = token_to_ix[word]
            else:
                ques_ix[ix] = token_to_ix['UNK']

            if ix + 1 == max_token:
                break

        return ques_ix

    # ----------------------------------------------
    # ---- Real-Time Processing Implementations ----
    # ----------------------------------------------

    def load_refs(self, idx):
        refs = self.refs_anno[idx]['refs']
        cat = self.refs_anno[idx]['cat_id']
        random_idx = np.random.choice(len(refs))
        ori_ref = ref = refs[random_idx]
        ref = self.proc_ref(ref, self.token_to_ix, self.max_token)
        spatial_out = (-1, -1)
        spatial_refs = None
        spatial_outputs = self.refs_anno[idx]['spatial_outputs']

        ### tmp
        file_name = self.refs_anno[idx]['file_name']

        ### 一个正常列表
        if isinstance(spatial_outputs, list) and len(spatial_outputs)>random_idx:
            spatial_ref = spatial_outputs[random_idx] ### 要么是null，要么是[]，要么是[[]]
            # print(f"spatial_ref:{spatial_ref}")
            if not spatial_ref or isinstance(spatial_ref, str):
                return ref, spatial_out, cat, file_name, ori_ref
            if isinstance(spatial_ref, list): ###  [[]]
                # 检查是否为空列表
                if len(spatial_ref) == 0:
                    return ref, spatial_out, cat, file_name, ori_ref
                
                # 检查第一个元素是否为列表（嵌套列表情况）
                if isinstance(spatial_ref[0], list):
                    for sref in spatial_ref:
                        #print(f"sref:{sref}")
                        # 检查 sref 是否为 None 或不是列表
                        if sref is "None" or not isinstance(sref, list):
                            continue
                        if len(sref)==3 and sref[2]=='<img>':
                            matched_key = self.extract_spatial_position(sref[1])
                            if matched_key is not None:
                                spatial_out = self.reverse_position_map[matched_key]
                                return ref, spatial_out, cat, file_name, ori_ref
                # 检查是否为三元组列表（单个三元组情况）
                elif len(spatial_ref)==3 and isinstance(spatial_ref[0], str):
                    # print(f"spatial_ref:{spatial_ref}")
                    if spatial_ref[2] == '<img>':
                        matched_key = self.extract_spatial_position(spatial_ref[1])
                        if matched_key is not None:
                            spatial_out = self.reverse_position_map[matched_key]
                            return ref, spatial_out, cat, file_name, ori_ref
                # 其他情况
                else:
                    return ref, spatial_out, cat, file_name, ori_ref
        return ref, spatial_out, cat, file_name, ori_ref


    def extract_spatial_position(self, spatial_term):
        """
        Extract standard spatial positions, ignoring complex expressions
        """
        spatial_term = spatial_term.lower()
        
        # Define standard spatial terms we want to recognize
        standard_positions = {
            "top_left": ["top left", "upper left", "left top", "left upper", "left up", "up left"],
            "top_right": ["top right", "upper right", "right top", "right upper"],
            "bottom_left": ["bottom left", "lower left", "left bottom", "left lower"],
            "bottom_right": ["bottom right", "lower right", "right bottom", "right lower"],
            "top": ["top", "upper", "above","atop","up", "topmost"],
            "left": ["left","leftmost"],
            "middle": ["middle", "center", "central"],
            "right": ["right","rightmost"],
            "bottom": ["bottom", "lower", "below","under","below","beneath"]
        }

        # 代表完整的某个单词
        ignored_patterns = [
        r"\bsecond\b", r"\bthird\b", r"\bfourth\b", 
        r"next to", r"\bbeside\b", r"\bbetween\b",
        r"\badjacent\b", r"\bnear\b", r"\bclose to\b",
        r"\bfar\b", r"\bnext\b", r"\bprevious\b",
        r"\bcorner\b", r"\bedge\b", r"\binside\b"]
    
        # If contains ignored terms, return None to skip spatial processing
        for pattern in ignored_patterns:
            # 使用正则表达式进行完整匹配
            if re.search(pattern, spatial_term):
                return None
        
        # Look for standard positions
        for key, phrases in standard_positions.items():
            for phrase in phrases:
                # Use word boundary checking to avoid partial matches
                if phrase in spatial_term:
                    # Check if it's a whole word match or part of a larger word
                    # This helps avoid matching "left" in "leaflet" or "believe"
                    words = spatial_term.split()
                    if phrase.replace(" ", "") in words or phrase in spatial_term:
                        return key

        # 补充检查部分，主要考虑复合位置
        tokens = set(re.findall(r'\w+', spatial_term))
        
        # 复合位置识别
        if {"left", "top"}.issubset(tokens): return "top_left"
        if {"left", "bottom"}.issubset(tokens): return "bottom_left"
        if {"right", "top"}.issubset(tokens): return "top_right"
        if {"right", "bottom"}.issubset(tokens): return "bottom_right"
        
        # 基本位置同义词（单独处理）
        if "above" in tokens: return "top"
        if "below" in tokens: return "bottom"
        if "central" in tokens: return "middle"
        
        # 最后尝试单独的基本方向
        if "top" in tokens: return "top"
        if "left" in tokens: return "left"
        if "right" in tokens: return "right"
        if "bottom" in tokens: return "bottom"
        if "middle" in tokens or "center" in tokens: return "middle"
        
        return None


    def preprocess_info(self,img,box,iid,lr_flip=False):
        h, w, _ = img.shape
        imgsize=self.input_shape[0]
        new_ar = w / h
        if new_ar < 1:
            nh = imgsize
            nw = nh * new_ar
        else:
            nw = imgsize
            nh = nw / new_ar
        nw, nh = int(nw), int(nh)
        dx = (imgsize - nw) // 2
        dy = (imgsize - nh) // 2
        img = cv2.resize(img, (nw, nh))
        # 创建灰色背景
        sized = np.ones((imgsize, imgsize, 3), dtype=np.uint8) * 127
        # 将缩放后的图像放入中央
        sized[dy:dy + nh, dx:dx + nw, :] = img
        info_img = (h, w, nh, nw, dx, dy,iid)
        sized_box=label2yolobox(box,info_img,self.input_shape[0],lrflip=lr_flip)
        return sized,sized_box, info_img

    def load_img_feats(self, idx):
        img_path=None
        if self.__C.DATASET in ['refcoco','refcoco+','refcocog']:
            img_path=os.path.join(self.image_path,'COCO_train2014_%012d.jpg'%self.refs_anno[idx]['iid'])
        elif self.__C.DATASET=='referit':
            img_path = os.path.join(self.image_path, '%d.jpg' % self.refs_anno[idx]['iid'])
        else:
            assert NotImplementedError
        image= cv2.imread(img_path)
        box=np.array([self.refs_anno[idx]['bbox']])
        return image,box,self.refs_anno[idx]['iid']


    def __getitem__(self, idx):
        ref_iter, spatial_iter, cat, file_name, ori_ref = self.load_refs(idx)
        image_iter,gt_box_iter,iid= self.load_img_feats(idx)
        image_iter = cv2.cvtColor(image_iter, cv2.COLOR_BGR2RGB)
        ops=None
        if len(list(self.candidate_transforms.keys()))>0:
            ops = random.choices(list(self.candidate_transforms.keys()), k=1)[0]
        if ops is not None and ops!='RandomErasing':
            image_iter = self.candidate_transforms[ops](image=image_iter)['image']
        flip_box=False
        image_iter,box_iter,info_iter=self.preprocess_info(image_iter,gt_box_iter.copy(),iid,flip_box)
        return \
            torch.from_numpy(ref_iter).long(), \
            self.transforms(image_iter),\
            torch.from_numpy(box_iter).float(), \
            torch.from_numpy(gt_box_iter).float(), \
            np.array(info_iter), \
            spatial_iter, \
            cat, \
            file_name, \
            ori_ref

    def __len__(self):
        return self.data_size

    def shuffle_list(self, list):
        random.shuffle(list)

def loader(__C,dataset: torch.utils.data.Dataset, rank: int, shuffle,drop_last=False):
    if __C.MULTIPROCESSING_DISTRIBUTED:
        assert __C.BATCH_SIZE % len(__C.GPU) == 0
        assert __C.NUM_WORKER % len(__C.GPU) == 0
        assert dist.is_initialized()

        dist_sampler = DistributedSampler(dataset,
                                          num_replicas=__C.WORLD_SIZE,
                                          rank=rank)
        data_loader = DataLoader(dataset,
                                 batch_size=__C.BATCH_SIZE // len(__C.GPU),
                                 shuffle=shuffle,
                                 sampler=dist_sampler,
                                 num_workers=__C.NUM_WORKER //len(__C.GPU),
                                 pin_memory=False,
                                 drop_last=drop_last)
    else:
        data_loader = DataLoader(dataset,
                                 batch_size=__C.BATCH_SIZE,
                                 shuffle=shuffle,
                                 num_workers=__C.NUM_WORKER,
                                 pin_memory=False,
                                 drop_last=drop_last)
    return data_loader