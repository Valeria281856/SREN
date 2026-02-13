import torch
import numpy as np
import cv2
from PIL import Image
import argparse
import json
import os
from utils import config
from datasets.dataloader_spatial_cls import RefCOCODataSet
from importlib import import_module
import torchvision.transforms as transforms
from utils.utils import yolobox2label
import pdb
import json, re, random, en_vectors_web_lg
from torchvision.transforms import transforms
import torch.nn.functional as F
from PIL import Image, ImageDraw, ImageFont
import datetime
import matplotlib.pyplot as plt
import random


class ModelLoader:
    def __init__(self, __C):
        self.model_use = __C.MODEL
        # model_moudle_path = 'models.' + self.model_use + '.spatial5_net_cls_0916_ori'
        model_moudle_path = 'models.' + self.model_use + '.spatial5_net_cls_0930_wo_recon'
        # model_moudle_path = 'models.' + self.model_use + '.net'
        print(f"now loading model from {model_moudle_path}")
        self.model_moudle = import_module(model_moudle_path)

    def Net(self, __arg1, __arg2, __arg3):
        return self.model_moudle.Net(__arg1, __arg2, __arg3)


def predict_single_image_spatial(__C, model, image_tensor, text_tensor, info_iter=None, spatial_iter=None, cat=None):
    """对单张图像进行预测，并返回置信度更新前后的锚框"""
    model.eval()
    with torch.no_grad():
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        image_tensor = image_tensor.unsqueeze(0).to(device)
        text_tensor = text_tensor.unsqueeze(0).to(device)
        # 获取原始锚框和特征
        boxes_all, x_, boxes_sml = model.visual_encoder(image_tensor)
        # 执行完整预测
        pred_box = model(image_tensor, text_tensor, spatial_iter=spatial_iter, info_iter=info_iter, cat=cat)
        # pred_box = model(image_tensor, text_tensor)
        
        # 获取更新后的锚框和置信度信息
        # 这里我们需要访问模型内部的计算过程
        # 假设模型已经计算了这些值并可以访问
        
        # 获取原始目标置信度和类别概率
        # bs, gridnum, anncornum, ch = boxes_sml[0].shape
        # obj_scores = boxes_sml[0][:, :, :, 4]  # [B, gridnum, A]
        # cls_probs = None
        # combined_scores = None
        
        # if cat is not None:
        #     cls_probs = boxes_sml[0][:, :, :, 5:5 + model.class_num]  # [B, gridnum, A, C]
            
        #     # 获取类别概率
        #     B = bs
        #     # 修复：确保cat是tensor类型且在正确的设备上
        #     if isinstance(cat, int):
        #         cat_tensor = torch.tensor([cat], device=device)
        #     else:
        #         cat_tensor = cat.to(device)
                
        #     cat_exp = cat_tensor.view(B, 1, 1).expand(-1, gridnum, anncornum)
        #     class_prob = torch.gather(cls_probs, dim=3, index=cat_exp.unsqueeze(3)).squeeze(3)  # [B, gridnum, A]
            
        #     # 计算组合置信度
        #     class_weight = 0.2
        #     combined_scores = obj_scores * (class_weight * class_prob + (1 - class_weight))
        
        # 将预测结果移到CPU处理
        pred_box_cpu = pred_box.cpu()
        pred_box = pred_box_cpu.squeeze().numpy()
        pred_box_new = yolobox2label(pred_box, info_iter)
        
        # # 确保所有返回的张量都在CPU上，以便后续处理
        # boxes_sml_cpu = [b.cpu() for b in boxes_sml]
        # obj_scores_cpu = obj_scores.cpu() if obj_scores is not None else None
        # cls_probs_cpu = cls_probs.cpu() if cls_probs is not None else None
        # combined_scores_cpu = combined_scores.cpu() if combined_scores is not None else None
        
    # return pred_box_new, pred_box, boxes_sml_cpu, obj_scores_cpu, cls_probs_cpu, combined_scores_cpu
    return pred_box_new


def draw_box_pil(image, x_min, y_min, x_max, y_max, color=(255, 0, 0), width=2):
    """使用PIL绘制边界框，支持浮点数坐标"""
    # 转换图像格式
    if isinstance(image, np.ndarray):
        pil_image = Image.fromarray(image)
    else:
        pil_image = image
    
    draw = ImageDraw.Draw(pil_image)
    # PIL可以直接处理浮点数坐标
    draw.rectangle([x_min, y_min, x_max, y_max], outline=color, width=width)
    
    # 转换回numpy数组
    return np.array(pil_image)


def draw_text_pil(image, text, position=(10, 10), color=(255, 0, 0), font_size=20):
    """使用PIL绘制文本，支持字体"""
    # 转换图像格式
    if isinstance(image, np.ndarray):
        pil_image = Image.fromarray(image)
    else:
        pil_image = image
    
    draw = ImageDraw.Draw(pil_image)
    
    # 尝试加载字体
    try:
        # 尝试使用系统字体
        font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", font_size)
    except:
        try:
            # 尝试使用默认字体
            font = ImageFont.load_default()
        except:
            # 如果都失败，使用默认绘制
            font = None
    
    # 绘制文本
    if font:
        draw.text(position, text, fill=color, font=font)
    else:
        # 简单的文本绘制（可能效果不佳）
        draw.text(position, text, fill=color)
    
    # 转换回numpy数组
    return np.array(pil_image)

def visualize_prediction(image_path, pred_box, text, gt_box, output_template):
    """使用PIL可视化预测结果"""
    # 加载原始图像
    image = cv2.imread(image_path)
    if image is None:
        print(f"错误：无法加载图像 {image_path}")
        return None
    
    # 转换为RGB格式
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    h, w = image.shape[:2]
    
    # 处理预测框坐标
    x_min, y_min, x_max, y_max = map(float, pred_box[:4])
    
    # 边界检查：确保坐标在图像范围内
    x_min = max(0, min(x_min, w-1))
    y_min = max(0, min(y_min, h-1))
    x_max = max(0, min(x_max, w-1))
    y_max = max(0, min(y_max, h-1))
    
    # 使用PIL绘制预测框（红色）
    image = draw_box_pil(image, x_min, y_min, x_max, y_max, color=(255, 0, 0), width=2)
    
    # 绘制真实框（蓝色）
    ### 如果直接使用 if gt_box 可能是会有问题的
    if gt_box is not None and len(gt_box) >= 4:
        gtx_min, gty_min, gtx_max, gty_max = map(float, gt_box[:4])
        # 边界检查
        gtx_min = max(0, min(gtx_min, w-1))
        gty_min = max(0, min(gty_min, h-1))
        gtx_max = max(0, min(gtx_max, w-1))
        gty_max = max(0, min(gty_max, h-1))
        
        image = draw_box_pil(image, gtx_min, gty_min, gtx_max, gty_max, color=(135, 206, 235), width=2)
    
    # 添加文本描述（使用PIL）
    # image = draw_text_pil(image, text, position=(10, 10), color=(255, 0, 0), font_size=20)
    
    # 保存结果
    # output_path = f"/data2/lv/DViN/predict/rec_refcocog_{text}.jpg"
    output_path = output_template.format(text)
    cv2.imwrite(output_path, cv2.cvtColor(image, cv2.COLOR_RGB2BGR))
    print(f"预测结果已保存至: {output_path}")
    
    return image



def visualize_prediction_mask(image_path, pred_mask, text):
    """使用PIL可视化预测的分割掩码"""
    # 加载原始图像
    image = cv2.imread(image_path)
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    h, w = image.shape[:2]

    # 如果 pred_mask 不是原图大小，resize
    if pred_mask.shape != (h, w):
        pred_mask = cv2.resize(pred_mask, (w, h), interpolation=cv2.INTER_NEAREST)

    # 如果是概率 mask，转为 0/1
    if pred_mask.max() <= 1.0:
        mask = (pred_mask > 0.5).astype(np.uint8)
    else:
        mask = pred_mask.astype(np.uint8)

    # 生成彩色掩码（红色，带透明度）
    color_mask = np.zeros_like(image)
    color_mask[:, :, 0] = 255  # 红色通道

    alpha = 0.5  # 透明度
    # 只在 mask 区域叠加
    image[mask == 1] = cv2.addWeighted(image, 1 - alpha, color_mask, alpha, 0)[mask == 1]
    
    # 添加文本描述
    cv2.putText(image, text, (10, 30), 
                cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 0, 0), 2)
    
    # 保存结果
    output_path = f"/data2/lv/DViN/predict/rec_spatial5_0805_{text}.jpg"
    cv2.imwrite(output_path, cv2.cvtColor(image, cv2.COLOR_RGB2BGR))
    print(f"预测结果已保存至: {output_path}")
    return image


def visualize_anchors(image_path, boxes_sml, combined_scores=None, obj_scores=None, class_probs=None, output_path=None, separate_grids=True, top_k=17, info_iter=None):
    """可视化锚框，支持不同颜色显示不同格点的锚框
    
    Args:
        image_path: 图像路径
        boxes_sml: 锚框信息，格式为 [batch_size, gridnum, anncornum, ch]
        combined_scores: 可选，组合后的置信度
        obj_scores: 可选，原始目标置信度
        class_probs: 可选，类别概率
        output_path: 输出图像路径
        separate_grids: 是否将不同网格的锚框分开存储
        top_k: 只显示置信度最高的前k个锚框
    """
    # 加载原始图像
    image = cv2.imread(image_path)
    if image is None:
        print(f"错误：无法加载图像 {image_path}")
        return None
    
    # 转换为RGB格式
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    h, w = image.shape[:2]
    
    # 获取锚框数据的形状
    # 注意：boxes_sml已经在predict_single_image中转换为CPU张量列表
    bs, gridnum, anncornum, ch = boxes_sml[0].shape
    
    # 为每个网格生成一个随机颜色
    grid_colors = {}
    for i in range(gridnum):
        grid_colors[i] = (random.randint(0, 255), random.randint(0, 255), random.randint(0, 255))
    
    # 确保所有数据都是NumPy数组或CPU上的张量
    boxes_data = boxes_sml[0]
    if isinstance(boxes_data, torch.Tensor):
        boxes_data = boxes_data.detach().cpu()
    
    # 收集所有锚框及其置信度，用于排序
    all_boxes = []
    for grid_idx in range(gridnum):
        for anchor_idx in range(anncornum):
            try:
                box = boxes_data[0, grid_idx, anchor_idx]
                
                # 获取置信度
                if isinstance(box, torch.Tensor):
                    confidence = box[4].item()
                else:
                    confidence = float(box[4])
                
                # 如果有组合置信度，使用组合置信度
                if combined_scores is not None:
                    if isinstance(combined_scores, torch.Tensor):
                        confidence = combined_scores[0, grid_idx, anchor_idx].item()
                    else:
                        confidence = float(combined_scores[0, grid_idx, anchor_idx])
                
                all_boxes.append((grid_idx, anchor_idx, box, confidence))
            except Exception as e:
                print(f"处理锚框时出错: {e}, grid_idx={grid_idx}, anchor_idx={anchor_idx}")
                continue
    
    # 按置信度排序并取前top_k个
    all_boxes.sort(key=lambda x: x[3], reverse=True)    ##### 选取置信度最高的17个锚框！！！
    top_boxes = all_boxes[:top_k]
    
    print(f"共找到 {len(all_boxes)} 个锚框，显示前 {len(top_boxes)} 个置信度最高的锚框")
    
    # 如果需要分开存储每个网格的锚框
    if separate_grids:
        # 按网格分组
        grid_boxes = {}
        for grid_idx, anchor_idx, box, confidence in top_boxes:
            if grid_idx not in grid_boxes:
                grid_boxes[grid_idx] = []
            grid_boxes[grid_idx].append((anchor_idx, box, confidence))
        
        grid_images = {}
        result_images = []
        
        # 为每个有锚框的网格创建一个单独的图像
        for grid_idx, boxes in grid_boxes.items():
            # 创建PIL图像用于绘制
            pil_image = Image.fromarray(image)
            draw = ImageDraw.Draw(pil_image)
            
            # 获取该网格的颜色
            color = grid_colors[grid_idx]
            
            # 只绘制当前网格的锚框
            for anchor_idx, box, confidence in boxes:
                try:
                    # 计算锚框坐标 (x, y, w, h)
                    if isinstance(box, torch.Tensor):
                        x = box[0].item()
                        y = box[1].item()
                        w_box = box[2].item()
                        h_box = box[3].item()
                    else:  # NumPy数组
                        x = float(box[0])
                        y = float(box[1])
                        w_box = float(box[2])
                        h_box = float(box[3])
                    
                    # 计算锚框的左上角和右下角坐标
                    x1 = (x - w_box / 2)
                    y1 = (y - h_box / 2)
                    x2 = (x + w_box / 2)
                    y2 = (y + h_box / 2)
                    
                    origin_anchor = [x1, y1, x2, y2]
                    new_anchor = yolobox2label(origin_anchor, info_iter)
                    #### origin_anchor:[62.22475051879883, 152.4915008544922, 180.96023178100586, 345.1243133544922]
                    #### new_anchor:array([ 95.73038541, 127.02495603, 278.40035659, 423.65156948])
                    #### pil_image.size = (640, 425)
                    
                    # 绘制锚框
                    draw.rectangle([(new_anchor[0], new_anchor[1]), (new_anchor[2], new_anchor[3])], outline=color, width=2)
                    
                    # 在锚框上方显示置信度信息
                    text = f"{confidence:.2f}"
                    draw.text((new_anchor[0], new_anchor[1]-15), text, fill=color)
                except Exception as e:
                    print(f"绘制锚框时出错: {e}, grid_idx={grid_idx}, anchor_idx={anchor_idx}")
                    continue
            
            # 在图像上添加说明文字
            timestamp = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            draw.text((10, 10), f"Timestamp: {timestamp}", fill=(255, 255, 255))
            draw.text((10, 30), f"Grid: {grid_idx}, Top {len(boxes)} anchors", fill=(255, 255, 255))
            
            # 转换回numpy数组
            grid_image = np.array(pil_image)
            grid_images[grid_idx] = grid_image
            result_images.append(grid_image)
            
            # 保存单个网格的图像
            if output_path:
                grid_output_path = output_path.replace('.jpg', f'_grid_{grid_idx}.jpg')
                try:
                    plt.figure(figsize=(12, 8))
                    plt.imshow(grid_image)
                    plt.axis('off')
                    plt.tight_layout()
                    plt.savefig(grid_output_path, bbox_inches='tight', pad_inches=0.1, dpi=300)
                    plt.close()
                    print(f"网格 {grid_idx} 锚框可视化已保存至: {grid_output_path}")
                except Exception as e:
                    print(f"保存图像时出错: {e}")
                    # 尝试直接使用PIL保存
                    try:
                        Image.fromarray(grid_image).save(grid_output_path)
                        print(f"使用PIL保存网格 {grid_idx} 锚框可视化至: {grid_output_path}")
                    except Exception as e2:
                        print(f"使用PIL保存图像也失败: {e2}")

    return


def preprocess_info(img,imgsize,lr_flip=False):
        h, w, _ = img.shape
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
        info_img = (h, w, nh, nw, dx, dy)
        return sized, info_img


def tokenize(stat_refs_list, use_glove):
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


def proc_ref(ref, token_to_ix, max_token):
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


import os
import cv2
from PIL import Image, ImageDraw, ImageFont
import numpy as np

def draw_box_pil(image, x_min, y_min, x_max, y_max, color=(0, 255, 0), width=2):
    """使用PIL在图像上绘制矩形框"""
    pil_image = Image.fromarray(image)
    draw = ImageDraw.Draw(pil_image)
    draw.rectangle([x_min, y_min, x_max, y_max], outline=color, width=width)
    return np.array(pil_image)

def draw_text_pil(image, text, position=(10, 10), color=(255, 0, 0), font_size=20):
    """使用PIL在图像上绘制文本"""
    pil_image = Image.fromarray(image)
    try:
        font = ImageFont.truetype("arial.ttf", font_size)
    except:
        font = ImageFont.load_default()
    draw = ImageDraw.Draw(pil_image)
    draw.text(position, text, fill=color, font=font)
    return np.array(pil_image)


def draw_box_from_json(json_data, output_path=None):
    """
    根据JSON数据在图像上绘制边界框和第一个引用句子
    
    Args:
        json_data (dict): 包含边界框和引用句子的JSON数据
        output_path (str, optional): 输出图像路径，如果为None则自动生成
    
    Returns:
        np.ndarray: 绘制后的图像
    """
    # 获取图像路径并加载图像
    ori_path = json_data.get("file_name", None)
    image_path = os.path.join("/data2/lv/DViN/data/images/train2014", ori_path)
    image = cv2.imread(image_path)
    if image is None:
        print(f"错误：无法加载图像 {image_path}")
        return None
    
    # 转换为RGB格式
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    h, w = image.shape[:2]
    
    # 获取边界框坐标（COCO格式：[x_min, y_min, width, height]）
    bbox = json_data.get('bbox', [])
    if len(bbox) >= 4:
        x_min, y_min, width, height = map(float, bbox[:4])
        
        # 转换为角点坐标
        x_max = x_min + width
        y_max = y_min + height
        
        # 边界检查：确保坐标在图像范围内
        x_min = max(0, min(x_min, w-1))
        y_min = max(0, min(y_min, h-1))
        x_max = max(0, min(x_max, w-1))
        y_max = max(0, min(y_max, h-1))
        
        # 使用PIL绘制边界框（绿色）
        image = draw_box_pil(image, x_min, y_min, x_max, y_max, color=(0, 255, 0), width=3)
    else:
        print("警告：JSON数据中没有有效的边界框信息")
    
    # 获取第一个引用句子
    refs = json_data.get('refs', [])
    if refs:
        ref_text = refs[0]
        # 在图像上绘制文本
        image = draw_text_pil(image, ref_text, position=(10, 10), color=(255, 0, 0), font_size=20)
    else:
        print("警告：JSON数据中没有引用句子")
    
    # 确定输出路径
    if output_path is None:
        file_name = os.path.basename(image_path)
        output_path = f"/data2/lv/DViN/predict_0909_refcoco+/{file_name}"
    
    # 保存结果
    cv2.imwrite(output_path, cv2.cvtColor(image, cv2.COLOR_RGB2BGR))
    print(f"标注结果已保存至: {output_path}")
    return



def main():
    # 解析参数
    parser = argparse.ArgumentParser(description="RefCLIP 单图预测")
    parser.add_argument('--config', type=str, default='config/refcoco.yaml', help='配置文件路径')
    parser.add_argument('--model-weights', type=str, required=True, help='模型权重路径')
    parser.add_argument('--separate-grids', action='store_true', help='是否将不同网格的锚框分开存储') ### 如果不存在，就默认False
    parser.add_argument('--top-k', type=int, default=17, help='只显示置信度最高的前k个锚框')
    args = parser.parse_args()
    
    # 确定设备
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"使用设备: {device}")
    
    # 加载配置
    __C = config.load_cfg_from_cfg_file(args.config)
    
    # 创建数据集以获取词汇表
    dataset = RefCOCODataSet(__C, split='train')
    token_to_ix = dataset.token_to_ix
    max_token_length = __C.MAX_TOKEN
    
    # 初始化模型
    model_loader = ModelLoader(__C)
    net = model_loader.Net(__C, dataset.pretrained_emb, dataset.token_size)
    net = net.to(device)

    # 在predict.py的第314行之前添加
    if os.path.isfile(__C.PRETRAIN_WEIGHT):
        print(f"加载预训练权重: {__C.PRETRAIN_WEIGHT}")
        pretrain_checkpoint = torch.load(__C.PRETRAIN_WEIGHT, map_location=device)
        new_dict = {}
        for k in pretrain_checkpoint:
            new_k = ''.join(['visual_encoder.', k])
            new_dict[new_k] = pretrain_checkpoint[k]
        net.load_state_dict(new_dict, strict=False)
    checkpoint = torch.load(args.model_weights, map_location=device)
    net.load_state_dict(checkpoint['state_dict'], strict=False)  # 添加strict=False

    transforms_custom = transforms.Compose([transforms.ToTensor(), transforms.Normalize(__C.MEAN, __C.STD)])

    img_lst1 = ['/data/lv/expr/TRIS/figs/demo.png', '/data/lv/expr/TRIS/figs/demo.png', '/data/lv/expr/TRIS/figs/demo.png', '/data2/lv/DViN/data/images/train2014/COCO_train2014_000000558576.jpg', '/data2/lv/DViN/data/images/train2014/COCO_train2014_000000551994.jpg', 
    '/data/lv/expr/TRIS/figs/demo.png', '/data/lv/expr/TRIS/figs/demo.png',
    '/data2/lv/DViN/data/images/train2014/COCO_train2014_000000581857.jpg', '/data2/lv/DViN/data/images/train2014/COCO_train2014_000000581857.jpg']

    txt_lst1 = ['the left second man', 'the man on the left', 'the man on the right', 'left top donut wchunk of sugar', 'fern plant top right corner',
    'the second left man', 'the second right man',
    'the lady with the blue shirt', 'woman gray right']

    gt_lst1 = [[], [], [], [59.69,161.8,191.5,130.57],[503.49,0.0, 136.51, 189.9], [], [], [103.93, 299.99, 134.22, 177.42], [216.58, 261.7, 81.64, 211.89]] ## (x0,y0,h,w)

    spatial_lst1 = [[[2,1]], [[0,1]], [[2,1]], [[0,0]], [[2,0]], [[2,1]], [[0,1]], [[-1,-1]], [[2,1]]]
    cat_lst1 = [0, 0, 0, 54, 58, 0, 0, 0, 0]   

    img_lst, txt_lst, gt_lst, spatial_lst, cat_lst = img_lst1, txt_lst1, gt_lst1, spatial_lst1, cat_lst1
    

    # img_lst2 = ['/data2/lv/DViN/data/images/train2014/COCO_train2014_000000491585.jpg', '/data2/lv/DViN/data/images/train2014/COCO_train2014_000000411962.jpg', '/data2/lv/DViN/data/images/train2014/COCO_train2014_000000569958.jpg', '/data2/lv/DViN/data/images/train2014/COCO_train2014_000000569958.jpg']
    # txt_lst2 = ['woman', 'red chair', "a guy jumping in the air", "a half naked man , with white shorts , is up in midair attempting to catch a green frisbee"]
    # gt_lst2 = [[2.25, 25.84, 139.32, 419.1], [48.67, 249.56, 184.74, 177.44], [206.75, 21.61, 184.99, 239.4], [206.75, 21.61, 184.99, 239.4]]
    # spatial_lst2 = [[[-1,-1]],[[-1,-1]],[[-1,-1]],[[-1,-1]]]
    # cat_lst2 = [0, 57, 0, 0]

    # img_lst3 = ['/data2/lv/DViN/data/images/train2014/COCO_train2014_000000581857.jpg', '/data2/lv/DViN/data/images/train2014/COCO_train2014_000000581789.jpg', '/data2/lv/DViN/data/images/train2014/COCO_train2014_000000394186.jpg']
    # txt_lst3 = ['the lady with the blue shirt', 'woman under suitcase', 'table in back']
    # gt_lst3 = [[103.93, 299.99, 134.22, 177.42], [39.33, 95.92, 287.75, 309.81], [203.74, 122.8, 220.26, 78.15]]
    # spatial_lst3 = [[[-1, -1]], [[-1, -1]], [[-1, -1]]]
    # cat_lst3 = [0, 0, 60]
    
    
    # img_lst = img_lst1 + img_lst2 + img_lst3
    # txt_lst = txt_lst1 + txt_lst2 + txt_lst3
    # gt_lst = gt_lst1 + gt_lst2 + gt_lst3
    # spatial_lst = spatial_lst1 + spatial_lst2 + spatial_lst3
    # cat_lst = cat_lst1 + cat_lst2 + cat_lst3


    # img_lst= ['/data2/lv/DViN/data/images/train2014/COCO_train2014_000000359701.jpg', '/data2/lv/DViN/data/images/train2014/COCO_train2014_000000359686.jpg', '/data2/lv/DViN/data/images/train2014/COCO_train2014_000000359568.jpg']
    # txt_lst= ['yellow one', 'boy with blue hat near camera', 'climbing girl']
    # gt_lst= [[223.14, 132.73, 364.52, 206.78], [252.52, 271.53, 191.76, 208.47], [132.02, 214.67, 147.8, 419.02]]
    # spatial_lst= [[[-1, -1]], [[-1, -1]], [[-1, -1]]]
    # cat_lst= [6, 0, 0]

    # img_lst = ['/data2/lv/DViN/data/images/train2014/COCO_train2014_000000581839.jpg', '/data2/lv/DViN/data/images/train2014/COCO_train2014_000000368060.jpg']
    # txt_lst = ['person standing', 'white shirt jeans']
    # gt_lst = [[
    #             170.75,
    #             91.57,
    #             84.05,
    #             245.41
    #         ], [22.75, 4.31, 141.58, 363.2]]
    # spatial_lst = [[[-1,-1]], [[-1,-1]]]
    # cat_lst = [0, 0]

    stat_refs_list=json.load(open(__C.ANN_PATH[__C.DATASET], 'r'))
    token_to_ix, ix_to_token, pretrained_emb, max_token = tokenize(stat_refs_list, __C.USE_GLOVE)
    token_size = token_to_ix.__len__()
    max_token = __C.MAX_TOKEN
    
    ####### 这是新模型预测的结果
    for img, txt, gt_box, spatial_iter, cat in zip(img_lst, txt_lst, gt_lst, spatial_lst, cat_lst):
        original_image = cv2.imread(img)
        if original_image is None:
            print(f"错误：无法加载图像 {img}")
            return
        
        image_iter = cv2.cvtColor(original_image, cv2.COLOR_BGR2RGB)
        imgsize=__C.INPUT_SHAPE
        flip_box = False
        image_iter, info_iter=preprocess_info(image_iter,imgsize[0],flip_box)
        image_iter = transforms_custom(image_iter)

        try:
            ref_iter = proc_ref(txt, token_to_ix, max_token)
            ref_iter = torch.from_numpy(ref_iter).long()
        except Exception as e:
            print(f"错误：处理文本时出现问题: {e}")
            return
        
        output_dir = "/data2/lv/DViN/predict_1009"
        if not os.path.exists(output_dir):
            os.makedirs(output_dir)
        output_template = os.path.join(output_dir, "{}.jpg")
        if not isinstance(spatial_iter, torch.Tensor):
            spatial_iter = torch.tensor(spatial_iter)
        spatial_iter = spatial_iter.to(device)
        
        if isinstance(cat, int):
            cat = torch.tensor([cat])
        elif isinstance(cat, torch.Tensor):
            cat = cat
        else:
            cat = torch.tensor([cat])
        cat = cat.to(device)
        image_iter = image_iter.to(device)
        ref_iter = ref_iter.to(device)

        try:
            pred_new = predict_single_image_spatial(__C, net, image_tensor=image_iter, text_tensor=ref_iter, info_iter=info_iter, spatial_iter=spatial_iter, cat=cat) # (416,416)
            if gt_box:
                x0, y0, h, w = gt_box
                x1, y1= x0+h, y0+w
                gt_box = [x0, y0, x1, y1]
            result = visualize_prediction(img, pred_new, txt, gt_box, output_template)
            if result is None:
                print("错误：可视化失败")
        except Exception as e:
            print(f"错误：预测过程中出现问题: {e}")
            continue

    #### 这是DViN模型的结果
    # for img, txt, gt_box in zip(img_lst, txt_lst, gt_lst):
    #     original_image = cv2.imread(img)
    #     if original_image is None:
    #         print(f"错误：无法加载图像 {img}")
    #         return
    #     image_iter = cv2.cvtColor(original_image, cv2.COLOR_BGR2RGB)
    #     imgsize=__C.INPUT_SHAPE
    #     flip_box = False
    #     image_iter, info_iter=preprocess_info(image_iter,imgsize[0],flip_box)
    #     image_iter = transforms_custom(image_iter)
    #     try:
    #         ref_iter = proc_ref(txt, token_to_ix, max_token)
    #         ref_iter = torch.from_numpy(ref_iter).long()
    #     except Exception as e:
    #         print(f"错误：处理文本时出现问题: {e}")
    #         return
    #     output_dir = "/data2/lv/DViN/predict_0928"
    #     if not os.path.exists(output_dir):
    #         os.makedirs(output_dir)
    #     output_template = os.path.join(output_dir, "{}.jpg")
    #     image_iter = image_iter.to(device)
    #     ref_iter = ref_iter.to(device)
    #     try:
    #         pred_new = predict_single_image_spatial(__C, net, image_tensor=image_iter, text_tensor=ref_iter, info_iter=info_iter) # (416,416)
    #         if gt_box:
    #             x0, y0, h, w = gt_box
    #             x1, y1= x0+h, y0+w
    #             gt_box = [x0, y0, x1, y1]
    #         result = visualize_prediction(img, pred_new, txt, gt_box, output_template)
    #         if result is None:
    #             print("错误：可视化失败")
    #     except Exception as e:
    #         print(f"错误：预测过程中出现问题: {e}")
    #         continue

def extract_info():
    data = [
        {
      "iid": 359701,
      "bbox": [
        223.14,
        132.73,
        364.52,
        206.78
      ],
      "cat_id": 6,
      "refs": [
        "yellow one",
        "yello green gray train right side",
        "yellow train main train"
      ],
      "mask_id": 19094,
      "file_name": "COCO_train2014_000000359701.jpg",
      "spatial_outputs": [
        [
          "yel",
          "low",
          "<img>"
        ],
        [
          "train",
          "train",
          "<img>"
        ],
        [
          "yel",
          "low",
          "<img>"
        ]
      ]
    },{
      "iid": 359686,
      "bbox": [
        252.52,
        271.53,
        191.76,
        208.47
      ],
      "cat_id": 0,
      "refs": [
        "boy with blue hat near camera",
        "kid with blue cap"
      ],
      "mask_id": 19098,
      "file_name": "COCO_train2014_000000359686.jpg",
      "spatial_outputs": [
        None,
        None
      ]
    },{
      "iid": 359568,
      "bbox": [
        132.02,
        214.67,
        147.8,
        419.02
      ],
      "cat_id": 0,
      "refs": [
        "climbing girl",
        "girl hangin",
        "girl hanging"
      ],
      "mask_id": 19105,
      "file_name": "COCO_train2014_000000359568.jpg",
      "spatial_outputs": [
        None,
        None,
        None
      ]
    },
    ]
    img_lst = []
    txt_lst = []
    gt_lst = []
    spatial_lst = []
    cat_lst = []

    for item in data:
        img_lst.append(f"/data2/lv/DViN/data/images/train2014/{item['file_name']}")
        txt_lst.append(item['refs'][0])
        gt_lst.append(item['bbox'])
        spatial_lst.append([[-1,-1]])
        cat_lst.append(item['cat_id'])

    return img_lst, txt_lst, gt_lst, spatial_lst, cat_lst

    

if __name__ == "__main__":
    #################业务2##########################
    # img_lst, txt_lst, gt_lst, spatial_lst, cat_lst = extract_info()
    # print('img_lst=', img_lst)
    # print('txt_lst=', txt_lst)
    # print('gt_lst=', gt_lst)
    # print('spatial_lst=', spatial_lst)
    # print('cat_lst=', cat_lst)



    #################业务1##########################
    main()
    
    
    #################业务2##########################
    # data = {
    #   "iid": 575049,
    #   "bbox": [
    #     0.0,
    #     19.63,
    #     374.13,
    #     455.33
    #   ],
    #   "cat_id": 0,
    #   "refs": [
    #     "girl",
    #     "girl",
    #     "love c lloyd lol lady"
    #   ],
    #   "mask_id": 627,
    #   "file_name": "COCO_train2014_000000575049.jpg"}
    # draw_box_from_json(data)


