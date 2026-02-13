import torch
import torch.nn as nn
from PIL import Image
from models.language_encoder import language_encoder
from models.visual_encoder import visual_encoder
from models.RefCLIP.head import WeakREChead
from models.network_blocks import MultiScaleFusion
import open_clip
from torch.nn import ModuleList, Linear
import torch.nn.functional as F
from models.clip_encoder import CLIPVisionTower
from transformers import logging
from transformers import Dinov2Model
from EfficientSAM.efficient_sam.build_efficient_sam import build_efficient_sam_vitt, build_efficient_sam_vits
from EfficientSAM.efficient_sam.efficient_sam import EfficientSam
logging.set_verbosity_error()
import pdb
import numpy as np


def gen_dir_mask(positions, B, h, w, device):  # 获取空间矩阵
    if not isinstance(device, torch.device):
        device = torch.device(device)
    # 生成坐标网格（只需要生成一次）
    x = torch.linspace(0, 1, w, device=device)
    y = torch.linspace(0, 1, h, device=device)
    grid_y, grid_x = torch.meshgrid(y, x)
    # 初始化batch mask
    masks = torch.zeros((B, h, w), device=device)
    # 获取每个句子的方位

    position_map = {
        (0, 0): "top_left",
        (1, 0): "top",
        (2, 0): "top_right",
        (0, 1): "left",
        (1, 1): "middle",
        (2, 1): "right",
        (0, 2): "bottom_left",
        (1, 2): "bottom",
        (2, 2): "bottom_right",
        (-1, -1): "None"
    }
   
    for b, pos in enumerate(positions):
        x = pos[0].item()
        y = pos[1].item()
        direction = position_map[(x,y)]
         # 根据不同方位生成渐变mask
        if direction == "None":
            masks[b] = torch.ones_like(masks[b])
        elif direction == "left":
            masks[b] = 1 - grid_x
        elif direction == "right":
            masks[b] = grid_x
        elif direction == "top":
            masks[b] = 1 - grid_y
        elif direction == "bottom":
            masks[b] = grid_y
        elif direction == "middle":
            center_x, center_y = 0.5, 0.5
            dist_from_center = torch.sqrt((grid_x - center_x)**2 + (grid_y - center_y)**2)
            masks[b] = 1 - torch.clamp(dist_from_center * 2, 0, 1)
        elif direction == "top_left":
            masks[b] = (1 - grid_x) * (1 - grid_y)
        elif direction == "top_right":
            masks[b] = grid_x * (1 - grid_y)
        elif direction == "bottom_left":
            masks[b] = (1 - grid_x) * grid_y
        elif direction == "bottom_right":
            masks[b] = grid_x * grid_y
        else:
            # 默认为中心渐变
            center_x, center_y = 0.5, 0.5
            dist_from_center = torch.sqrt((grid_x - center_x)**2 + (grid_y - center_y)**2)
            masks[b] = 1 - torch.clamp(dist_from_center * 2, 0, 1)

    # 使用sigmoid函数使渐变更平滑
    ### masks = torch.sigmoid(masks * 10 - 5)
    
    # 使用更陡峭的sigmoid函数
    masks = torch.sigmoid(masks * 20 - 10) 
    return masks


def yolobox2label(box, info_img):
    if len(info_img) == 7:
        h, w, nh, nw, dx, dy, _ = info_img
    elif len(info_img) == 6:
        h, w, nh, nw, dx, dy = info_img
    x1, y1, x2, y2 = box[:4]
    box_h = ((y2 - y1) / nh) * h
    box_w = ((x2 - x1) / nw) * w
    y1 = ((y1 - dy) / nh) * h
    x1 = ((x1 - dx) / nw) * w
    label = [x1, y1,x1 + box_w, y1 + box_h]
    return np.concatenate([np.array(label),box[4:]])


def yolobox2label_batch(box, info_img):
    batch_size = box.shape[0]
    # 如果info_img是单个样本的信息，扩展为批量
    if not isinstance(info_img[0], (list, tuple, np.ndarray)):
        info_img = [info_img] * batch_size
    
    results = []
    for i in range(batch_size):
        single_info = info_img[i] if i < len(info_img) else info_img[0]
        
        if len(single_info) == 7:
            h, w, nh, nw, dx, dy, _ = single_info
        elif len(single_info) == 6:
            h, w, nh, nw, dx, dy = single_info
        
        x1, y1, x2, y2 = box[i, :4]
        box_h = ((y2 - y1) / nh) * h
        box_w = ((x2 - x1) / nw) * w
        y1 = ((y1 - dy) / nh) * h
        x1 = ((x1 - dx) / nw) * w
        label = [x1, y1, x1 + box_w, y1 + box_h]
        result = np.concatenate([np.array(label), box[i, 4:]])
        results.append(result)
    
    return np.stack(results, axis=0)


class Net(nn.Module):
    def __init__(self, __C, pretrained_emb, token_size):
        super(Net, self).__init__()
        self.select_num = __C.SELECT_NUM
        self.visual_encoder = visual_encoder(__C).eval()
        self.lang_encoder = language_encoder(__C, pretrained_emb, token_size)

        self.linear_vs = nn.Linear(1024, __C.HIDDEN_SIZE)
        self.linear_ts = nn.Linear(__C.HIDDEN_SIZE, __C.HIDDEN_SIZE)      
        self.head = WeakREChead(__C)
        self.multi_scale_manner = MultiScaleFusion(v_planes=(256, 512, 1024), hiden_planes=1024, scaled=True)
        
        self.convnext_linear = nn.Linear(1536, 1024) ## new add

        self.linear = nn.Linear(768,1024)
        self.linear_sam= nn.Linear(256,1024)
        self.clip_model = CLIPVisionTower(vision_tower = "/data2/lv/checkpoints/openaiclip-vit-base-patch32",input_image_size=224, select_layer=12)       
        self.clip_model.eval()
        self.dino_model = Dinov2Model.from_pretrained('/data2/lv/checkpoints/dinov2-base')
        # self.dino_model = Dinov2Model.from_pretrained('dinov2 model path')
        self.dino_model.eval()
        self.efficientsam = build_efficient_sam_vitt()
        self.efficientsam.eval()
        
        # self.convnext_model, preprocess_train, preprocess_val = open_clip.create_model_and_transforms('clip_convnext model path')
        self.convnext_model, preprocess_train, preprocess_val = open_clip.create_model_and_transforms(
            model_name="convnext_large_d_320",
            pretrained="/data2/lv/checkpoints/laionCLIP-convnext_large_d_320-laion2B-s29B-b131K-ft/open_clip_pytorch_model.bin")
    
        self.linear_router = nn.Linear(1024,4)
        self.lambda_sparse = 0.01
        self.linear_decoder = nn.Sequential(
        nn.Linear(1024, 1024),
        nn.ReLU(),
        nn.Linear(1024, 1024),
        nn.ReLU(),
        nn.Linear(1024, 512))
        self.projector_expert = nn.Sequential(
            nn.AdaptiveAvgPool2d((1,1)),
            nn.Flatten(),
            nn.Linear(1024, 1024),
            nn.ReLU(),
            nn.Linear(1024, 128)
        )
        self.projector_yolo = nn.Sequential(
            nn.AdaptiveAvgPool2d((1,1)),
            nn.Flatten(),
            nn.Linear(1024, 1024),
            nn.ReLU(),
            nn.Linear(1024, 128)
        )
        self.class_num = __C.CLASS_NUM
        # 新增：负样本数量与损失权重/温度
        self.neg_samples = getattr(__C, "NEG_SAMPLE_NUM", 16)
        self.lambda_neg = getattr(__C, "LAMBDA_NEG", 1.0)
        self.temperature_neg = getattr(__C, "TEMP_NEG", 0.07)
        if __C.VIS_FREEZE:
            self.frozen(self.efficientsam)        
        if __C.VIS_FREEZE:
            self.frozen(self.convnext_model)
        if __C.VIS_FREEZE:
            self.frozen(self.clip_model)
        if __C.VIS_FREEZE:
            self.frozen(self.visual_encoder)
        if __C.VIS_FREEZE:
            self.frozen(self.dino_model)

    def frozen(self, module):
        if getattr(module, 'module', False):
            for child in module.module():
                for param in child.parameters():
                    param.requires_grad = False
        else:
            for param in module.parameters():
                param.requires_grad = False

    def re_normalize(self, x):
        # original normalization parameters
        original_mean = torch.tensor([0.485, 0.456, 0.406], device=x.device).view(1, 3, 1, 1)
        original_std = torch.tensor([0.229, 0.224, 0.225], device=x.device).view(1, 3, 1, 1)
        # new normalization parameters
        new_mean = torch.tensor([0.48145466, 0.4578275, 0.40821073], device=x.device).view(1, 3, 1, 1)
        new_std = torch.tensor([0.26862954, 0.26130258, 0.27577711], device=x.device).view(1, 3, 1, 1)
        # unnormalize
        x_unnormalized = x * original_std + original_mean
        # use new normalization parameters
        x_new_pro = (x_unnormalized - new_mean) / new_std
        return x_new_pro
    

    def forward(self, x, y, spatial_iter, info_iter=None, cat=None):
        device = x.device
        # 保证 spatial_iter 在正确的 device 上
        if isinstance(spatial_iter, list):
            spatial_iter = [item.to(device) for item in spatial_iter]
            spatial_iter = torch.stack(spatial_iter, dim=1)
        else:
            spatial_iter = spatial_iter.to(device)

        B = x.shape[0]
        h, w = x.shape[-2:]
        # 保证 cat 在正确的 device，且为 Long 类型，形状为 [B]
        if cat is not None:
            if not torch.is_tensor(cat):
                cat = torch.tensor(cat, device=device, dtype=torch.long)
            else:
                cat = cat.to(device).long()
            if cat.dim() == 0:
                cat = cat.view(1).expand(B)

        with torch.no_grad():
            boxes_all, x_, boxes_sml = self.visual_encoder(x)
        y_ = self.lang_encoder(y)

        x_new_pro = self.re_normalize(x)
        
        resized_image_feature_dino = F.interpolate(x, size=(364, 364), mode='bilinear', align_corners=False)
        resized_image_feature_sam = F.interpolate(x, size=(416, 416), mode='bilinear', align_corners=False)     
          
        # load clip model
        with torch.no_grad():
            clip_feature = self.clip_model(x_new_pro).to(x.device)
        clip_feature = self.linear(clip_feature)
        clip_feature = clip_feature.permute(0, 2, 1).view(clip_feature.size(0), clip_feature.size(2), 13, 13)
        
        #load dino model
        with torch.no_grad():
            dino_feature = self.dino_model(resized_image_feature_dino).last_hidden_state.to(x.device)
        dino_feature = dino_feature[:,1:,:]
        dino_feature = dino_feature.transpose(1, 2).contiguous() .view(dino_feature.size(0),dino_feature.size(2),26,26)
        dino_feature = F.avg_pool2d(dino_feature, kernel_size=2, stride=2)  
        dino_feature = self.linear(dino_feature.permute(0,2,3,1)).permute(0,3,1,2)
        
        #load convnext model
        with torch.no_grad():
            convnext_feature = self.convnext_model.custom_encode_image(x_new_pro).to(x.device) ## new add
        convnext_feature = self.convnext_linear(convnext_feature.permute(0,2,3,1)).permute(0,3,1,2) # new add
        
        #load sam model
        with torch.no_grad():
            sam_feature = self.efficientsam.image_encoder(resized_image_feature_sam).to(x.device)

        sam_feature = self.linear_sam(sam_feature.permute(0,2,3,1))
        sam_feature = sam_feature.permute(0,3,1,2)
        sam_feature = F.avg_pool2d(sam_feature, kernel_size=2, stride=2)

        
        # Vision Multi Scale Fusion
        s, m, l = x_
        x_input = [l, m, s]
        l_new, m_new, s_new = self.multi_scale_manner(x_input)
        
        s_new_original = s_new.clone()
        dynamic_features = [clip_feature, dino_feature, sam_feature, convnext_feature]
        yolo_feature = F.adaptive_avg_pool2d(s_new, (1, 1)).permute(0,2,3,1).squeeze(1) #(64, 1,1024)

        # Calculate the probability distribution of router_logits
        router_logits = self.linear_router(yolo_feature.detach()).squeeze(1)
        router_logits= torch.softmax(router_logits,dim=-1)
        sparse_loss = torch.sum(router_logits * torch.log(router_logits + 1e-10), dim=-1).mean()
        top1_probs, top1_idx = torch.topk(router_logits, 2, dim=1) 
        selected_features = torch.stack(dynamic_features, dim=1)
        selected_feature1 = selected_features[torch.arange(selected_features.size(0)), top1_idx[:, 0]]


        # Get the value of router_logits for the corresponding index
        batch_size = router_logits.size(0)
        selected_logits0 = router_logits[torch.arange(batch_size), top1_idx[:, 0]]
        selected_logits1 = router_logits[torch.arange(batch_size), top1_idx[:, 1]] 

        logits_sum = selected_logits0 + selected_logits1 
        selected_logits0 = selected_logits0 / logits_sum
        selected_logits1 = selected_logits1 / logits_sum


        s_new = s_new * selected_logits0[:, None, None, None] + \
                selected_feature1 * selected_logits1[:, None, None, None]            

        z_expert = self.projector_expert(selected_feature1)
        z_yolo = self.projector_yolo(s_new_original)
        temperature = 0.5
        batch_size = z_expert.size(0)
        z_expert_norm = F.normalize(z_expert, dim=1)
        z_yolo_norm = F.normalize(z_yolo, dim=1)
        similarity_matrix = torch.matmul(z_expert_norm, z_yolo_norm.T)
        positive_sample = torch.diag(similarity_matrix)
        labels = torch.arange(batch_size).to(x.device)
        criterion = nn.CrossEntropyLoss()
        logits = similarity_matrix / temperature
        loss_contrastive = criterion(logits, labels)
        x_ = [s_new, m_new, l_new]

        ### 增加方位相关的考虑
        pmask = gen_dir_mask(spatial_iter, B, h, w, x.device) # pmask.shape=[1, 416, 416]
        pmask = pmask.unsqueeze(1) ### [B,h,w]->[B,1,h,w]

        # Anchor Selection（第一步：置信度挑选网格点，作为候选）
        boxes_sml_new = []
        mean_i = torch.mean(boxes_sml[0], dim=2, keepdim=True)  ### 对每个网格点的多个锚点进行平均，得到该网格点的整体置信度，然后选择置信度最高的几个网格点进行后续处理。
        mean_i = mean_i.squeeze(2)[:, :, 4]
        vals, indices = mean_i.topk(k=int(self.select_num), dim=1, largest=True, sorted=True)
        bs, gridnum, anncornum, ch = boxes_sml[0].shape
        # 构造候选网格布尔掩码
        cand_mask = torch.zeros(bs, gridnum, device=boxes_sml[0].device).scatter(1, indices, 1).bool()

        # 准备空间掩码到网格分辨率
        bsz, feat_dim, hs, ws = x_[0].size()
        pmask_grid = F.interpolate(pmask, size=(hs, ws), mode='bilinear', align_corners=False).view(B, -1)  # [B, gridnum]

        # 第二步：类别筛选（保留与 cat 匹配的锚，其他作为负样本池）
        obj_scores = boxes_sml[0][:, :, :, 4]  # [B, gridnum, A]
        cls_probs = boxes_sml[0][:, :, :, 5:5 + self.class_num]  # [B, gridnum, A, C]
        pred_cls = torch.argmax(cls_probs, dim=-1)  # [B, gridnum, A]
        if cat is not None:
            pos_anchor_mask = pred_cls == cat.view(B, 1, 1)
        else:
            # 若无 cat，全部视为正（退化回原逻辑）
            pos_anchor_mask = torch.ones_like(pred_cls, dtype=torch.bool)
        cand_mask_exp = cand_mask.unsqueeze(-1).expand_as(pos_anchor_mask)
        pos_anchor_mask = pos_anchor_mask & cand_mask_exp
        neg_anchor_mask = (~pos_anchor_mask) & cand_mask_exp

        # 类别概率（用于细化打分）
        if cat is not None:
            cat_idx = cat.view(B, 1, 1, 1).expand(B, gridnum, anncornum, 1)
            cat_prob = torch.gather(cls_probs, dim=-1, index=cat_idx).squeeze(-1)  # [B, gridnum, A]
        else:
            cat_prob = torch.ones_like(obj_scores)

        # 第三步：空间（方位+排序）二次筛选：用 pmask 与 obj*cat_prob 加权到网格，并取 TopK
        pos_scores = obj_scores * cat_prob * pmask_grid.unsqueeze(-1)  # [B, gridnum, A]
        pos_scores = pos_scores * pos_anchor_mask.float()
        grid_pos_scores, _ = pos_scores.max(dim=2)  # [B, gridnum]
        pos_grid_any = pos_anchor_mask.any(dim=2)  # [B, gridnum]
        # 若某样本没有任何正样本，回退到第一步 indices
        final_indices = indices.clone()
        if pos_grid_any.any():
            grid_pos_scores_masked = grid_pos_scores.masked_fill(~pos_grid_any, float('-inf'))
            pos_vals, pos_idx = grid_pos_scores_masked.topk(k=int(self.select_num), dim=1, largest=True, sorted=True)
            # 对于有正样本的样本，用 pos_idx 覆盖；否则保留 indices
            # 通过逐样本掩码进行替换
            replace_mask = pos_grid_any.any(dim=1)  # [B]
            if replace_mask.any():
                final_indices[replace_mask] = pos_idx[replace_mask]

        # 使用最终的正网格 indices 生成 boxes_sml_new
        gather_idx_boxes = final_indices.unsqueeze(-1).unsqueeze(-1).unsqueeze(-1).expand(bs, int(self.select_num), anncornum, ch)
        box_sml_new = torch.gather(boxes_sml[0], 1, gather_idx_boxes)
        boxes_sml_new.append(box_sml_new)

        # 准备全量网格特征与正样本网格特征
        i_all = x_[0].view(bs, feat_dim, hs * ws).permute(0, 2, 1)  # [B, gridnum, C]
        i_new = torch.gather(i_all, 1, final_indices.unsqueeze(-1).expand(bs, int(self.select_num), i_all.size(-1)))  # [B, K, C]
        
        recon_text_feature = self.linear_decoder(i_new)
        recon_text_feature_pooled = recon_text_feature.mean(dim=1,keepdim=True)
        recon_loss = F.mse_loss(recon_text_feature_pooled, y_['flat_lang_feat'].unsqueeze(1))
        
        '''
        (Pdb) i_new.shape
        torch.Size([64, 17, 1024])
        (Pdb) y_['flat_lang_feat'].shape
        torch.Size([64, 512])
        (Pdb) x_new.shape
        torch.Size([64, 17, 512])
        (Pdb) y_new.shape
        torch.Size([64, 1, 512])
        '''
        x_new = self.linear_vs(i_new)
        y_new = self.linear_ts(y_['flat_lang_feat'].unsqueeze(1))

        # 负样本采样与新的对比损失（与文本）
        loss_text_neg = torch.tensor(0.0, device=device)
        if self.training and self.neg_samples > 0:
            # 以网格为单位的负样本打分（来自负锚）
            neg_grid_scores, _ = (obj_scores * neg_anchor_mask.float()).max(dim=2)  # [B, gridnum]
            # 排除已选正网格
            pos_mask_grid = torch.zeros(bs, gridnum, device=device, dtype=torch.bool)
            pos_mask_grid.scatter_(1, final_indices, True)
            neg_grid_scores = neg_grid_scores.masked_fill(pos_mask_grid, float('-inf'))
            neg_k = min(self.neg_samples, gridnum)
            neg_vals, neg_idx = neg_grid_scores.topk(k=neg_k, dim=1, largest=True, sorted=True)
            # 收集负样本网格特征
            i_neg = torch.gather(i_all, 1, neg_idx.unsqueeze(-1).expand(bs, neg_k, i_all.size(-1)))  # [B, neg_k, C]
            x_neg = self.linear_vs(i_neg)  # [B, neg_k, 512]
            # 构造 InfoNCE：正为 x_new 的均值，负为 x_neg
            x_pos_pooled = x_new.mean(dim=1)  # [B, 512]
            y_vec = y_new.squeeze(1)  # [B, 512]
            x_pos_norm = F.normalize(x_pos_pooled, dim=1)
            x_neg_norm = F.normalize(x_neg, dim=2)
            y_norm = F.normalize(y_vec, dim=1)
            pos_sim = torch.sum(x_pos_norm * y_norm, dim=1, keepdim=True)  # [B,1]
            neg_sims = torch.bmm(x_neg_norm, y_norm.unsqueeze(2)).squeeze(2)  # [B, neg_k]
            logits_neg_all = torch.cat([pos_sim, neg_sims], dim=1) / self.temperature_neg  # [B, 1+neg_k]
            labels_neg = torch.zeros(bs, dtype=torch.long, device=device)
            loss_text_neg = criterion(logits_neg_all, labels_neg)
        
        if self.training:
            loss = self.head(x_new, y_new)  ### 对比损失
            total_loss = loss + recon_loss + self.lambda_sparse * sparse_loss + loss_contrastive + self.lambda_neg * loss_text_neg
            return total_loss, loss, recon_loss, self.lambda_sparse * sparse_loss, loss_contrastive
        else:
            predictions_s = self.head(x_new, y_new)
            predictions_list = [predictions_s]
            box_pred = get_boxes(boxes_sml_new, predictions_list,self.class_num)
            return box_pred


def get_boxes(boxes_sml, predictionslist,class_num):
    batchsize = predictionslist[0].size()[0]
    pred = []
    for i in range(len(predictionslist)):
        mask = predictionslist[i].squeeze(1)    # 这是挑选得到的box
        masked_pred = boxes_sml[i][mask]
        refined_pred = masked_pred.view(batchsize, -1, class_num+5)
        refined_pred[:, :, 0] = refined_pred[:, :, 0] - refined_pred[:, :, 2] / 2
        refined_pred[:, :, 1] = refined_pred[:, :, 1] - refined_pred[:, :, 3] / 2
        refined_pred[:, :, 2] = refined_pred[:, :, 0] + refined_pred[:, :, 2]
        refined_pred[:, :, 3] = refined_pred[:, :, 1] + refined_pred[:, :, 3]
        pred.append(refined_pred.data)
    boxes = torch.cat(pred, 1) # boxes.shape=torch.Size([1, 4, 85])
    score = boxes[:, :, 4]
    max_score, ind = torch.max(score, -1)
    ind_new = ind.unsqueeze(1).unsqueeze(1).repeat(1, 1, 5) # tensor([[[3, 3, 3, 3, 3]]], device='cuda:0')
    box_new = torch.gather(boxes, 1, ind_new) # 沿着dim=1去获取值，选取了前五个值
    return box_new  # box_new.shape=torch.Size([1,1,5]), 
    # box_new=tensor([[[1.9059e+02, 2.2368e+02, 3.0263e+02, 3.4765e+02, 3.0768e-01]]], device='cuda:0')