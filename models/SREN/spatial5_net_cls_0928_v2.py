import torch
import torch.nn as nn
from PIL import Image
from models.language_encoder import language_encoder
from models.visual_encoder import visual_encoder
from models.DViN.head import WeakREChead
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
    x = torch.linspace(0, 1, w, device=device)
    y = torch.linspace(0, 1, h, device=device)
    grid_y, grid_x = torch.meshgrid(y, x)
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
        (-1, -1): "None"}
   
    for b, pos in enumerate(positions):
        # print(f"pos:{pos}")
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
            center_x, center_y = 0.5, 0.5
            dist_from_center = torch.sqrt((grid_x - center_x)**2 + (grid_y - center_y)**2)
            masks[b] = 1 - torch.clamp(dist_from_center * 2, 0, 1)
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
        self.dino_model.eval()
        self.efficientsam = build_efficient_sam_vitt()
        self.efficientsam.eval()
        
        self.convnext_model, preprocess_train, preprocess_val = open_clip.create_model_and_transforms(
            model_name="convnext_large_d_320",
            pretrained="/data2/lv/checkpoints/laionCLIP-convnext_large_d_320-laion2B-s29B-b131K-ft/open_clip_pytorch_model.bin")

        # 添加空间掩码的可学习参数
        self.spatial_w = nn.Parameter(torch.tensor(20.0))  # 初始化为20
        self.spatial_b = nn.Parameter(torch.tensor(-10.0))  # 初始化为-10
        # 添加空间奖励计算的可学习参数
        self.spatial_power = nn.Parameter(torch.tensor(0.3))  # 空间置信度压缩指数
        self.spatial_center = nn.Parameter(torch.tensor(0.65))  # 空间奖励中心化偏移量
        self.spatial_scale = nn.Parameter(torch.tensor(0.5))  # 空间奖励缩放系数
        print(f"spatial_w requires grad: {self.spatial_w.requires_grad}")
        print(f"spatial_b requires grad: {self.spatial_b.requires_grad}")
        print(f"spatial_power requires grad: {self.spatial_power.requires_grad}")
        print(f"spatial_center requires grad: {self.spatial_center.requires_grad}")
        print(f"spatial_scale requires grad: {self.spatial_scale.requires_grad}")


        self.lambda_neg_contrastive = 1.0

        self.linear_router = nn.Linear(1024,4)
        self.lambda_sparse = 0.01
        # self.linear_decoder = nn.Sequential(
        # nn.Linear(1024, 1024),
        # nn.ReLU(),
        # nn.Linear(1024, 1024),
        # nn.ReLU(),
        # nn.Linear(1024, 512))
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
    

    def forward(self, x, y, spatial_iter=None, info_iter=None, cat=None):
        device = x.device
        if isinstance(spatial_iter, list):
            spatial_iter = [item.to(device) for item in spatial_iter]
            spatial_iter = torch.stack(spatial_iter, dim=1)
        else:
            spatial_iter = spatial_iter.to(device)

        if cat is not None:
            cat = cat.to(device)

        B = x.shape[0]
        h, w = x.shape[-2:]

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
        
        pmask = gen_dir_mask(spatial_iter, B, h, w, x.device) # pmask.shape=[1, 416, 416]
        pmask = torch.sigmoid(pmask * self.spatial_w + self.spatial_b)
        pmask = pmask.unsqueeze(1) ### [B,h,w]->[B,1,h,w]
        # Anchor Selection
        boxes_sml_new = []
        mean_i = torch.mean(boxes_sml[0], dim=2, keepdim=True)  ### 对每个网格点的多个锚点进行平均，得到该网格点的整体置信度，然后选择置信度最高的几个网格点进行后续处理。
        # 根据mean_i里的中心位置在pmask里的得分值获取空间置信度
        # 将空间置信度和原有置信度相乘，然后再进行如下操作
        boxes_coords = mean_i.squeeze(2)
        # 提取归一化的中心坐标 (x, y) 并转换为图像坐标;;; yolo获得的为xywh（xy为中心坐标）
        # 得到的这个center_x和center_y就是相对于 [416,416]的输入了
        ##### 暂时忽略我填充的空间
        center_x = boxes_coords[:, :, 0].long()  # [B, gridnum],并转换为整数类型 
        center_y = boxes_coords[:, :, 1].long()  # [B, gridnum]


        # # 将归一化坐标转换为图像像素坐标
        # # info_iter 可能是批量元组列表或单一样本
        # center_x_pixel = []
        # center_y_pixel = []
        # for b in range(B):
        #     single_info = info_iter[b] ### 默认是一批次的info_iter
        #     if len(single_info) == 7:
        #         h, w, nh, nw, dx, dy, _ = single_info
        #     elif len(single_info) == 6:
        #         h, w, nh, nw, dx, dy = single_info
        #     else:
        #         raise ValueError(f"info_iter 格式不正确: single_info")
        #     cx = ((center_x[b] * nw) + dx).long().clamp(0, w-1)
        #     cy = ((center_y[b] * nh) + dy).long().clamp(0, h-1)
        #     center_x_pixel.append(cx)
        #     center_y_pixel.append(cy)
        # center_x_pixel = torch.stack(center_x_pixel, dim=0)  # [B, gridnum]
        # center_y_pixel = torch.stack(center_y_pixel, dim=0)  # [B, gridnum]

        # pmask shape: [B, 1, h, w] = [B, 1, 416, 416]
        batch_indices = torch.arange(B, device=x.device).unsqueeze(1).expand(-1, center_x.shape[1])  # [B, gridnum]
        
        spatial_confidence = pmask[batch_indices, 0, center_y, center_x]  # [B, gridnum]
        original_confidence = mean_i.squeeze(2)[:, :, 4]  # [B, gridnum]
        
        # 结合空间置信度和原始置信度
        # way1:乘法 好像不太合适，因为空间置信度我也拿不准
        # mean_i = original_confidence * spatial_confidence  # [B, gridnum]

        # way2:加法，给spatial_confidence一定的空间置信度
        ### 但是直接使用这个的置信度应该还是不准确，因为空间矩阵太均匀分布了
        ### 原始置信度：大部分在 1e-8 到 1e-3 范围，只有少数几个在 0.1-0.3 范围；；；空间置信度：几乎都是 1.0，只有少数位置有变化

        ### way3:使用空间置信度直接进行加权求和
        # Original confidence - min: 0.0000, max: 0.5098, mean: 0.0085
        # Spatial confidence - min: 0.0001, max: 1.0000, mean: 0.9531
        # print(f"Original confidence - min: {original_confidence.min():.4f}, max: {original_confidence.max():.4f}, mean: {original_confidence.mean():.4f}")
        # print(f"Spatial confidence - min: {spatial_confidence.min():.4f}, max: {spatial_confidence.max():.4f}, mean: {spatial_confidence.mean():.4f}")
        # alpha = 0.6
        # mean_i = alpha * original_confidence + (1 - alpha) * spatial_confidence     # (Pdb) p spatial_confidence.shape = torch.Size([32, 169])

        ### way4
        # spatial_compressed = torch.pow(spatial_confidence, 0.2)  # 压缩到[0.6, 1.0]
        # # 3. 空间信息作为小幅度的奖励/惩罚
        # spatial_bonus = (spatial_compressed - 0.8) * 0.1  # 将空间差异映射到[-0.02, 0.02]
        # mean_i = original_confidence + spatial_bonus
        # mean_i = torch.clamp(mean_i, 0, 1)
        '''
        空间置信度变化范围太小（[-0.02, 0.02]）
        对原始置信度的影响微乎其微
        空间信息基本没有发挥作用
        '''

        ### way5
        # spatial_compressed = torch.pow(spatial_confidence, 0.5)  # 压缩到[0.3, 1.0]
        # # 3. 空间信息作为小幅度的奖励/惩罚
        # spatial_bonus = (spatial_compressed - 0.65) * 0.5  # 将空间差异映射到[-0.02, 0.02]
        # mean_i = original_confidence + spatial_bonus
        # mean_i = torch.clamp(mean_i, 0, 1)


        ### 保持和之前的一样
        # vals, indices = mean_i.topk(k=int(self.select_num), dim=1, largest=True, sorted=True)
        # bs, gridnum, anncornum, ch = boxes_sml[0].shape
        # bs_, selnum = indices.shape
        # box_sml_new = boxes_sml[0].masked_select(
        #     torch.zeros(bs, gridnum).to(boxes_sml[0].device).scatter(1, indices, 1).bool().unsqueeze(2).unsqueeze(
        #         3).expand(bs, gridnum, anncornum, ch)).contiguous().view(bs, selnum, anncornum, ch)
        # boxes_sml_new.append(box_sml_new)


        # 第一阶段：基于原始置信度选择更多候选框（保证有目标）
        bs, gridnum, anncornum, ch = boxes_sml[0].shape
        candidate_num = min(int(self.select_num * 2), gridnum)  # 选择2倍数量的候选框
        candidate_vals, candidate_indices = original_confidence.topk(k=candidate_num, dim=1, largest=True, sorted=True)
        # 第二阶段：在候选框中基于空间信息进行重排序
        candidate_spatial_conf = spatial_confidence.gather(1, candidate_indices)  # [B, candidate_num]
        # 空间信息作为奖励因子，而不是直接替换置信度
        spatial_reward = torch.pow(candidate_spatial_conf, self.spatial_power)  # 使用可学习参数
        spatial_reward = (spatial_reward - self.spatial_center) * self.spatial_scale  # 使用可学习参数
        # 在候选框的置信度基础上添加空间奖励
        enhanced_confidence = candidate_vals + spatial_reward
        enhanced_confidence = torch.clamp(enhanced_confidence, 0, 1)
        # 从候选框中重新选择最终的框
        final_vals, final_relative_indices = enhanced_confidence.topk(k=int(self.select_num), dim=1, largest=True, sorted=True)
        # 将相对索引转换为绝对索引
        indices = candidate_indices.gather(1, final_relative_indices)
        # 后续处理保持不变
        bs_, selnum = indices.shape
        box_sml_new = boxes_sml[0].masked_select(
            torch.zeros(bs, gridnum).to(boxes_sml[0].device).scatter(1, indices, 1).bool().unsqueeze(2).unsqueeze(
                3).expand(bs, gridnum, anncornum, ch)).contiguous().view(bs, selnum, anncornum, ch)
        boxes_sml_new.append(box_sml_new)


        batchsize, dim, h, w = x_[0].size()  # dim = 1024
        i_all = x_[0].view(batchsize, dim, h * w).permute(0, 2, 1)  # [bs, gridnum, 1024]
        i_new = i_all.masked_select(torch.zeros(bs, gridnum).to(i_all.device).scatter(1, indices, 1).
                bool().unsqueeze(2).expand(bs, gridnum, dim)).contiguous().view(bs, selnum, dim)
        

        # 基于两阶段选择：第二阶段过滤掉的候选作为负样本；最终保留的作为正样本
        cand_mask = torch.zeros(bs, gridnum, device=indices.device, dtype=torch.bool).scatter(1, candidate_indices, True)
        final_mask = torch.zeros(bs, gridnum, device=indices.device, dtype=torch.bool).scatter(1, indices, True)
        stage2_neg_mask = cand_mask & (~final_mask)
        i_neg = i_all.masked_select(stage2_neg_mask.unsqueeze(2).expand(bs, gridnum, dim)).contiguous().view(bs, -1, dim)

        recon_text_feature = self.linear_decoder(i_new)
        recon_text_feature_pooled = recon_text_feature.mean(dim=1,keepdim=True)
        recon_loss = F.mse_loss(recon_text_feature_pooled, y_['flat_lang_feat'].unsqueeze(1))

        # Anchor-based Contrastive Learning
        x_new = self.linear_vs(i_new)  # [B, selnum, 512]
        y_new = self.linear_ts(y_['flat_lang_feat'].unsqueeze(1))  # [B, 1, 512]

        # pdb.set_trace()
        # 新的正负对比损失（InfoNCE）：正=最终保留(视觉经linear_vs投影到512后再均值)；负=候选集中被第二阶段剔除的特征(同样投影到512)
        # 文本特征已为512维，无需额外投影
        # i_new.shape=torch.Size([64, 17, 1024])
        # pos_feat.shape=torch.Size([64, 512])
        # text_feat.shape=torch.Size([64, 512])
        
        ## v1版本--55.81
        #pos_feat = F.normalize(self.linear_vs(i_new).mean(dim=1), dim=-1)  # [B, 512]
        #text_feat = F.normalize(y_['flat_lang_feat'], dim=-1)              # [B, 512]

        ## v2版本为
        # pos_feat = F.normalize(self.linear_vs(i_new).mean(dim=1), dim=-1)  # [B, 512]
        # text_feat = F.normalize(self.linear_ts(y_['flat_lang_feat']), dim=-1)       

        ## V3版本
        pos_feat = self.linear_vs(i_new).mean(dim=1)
        text_feat = self.linear_ts(y_['flat_lang_feat']) 

        # 正相似度
        # pos_sim.shape=torch.Size([64])
        pos_sim = torch.einsum('bc,bc->b', pos_feat, text_feat).unsqueeze(1)          # [B, 1]
        # 负相似度（同样本内第二阶段过滤掉的候选）
        if i_neg.numel() > 0:
            # v1/v2
            # neg_feat = F.normalize(self.linear_vs(i_neg), dim=-1)          # [B, N_neg, 512]

            # v3
            neg_feat = self.linear_vs(i_neg)
            neg_sim = torch.einsum('bc,bnc->bn', text_feat, neg_feat)      # [B, N_neg] = torch.Size([64, 17])
            logits_infonce = torch.cat([pos_sim, neg_sim], dim=1)          # [B, 1+N_neg]
        else:
            logits_infonce = pos_sim                                       # [B, 1] 极端情况：无负样本
        logits_infonce = logits_infonce / 0.07  # 温度
        targets_infonce = torch.zeros(bs, dtype=torch.long, device=logits_infonce.device)
        neg_contrastive_loss = F.cross_entropy(logits_infonce, targets_infonce)

        if self.training:
            loss = self.head(x_new, y_new)
            total_loss = loss + recon_loss + self.lambda_sparse * sparse_loss + loss_contrastive + self.lambda_neg_contrastive * neg_contrastive_loss
            return total_loss, loss, recon_loss, self.lambda_sparse * sparse_loss, loss_contrastive, self.lambda_neg_contrastive * neg_contrastive_loss
        else:
            predictions_s = self.head(x_new, y_new)
            predictions_list = [predictions_s]
            box_pred = get_boxes_cls(boxes_sml=boxes_sml_new, predictionslist=predictions_list, class_num=self.class_num, conf_thresh=0.5, cat=cat)
            return box_pred



#### 原有的获取boxes的代码，不考虑box的类别等等，单纯使用置信度去获取最终的结果
def get_boxes(boxes_sml, predictionslist, class_num):
    # boxes_sml - list - len=1, boxes_sml[0].shape=torch.Size([1, 17, 4, 85])
    # predictionslist[0].shape = torch.Size([1, 1, 17])
    # predictionslist[0] = tensor([[[False, False, False, False, False, False, False, False, False, False, False, False, False,  True, False, False, False]]], device='cuda:0')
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
    return box_new



### 采用阈值的方法过滤掉不符合要求的cls的框
def get_boxes_cls(boxes_sml, predictionslist, class_num, conf_thresh=0.5, cat=None):
    if cat is None:
        # boxes_sml - list - len=1, boxes_sml[0].shape=torch.Size([1, 17, 4, 85])
        # predictionslist[0].shape = torch.Size([1, 1, 17])
        # predictionslist[0] = tensor([[[False, False, False, False, False, False, False, False, False, False, False, False, False,  True, False, False, False]]], device='cuda:0')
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

    else:
        batch_size = predictionslist[0].size()[0]
        pred = []
        
        # Step 1: 收集并转换所有预测层的框
        for i in range(len(predictionslist)):
            mask = predictionslist[i].squeeze(1)
            masked_pred = boxes_sml[i][mask]
            refined_pred = masked_pred.view(batch_size, -1, class_num + 5)
            refined_pred[..., 0] = refined_pred[..., 0] - refined_pred[..., 2] / 2
            refined_pred[..., 1] = refined_pred[..., 1] - refined_pred[..., 3] / 2
            refined_pred[..., 2] = refined_pred[..., 0] + refined_pred[..., 2]
            refined_pred[..., 3] = refined_pred[..., 1] + refined_pred[..., 3]
            pred.append(refined_pred.data)
        
        # 拼接所有预测框 [batch, total_boxes, 85]
        boxes = torch.cat(pred, dim=1)
        total_boxes = boxes.shape[1]
        cls_probs = boxes[..., 5:]  # 类别概率 [batch, total_boxes, class_num]
        
        # 获取目标类别的概率
        cat_exp = cat.view(batch_size, 1, 1).expand(-1, total_boxes, 1)
        # 目标类别的概率 [batch, total_boxes]
        target_cls_probs = torch.gather(cls_probs, dim=2, index=cat_exp).squeeze(-1)
        
        # 过滤目标类别概率大于阈值的框
        valid_detections = target_cls_probs > conf_thresh  # [batch, total_boxes]
        
        confidences = boxes[:, :, 4]  # 目标置信度 [batch, total_boxes]
        
        # 对于没有满足条件的框的情况，退化为选择置信度最高的框
        has_valid_targets = torch.any(valid_detections, dim=1)  # [batch]
        final_confidences = torch.where(
            has_valid_targets.unsqueeze(1),
            torch.where(valid_detections, confidences, torch.tensor(-1.0, device=confidences.device)),
            confidences
        )
        
        _, max_indices = torch.max(final_confidences, dim=1)  # [batch]
        batch_indices = torch.arange(batch_size, device=boxes.device)
        selected_boxes = boxes[batch_indices, max_indices, :5].unsqueeze(1)  # [batch, 1, 5]
        return selected_boxes
    