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


def gen_learnable_spatial_mask(positions, B, h, w, device, spatial_params):  # 可学习的空间矩阵生成
    """
    生成可学习的空间掩码，替代固定的gen_dir_mask
    
    Args:
        positions: 位置信息 [B, 2]
        B: batch size
        h, w: 图像高度和宽度
        device: 设备
        spatial_params: 包含可学习参数的字典
    """
    if not isinstance(device, torch.device):
        device = torch.device(device)
    
    # 创建基础网格
    x = torch.linspace(0, 1, w, device=device)
    y = torch.linspace(0, 1, h, device=device)
    grid_y, grid_x = torch.meshgrid(y, x, indexing='ij')
    
    # 初始化掩码
    masks = torch.zeros((B, h, w), device=device)
    
    for b, pos in enumerate(positions):
        x_pos = pos[0].item()
        y_pos = pos[1].item()
        
        # 如果位置为(-1, -1)，表示无空间信息，使用均匀掩码
        if x_pos == -1 and y_pos == -1:
            masks[b] = torch.ones_like(masks[b])
            continue
        
        # 将位置映射到[0,1]范围
        center_x = (x_pos + 1) / 3.0  # 将[-1,0,1,2]映射到[0,1/3,2/3,1]
        center_y = (y_pos + 1) / 3.0
        
        # 计算到中心的距离
        dist_x = grid_x - center_x
        dist_y = grid_y - center_y
        dist_from_center = torch.sqrt(dist_x**2 + dist_y**2)
        
        # 使用可学习参数生成空间掩码
        # 1. 基础高斯分布
        sigma = spatial_params['spatial_scale']  # 控制分布宽度
        gaussian_mask = torch.exp(-dist_from_center**2 / (2 * sigma**2))
        
        # 2. 方向性调整（可学习的方向权重）
        # 计算相对于中心的方向向量
        direction_x = torch.tanh(spatial_params['spatial_w'] * dist_x)  # 可学习的x方向权重
        direction_y = torch.tanh(spatial_params['spatial_b'] * dist_y)  # 可学习的y方向权重
        
        # 3. 组合方向和距离信息
        directional_mask = 1 + spatial_params['spatial_power'] * (direction_x + direction_y)
        
        # 4. 最终掩码：高斯分布 × 方向调整 × 中心偏移
        final_mask = gaussian_mask * directional_mask + spatial_params['spatial_center']
        
        # 5. 归一化到[0,1]范围
        masks[b] = torch.sigmoid(final_mask)
    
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

        # 添加可学习的空间掩码参数
        self.spatial_w = nn.Parameter(torch.tensor(2.0))  # x方向权重，控制水平方向的空间分布
        self.spatial_b = nn.Parameter(torch.tensor(2.0))  # y方向权重，控制垂直方向的空间分布
        self.spatial_power = nn.Parameter(torch.tensor(0.5))  # 方向性强度，控制方向性调整的幅度
        self.spatial_center = nn.Parameter(torch.tensor(0.0))  # 中心偏移量，控制整体掩码的偏移
        self.spatial_scale = nn.Parameter(torch.tensor(0.3))  # 高斯分布宽度，控制空间分布的集中程度
        print(f"spatial_w requires grad: {self.spatial_w.requires_grad}")
        print(f"spatial_b requires grad: {self.spatial_b.requires_grad}")
        print(f"spatial_power requires grad: {self.spatial_power.requires_grad}")
        print(f"spatial_center requires grad: {self.spatial_center.requires_grad}")
        print(f"spatial_scale requires grad: {self.spatial_scale.requires_grad}")


        self.lambda_neg_contrastive = 1.0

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
        loss_visual = criterion(logits, labels)
        x_ = [s_new, m_new, l_new]
        
        # 构建空间参数字典
        spatial_params = {
            'spatial_w': self.spatial_w,
            'spatial_b': self.spatial_b,
            'spatial_power': self.spatial_power,
            'spatial_center': self.spatial_center,
            'spatial_scale': self.spatial_scale
        }
        
        # 使用可学习的空间掩码生成函数
        pmask = gen_learnable_spatial_mask(spatial_iter, B, h, w, x.device, spatial_params) # pmask.shape=[B, 416, 416]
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
        # 第二阶段：在候选框中基于可学习的空间信息进行重排序
        candidate_spatial_conf = spatial_confidence.gather(1, candidate_indices)  # [B, candidate_num]
        
        # 使用可学习的空间奖励计算
        # 1. 空间置信度的非线性变换
        spatial_transformed = torch.sigmoid(self.spatial_power * (candidate_spatial_conf - self.spatial_center))
        
        # 2. 空间奖励：基于可学习参数的自适应权重
        spatial_reward = self.spatial_scale * spatial_transformed
        
        # 3. 在候选框的置信度基础上添加空间奖励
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
        x_neg_new = self.linear_vs(i_neg)   # [B, N_neg, 512]
        y_new = self.linear_ts(y_['flat_lang_feat'].unsqueeze(1))  # [B, 1, 512]

        ### 计算与y_new最相近的一个x_new作为正例；与x_neg_new最远的作为负例，构建对比学习损失；

        if self.training:
            # loss = self.head(x_new, y_new)
            loss = self.head(x_new, y_new, x_neg_new)
            total_loss = loss + recon_loss + self.lambda_sparse * sparse_loss + loss_visual
            return total_loss, loss, recon_loss, self.lambda_sparse * sparse_loss, loss_visual
        else:
            predictions_s = self.head(x_new, y_new, x_neg_new)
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
    