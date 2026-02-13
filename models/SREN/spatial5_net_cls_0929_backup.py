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
        loss_contrastive = criterion(logits, labels)
        x_ = [s_new, m_new, l_new]
        
        # 1. 空间掩码 (pmask) 计算 - **保持不变，参数可更新**
        pmask = gen_dir_mask(spatial_iter, B, h, w, x.device) 
        # pmask = sigmoid(pmask * spatial_w + spatial_b) -> 保证 pmask 的梯度流向 spatial_w/b
        pmask = torch.sigmoid(pmask * self.spatial_w + self.spatial_b)
        # pmask.shape: [B, h, w]

        # 2. 准备原始置信度和空间置信度
        mean_i = torch.mean(boxes_sml[0], dim=2, keepdim=True) 
        boxes_coords = mean_i.squeeze(2) # [B, gridnum, 5]
        center_x = boxes_coords[:, :, 0].long() # 归一化 x 坐标转换为特征图索引
        center_y = boxes_coords[:, :, 1].long() # 归一化 y 坐标转换为特征图索引
        
        # 从 pmask 中采样空间置信度
        batch_indices = torch.arange(B, device=x.device).unsqueeze(1).expand(-1, center_x.shape[1])
        spatial_confidence = pmask[batch_indices, center_y, center_x]  # [B, gridnum]
        original_confidence = mean_i.squeeze(2)[:, :, 4]               # [B, gridnum]
        
        # 3. 计算增强的置信度 (Enhanced Confidence)
        # 空间奖励 (Spatial Reward)
        # spatial_reward 依然保持为可微分的，梯度可以流回 spatial_power/center/scale
        spatial_reward = torch.pow(spatial_confidence, self.spatial_power) 
        spatial_reward = (spatial_reward - self.spatial_center) * self.spatial_scale 
        
        # 增强置信度
        enhanced_confidence = original_confidence + spatial_reward
        # 确保置信度在合理范围，虽然这部分会截断梯度，但在 Softmax 之前影响不大
        enhanced_confidence = torch.clamp(enhanced_confidence, min=1e-6, max=1) 
        
        # 4. 可微分的软选择 (Soft Selection)
        
        # 使用 Softmax 将置信度转换为权重。引入温度tau可以控制软选择的“硬度”。
        # 这里为了简化，先不引入额外的温度参数，直接使用 Softmax
        # 也可以使用 topk 后的 Enhanced Confidence 计算 Softmax，模拟 Soft-TopK
        # Softmax over ALL grid cells (gridnum)
        soft_weights = F.softmax(enhanced_confidence * 10, dim=1) # 乘以一个大数（如10）让分布更尖锐
        
        # 5. 计算软选择特征 (Soft Selected Feature)

        # 所有网格的特征
        batchsize, dim, h_feat, w_feat = x_[0].size()
        i_all = x_[0].view(batchsize, dim, h_feat * w_feat).permute(0, 2, 1) # [B, gridnum, D]
        gridnum, ch = i_all.shape[1:]

        # i_soft = sum(i_all[i] * soft_weights[i]) for all grid cells
        # [B, 1, gridnum] * [B, gridnum, D] -> [B, 1, D]
        # 得到一个可微分的、聚合了所有网格信息的特征向量
        i_soft = torch.bmm(soft_weights.unsqueeze(1), i_all).squeeze(1).unsqueeze(1) # [B, 1, D]
        
        # 6. 计算用于损失的特征和边界框（Soft Box Feature）
        
        # 对于边界框，直接使用软权重对所有原始 box 预测（4个锚点）进行加权求和
        # boxes_sml[0].shape: [B, gridnum, anncornum, ch]
        # anncornum=4, ch=85
        # Soft-Selected Bounding Box Prediction: [B, anncornum, ch]
        # [B, 1, gridnum] * [B, gridnum, anncornum*ch] -> [B, 1, anncornum*ch]
        
        boxes_flat = boxes_sml[0].view(B, gridnum, -1) # [B, gridnum, 4*85]
        soft_boxes_flat = torch.bmm(soft_weights.unsqueeze(1), boxes_flat).squeeze(1) # [B, 4*85]
        # 重新整理成 [B, 4, 85]
        soft_boxes_new = soft_boxes_flat.view(B, anncornum, ch) 
        
        # ❗️ 警告：在推理（Eval）时，Soft Selection 很难直接转换为一个具体的 Box。
        # Eval 逻辑需要调整：简单地使用 Softmax 权重最高的索引来取硬性 Box。
        if not self.training:
            # 训练时使用 i_soft，推理时使用权重最高的那个网格的特征（硬选择）
            # 这部分保持和原来的硬性 topk 逻辑一致，但只取一个最相关的特征进行解码
            max_conf, max_idx = enhanced_confidence.max(dim=1, keepdim=True) # [B, 1]
            indices = max_idx # [B, 1]
            bs_, selnum = indices.shape
            box_sml_new = boxes_sml[0].masked_select(
                torch.zeros(bs, gridnum).to(boxes_sml[0].device).scatter(1, indices, 1).bool().unsqueeze(2).unsqueeze(
                    3).expand(bs, gridnum, anncornum, ch)).contiguous().view(bs, selnum, anncornum, ch)
            boxes_sml_new.append(box_sml_new)

            i_new = i_all.masked_select(torch.zeros(bs, gridnum).to(i_all.device).scatter(1, indices, 1).
                                    bool().unsqueeze(2).expand(bs, gridnum,ch)).contiguous().view(bs, selnum, ch)
            # ⚠️ i_new (Eval) 是 [B, 1, D]，与 i_soft (Train) 的形状一致
            
        
        # ----------------------------------------------------
        # 损失计算 (使用可微分的 i_soft / soft_boxes_new)
        # ----------------------------------------------------
        
        # **在训练模式下，使用 i_soft 代替原来的 i_new**
        final_vis_feat = i_soft if self.training else i_new
        final_boxes = [soft_boxes_new] if self.training else boxes_sml_new
        
        
        # 重构损失
        # i_soft.shape=[B, 1, D]
        recon_text_feature = self.linear_decoder(final_vis_feat) 
        recon_text_feature_pooled = recon_text_feature.mean(dim=1,keepdim=True) # [B, 1, 512]
        recon_loss = F.mse_loss(recon_text_feature_pooled, y_['flat_lang_feat'].unsqueeze(1))
        
        # Anchor-based Contrastive Learning
        # x_new = self.linear_vs(i_new) 
        # y_new = self.linear_ts(y_['flat_lang_feat'].unsqueeze(1)) 
        
        # InfoNCE 对比损失 (现在只计算正样本损失，负样本逻辑被移除，因为 Softmax 已经是对所有样本的软选择)
        # 我们可以采用 batch-wise 对比损失
        pos_feat = F.normalize(self.linear_vs(final_vis_feat).squeeze(1), dim=-1) # [B, 512]
        text_feat = F.normalize(y_['flat_lang_feat'], dim=-1)                     # [B, 512]
        
        # Batch-wise InfoNCE Loss (Vision <-> Text)
        logits_infonce = torch.matmul(pos_feat, text_feat.T) / 0.07 # [B, B]
        targets_infonce = torch.arange(B, dtype=torch.long, device=logits_infonce.device)
        
        # 视觉到文本的损失
        neg_contrastive_loss_v2t = F.cross_entropy(logits_infonce, targets_infonce)
        # 文本到视觉的损失
        neg_contrastive_loss_t2v = F.cross_entropy(logits_infonce.T, targets_infonce)
        
        # 最终对比损失
        neg_contrastive_loss = (neg_contrastive_loss_v2t + neg_contrastive_loss_t2v) / 2.0


        if self.training:
            # 原有的 Head 损失（可能是一个回归或分类损失）
            # 由于 i_soft 是一个聚合特征 [B, 1, D]，我们需要调整 Head 的输入
            x_new = self.linear_vs(final_vis_feat)  # [B, 1, 512]
            y_new = self.linear_ts(y_['flat_lang_feat'].unsqueeze(1)) # [B, 1, 512]
            
            # 使用软选择边界框进行损失计算
            loss = self.head(x_new, y_new, final_boxes) # ⚠️ 假设 head 支持处理 [B, 1, 512] 和 [B, 4, 85]
            
            total_loss = loss + recon_loss + self.lambda_sparse * sparse_loss + loss_contrastive + neg_contrastive_loss
            return total_loss, loss, recon_loss, self.lambda_sparse * sparse_loss, loss_contrastive, neg_contrastive_loss
        else:
            # 评估时使用硬选择特征和边界框
            x_new = self.linear_vs(final_vis_feat)  # [B, 1, 512]
            y_new = self.linear_ts(y_['flat_lang_feat'].unsqueeze(1))
            
            predictions_s = self.head(x_new, y_new)
            predictions_list = [predictions_s]
            
            # 评估时使用的 boxes_sml_new 是硬选择的，只包含一个网格的 4 个锚点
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
    