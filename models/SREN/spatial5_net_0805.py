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
    masks = torch.sigmoid(masks * 10 - 5)
    
    return masks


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
        # self.clip_model = CLIPVisionTower(vision_tower = "clip model path",input_image_size=224, select_layer=12)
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
            pretrained="/data2/lv/checkpoints/laionCLIP-convnext_large_d_320-laion2B-s29B-b131K-ft/open_clip_pytorch_model.bin"
        )
    
        self.linear_router = nn.Linear(1024,4)
        self.lambda_sparse = 0.01
        self.lambda_spatial_sparse = 0.001  # 空间权重稀疏性损失权重
        self.linear_decoder = nn.Sequential(
        nn.Linear(1024, 1024),
        nn.ReLU(),
        nn.Linear(1024, 1024),
        nn.ReLU(),
        nn.Linear(1024, 512)  
        )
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

        ## 0724
        spatial_C = 1024
        lang_dim = 512

        # 针对低分辨率(13×13)优化的spatial_mlp
        self.spatial_mlp = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=3, padding=1),  # 增加通道数
            nn.ReLU(),
            nn.Conv2d(32, 64, kernel_size=3, padding=1),  # 添加中间层
            nn.ReLU(),
            nn.Conv2d(64, spatial_C, kernel_size=1)  # 输出1024通道
        )
        ## 0724 保留了部分空间信息，还有优化空间
        self.recon_mlp = nn.Sequential(
            nn.AdaptiveAvgPool2d((2, 2)),  # [B, C, 2, 2] 
            nn.Flatten(),                  # [B, C*4]
            nn.Linear(spatial_C*4, 1024),
            nn.ReLU(),
            nn.Linear(1024, lang_dim)
        )
        self.spatial_attn = nn.MultiheadAttention(embed_dim=spatial_C, num_heads=8)
        
        # 空间权重生成网络（用于生成空间权重，但不在dynamic_feat中融合）
        self.spatial_weight_net = nn.Sequential(
            nn.Linear(2560, 1024),
            nn.ReLU(),
            nn.Linear(1024, 512),
            nn.ReLU(),
            nn.Linear(512, 256),
            nn.ReLU(),
            nn.Linear(256, 1),
            nn.Sigmoid()  # 输出0-1之间的空间权重
        )

        # 简化：锚点位置编码器（保持5维输入）
        self.anchor_position_encoder = nn.Sequential(
            nn.Linear(5, 64),  # 5维锚点坐标信息 (x, y, w, h, conf)
            nn.ReLU(),
            nn.Linear(64, 128),
            nn.ReLU(),
            nn.Linear(128, 256)
        )
        
        # 简化：空间特征重建网络
        self.spatial_reconstruction_net = nn.Sequential(
            nn.Linear(256, 512),  # [锚点位置特征]
            nn.ReLU(),
            nn.Linear(512, 256),
            nn.ReLU(),
            nn.Linear(256, 1024)  # 重建空间特征
        )
        
        # 简化：改进的空间特征融合网络（结合方位词和全局视觉特征）
        self.enhanced_spatial_fusion = nn.Sequential(
            nn.Linear(1024 + 512 + 1024, 1024),  # [空间特征 + 文本特征 + 全局视觉特征]
            nn.ReLU(),
            nn.Linear(1024, 1024),
            nn.ReLU(),
            nn.Linear(1024, 1024)
        )


    def frozen(self, module):
        if getattr(module, 'module', False):
            for child in module.module():
                for param in child.parameters():
                    param.requires_grad = False
        else:
            for param in module.parameters():
                param.requires_grad = False

    def enhanced_anchor_selection(self, boxes_sml, text_feat, spatial_feat, visual_feat, select_num):
        """
        简化的锚点选择方法
        主要功能：获取锚点位置信息，与空间特征做重建损失
        """
        bs, gridnum, anncornum, ch = boxes_sml[0].shape
        
        # 1. 提取锚点位置信息（保持5维）
        anchor_coords = boxes_sml[0][:, :, :, :5]  # [B, gridnum, anncornum, 5] - (x, y, w, h, conf)
        anchor_coords_flat = anchor_coords.reshape(bs * gridnum * anncornum, 5)
        
        # 2. 编码锚点位置（5维 -> 256维）
        anchor_pos_encoded = self.anchor_position_encoder(anchor_coords_flat)  # [B*gridnum*anncornum, 256]
        anchor_pos_encoded = anchor_pos_encoded.reshape(bs, gridnum, anncornum, 256)
        
        # 3. 空间特征重建损失
        # 直接用锚点位置信息重建空间特征
        anchor_pos_flat = anchor_pos_encoded.reshape(bs * gridnum * anncornum, 256)
        reconstructed_spatial = self.spatial_reconstruction_net(anchor_pos_flat)  # [B*gridnum*anncornum, 1024]
        reconstructed_spatial = reconstructed_spatial.reshape(bs, gridnum, anncornum, 1024)
        
        # 扩展空间特征到锚点维度用于比较
        spatial_feat_expanded = spatial_feat.unsqueeze(1).unsqueeze(2).expand(bs, gridnum, anncornum, 1024)
        
        # 4. 计算重建损失
        spatial_reconstruction_loss = F.mse_loss(reconstructed_spatial, spatial_feat_expanded)
        
        # 5. 简单的锚点选择（基于原始置信度和重建质量）
        original_conf = anchor_coords[:, :, :, 4]  # [B, gridnum, anncornum]
        
        # 计算重建质量分数（重建误差越小，分数越高）
        reconstruction_quality = torch.exp(-torch.norm(reconstructed_spatial - spatial_feat_expanded, dim=-1) / 100)
        
        # 结合原始置信度和重建质量
        combined_scores = 0.8 * original_conf + 0.2 * reconstruction_quality
        
        # 选择最佳锚点
        mean_combined_scores = torch.mean(combined_scores, dim=2)  # [B, gridnum]
        vals, indices = mean_combined_scores.topk(k=int(select_num), dim=1, largest=True, sorted=True)
        
        return indices, combined_scores, spatial_feat_expanded, spatial_reconstruction_loss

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
    

    def forward(self, x, y, spatial_iter):
        device = x.device
        # 保证 spatial_iter 在正确的 device 上
        if isinstance(spatial_iter, list):
            spatial_iter = [item.to(device) for item in spatial_iter]
            spatial_iter = torch.stack(spatial_iter, dim=1)
        else:
            spatial_iter = spatial_iter.to(device)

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

        # 生成空间特征
        pmask = gen_dir_mask(spatial_iter, B, h, w, x.device) # pmask.shape=[1, 416, 416]
        pmask = pmask.unsqueeze(1) ### [B,h,w]->[B,1,h,w]
        # 先下采样到目标尺寸，再通过MLP获取抽象特征
        pmask = F.interpolate(pmask, size=(13, 13), mode='bilinear', align_corners=False)
        pmask_new = self.spatial_mlp(pmask) # pmask_new.shape=[1, 1024, 13, 13]

       
        text_feat = y_['flat_lang_feat']  # [B, 512]
        # 将所有融合特征堆叠
        fused_features_stack = torch.stack(dynamic_features, dim=1)  # [B, 4, C, H, W]

        yolo_feature = F.adaptive_avg_pool2d(s_new, (1, 1)).permute(0,2,3,1).squeeze(1) #(64, 1,1024)

        # Calculate the probability distribution of router_logits
        router_logits = self.linear_router(yolo_feature.detach()).squeeze(1)
        router_logits= torch.softmax(router_logits,dim=-1)
        sparse_loss = torch.sum(router_logits * torch.log(router_logits + 1e-10), dim=-1).mean()
        top1_probs, top1_idx = torch.topk(router_logits, 2, dim=1) 

        # 使用router选择融合特征
        selected_fused_feature1 = fused_features_stack[torch.arange(fused_features_stack.size(0)), top1_idx[:, 0]]
        selected_fused_feature2 = fused_features_stack[torch.arange(fused_features_stack.size(0)), top1_idx[:, 1]]

        # Get the value of router_logits for the corresponding index
        batch_size = router_logits.size(0)
        selected_logits0 = router_logits[torch.arange(batch_size), top1_idx[:, 0]]
        selected_logits1 = router_logits[torch.arange(batch_size), top1_idx[:, 1]] 

        logits_sum = selected_logits0 + selected_logits1 
        selected_logits0 = selected_logits0 / logits_sum
        selected_logits1 = selected_logits1 / logits_sum

        # 使用router选择的特征进行加权融合（保持原有逻辑）
        s_new = selected_fused_feature1 * selected_logits0[:, None, None, None] + \
                selected_fused_feature2 * selected_logits1[:, None, None, None]

        z_expert = self.projector_expert(selected_fused_feature1)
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


        # 锚点选择：使用新的空间特征和文本特征对锚点进行筛选
        boxes_sml_new = []
        bs, gridnum, anncornum, ch = boxes_sml[0].shape
        
        # 1. 生成新的空间特征（方位词 + 文本特征 + 全局视觉特征）
        spatial_feat_global = F.adaptive_avg_pool2d(pmask_new, (1, 1)).squeeze(-1).squeeze(-1)  # [B, 1024]
        visual_feat_global = F.adaptive_avg_pool2d(s_new, (1, 1)).squeeze(-1).squeeze(-1)  # [B, 1024]
        text_feat = y_['flat_lang_feat']  # [B, 512]
        
        # 2. 融合生成新的空间特征
        enhanced_spatial_input = torch.cat([
            spatial_feat_global,  # 空间特征（方位词信息）
            text_feat,           # 文本特征
            visual_feat_global   # 全局视觉特征（物体信息）
        ], dim=-1)  # [B, 2560]
        new_spatial_feat = self.enhanced_spatial_fusion(enhanced_spatial_input)  # [B, 1024]
        
        # 3. 使用新的空间特征对锚点进行筛选
        indices, combined_scores, spatial_feat_expanded, spatial_reconstruction_loss = self.enhanced_anchor_selection(
            boxes_sml, text_feat, new_spatial_feat, visual_feat_global, self.select_num
        )
        
        # 提取选中的锚点
        box_sml_new = boxes_sml[0].masked_select(
            torch.zeros(bs, gridnum).to(boxes_sml[0].device).scatter(1, indices, 1).bool().unsqueeze(2).unsqueeze(
                3).expand(bs, gridnum, anncornum, ch)).contiguous().view(bs, int(self.select_num), anncornum, ch)
        boxes_sml_new.append(box_sml_new)

        # 提取对应的视觉特征
        batchsize, dim, h, w = x_[0].size()
        i_new = x_[0].view(batchsize, dim, h * w).permute(0, 2, 1)
        bs, gridnum, ch = i_new.shape
        i_new = i_new.masked_select(
            torch.zeros(bs, gridnum).to(i_new.device).scatter(1, indices, 1).
                bool().unsqueeze(2).expand(bs, gridnum,ch)).contiguous().view(bs, int(self.select_num), ch)
        
        recon_text_feature = self.linear_decoder(i_new)
        #pooling
        recon_text_feature_pooled = recon_text_feature.mean(dim=1,keepdim=True)
        recon_loss = F.mse_loss(recon_text_feature_pooled, y_['flat_lang_feat'].unsqueeze(1))
        
        # Anchor-based Contrastive Learning
        x_new = self.linear_vs(i_new)
        y_new = self.linear_ts(y_['flat_lang_feat'].unsqueeze(1))
        if self.training:
            loss = self.head(x_new, y_new, )
            
            # 新增：空间重建损失
            # 鼓励模型学习锚点位置信息与空间特征的关系
            spatial_reconstruction_loss = spatial_reconstruction_loss
            
            total_loss = loss + recon_loss + self.lambda_sparse * sparse_loss + loss_contrastive + \
                        0.1 * spatial_reconstruction_loss
            
            return total_loss, loss, recon_loss, self.lambda_sparse * sparse_loss, loss_contrastive, \
                spatial_reconstruction_loss
        else:
            predictions_s = self.head(x_new, y_new)
            predictions_list = [predictions_s]
            box_pred = get_boxes(boxes_sml_new, predictions_list,self.class_num)
            return box_pred


def get_boxes(boxes_sml, predictionslist,class_num):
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
    # box_new=tensor([[[1.9059e+02, 2.2368e+02, 3.0263e+02, 3.4765e+02, 3.0768e-01]]], device='cuda:0')

'''
训练得到的 /data2/lv/DViN/logs/refcoco/30019/ckpt/det_best.pth中convnext是1536维度
RuntimeError: Error(s) in loading state_dict for Net:
        size mismatch for convnext_linear.weight: copying a param with shape torch.Size([1024, 1536]) from checkpoint, the shape in current model is torch.Size([1024, 768])
'''