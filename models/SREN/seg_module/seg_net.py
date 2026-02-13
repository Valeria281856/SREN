import sys
sys.path.append("/data2/lv/DViN")
import torch
import torch.nn as nn
from PIL import Image
from models.language_encoder import language_encoder
from models.visual_encoder import visual_encoder
# from models.RefCLIP.head import WeakREChead
from models.DViN.seg_head import WeakREShead
from models.network_blocks import MultiScaleFusion
import open_clip
from torch.nn import ModuleList, Linear
import torch.nn.functional as F
from models.clip_encoder import CLIPVisionTower
from transformers import logging
from transformers import Dinov2Model
from EfficientSAM.efficient_sam import build_efficient_sam_vitt, build_efficient_sam_vits
from EfficientSAM.efficient_sam.efficient_sam import EfficientSam
logging.set_verbosity_error()
import pdb
from transformers import ConvNextModel, ConvNextConfig
from transformers import ConvNextImageProcessor, ConvNextForImageClassification
from transformers import CLIPVisionModel
import time
from ultralytics import YOLO


class CustomModel(YOLO):
    def __init__(self, model="yolov8n-seg.pt"):
        super().__init__(model)
        self.features = []  # 存储特征图
        self.hooks = []     # 存储钩子引用
    
    def __call__(self, source=None, stream=False, **kwargs):
        # 清空特征存储
        self.features = []
        
        # 注册钩子捕获特征
        def hook(module, input, output):
            self.features.append(output.detach().clone())
        
        # 获取模型层
        model = self.model.model
        
        # 注册钩子到特定层 (根据YOLOv8结构)
        hook1 = model[15].register_forward_hook(hook)  # 13x13特征图
        hook2 = model[18].register_forward_hook(hook)  # 26x26特征图
        hook3 = model[21].register_forward_hook(hook)  # 52x52特征图
        self.hooks = [hook1, hook2, hook3]
        
        # 原始调用
        results = super().__call__(source, stream, **kwargs)
        predictor = self.predictor
        
        # 移除钩子
        for hook in self.hooks:
            hook.remove()
        self.hooks = []
        
        # 返回结果、原始预测和特征图
        return results, predictor.raw_preds, self.features


def calculate_feature_sizes(input_size):
    return {
        'large': input_size // 8,
        'medium': input_size // 16,
        'small': input_size // 32
    }



# 通用 boxes_sml 提取函数
def extract_boxes_sml(y):
    feature_maps = y[1][0]
    
    # 计算每个尺度的位置数
    num_positions = [fmap.shape[2] * fmap.shape[3] for fmap in feature_maps]
    
    # 检测输出
    detection_output = y[0]
    B = y[0].shape[0]
    out_dim = y[0].shape[1]
    
    # 验证总锚框数
    total_positions = sum(num_positions)
    if detection_output.shape[2] != total_positions:
        raise ValueError(
            f"锚框数量不匹配: 特征图位置数={total_positions}, "
            f"检测输出位置数={detection_output.shape[ 2]}")
    
    # 拆分不同尺度
    boxes_sml = []
    start_idx = 0
    for num in num_positions:
        end_idx = start_idx + num
        scale_pred = detection_output[:, :, start_idx:end_idx].reshape(B, num, -1, out_dim)
        # view()函数要求张量在内存中必须是连续的（contiguous），而您的张量 detection_output的指定切片跨越了非连续的内存空间。
        #scale_pred = detection_output[:, :, start_idx:end_idx].contiguous().view(B, num, -1, out_dim)
        boxes_sml.append(scale_pred)
        start_idx = end_idx
    return boxes_sml


def freeze_model(module):
    """
    递归冻结模型及其所有子模块
    """
    # 设置模块为评估模式
    module.eval()
    
    # 递归冻结所有子模块
    for child in module.children():
        freeze_model(child)
    
    # 冻结所有参数
    for param in module.parameters():
        param.requires_grad = False


class Net(nn.Module):
    def __init__(self, __C, pretrained_emb, token_size):
        super(Net, self).__init__()

        self.convnext_model, preprocess_train, preprocess_val = open_clip.create_model_and_transforms(
            model_name="convnext_large_d_320",
            pretrained="/data2/lv/checkpoints/laionCLIP-convnext_large_d_320-laion2B-s29B-b131K-ft/open_clip_pytorch_model.bin")
        self.select_num = __C.SELECT_NUM
        device = "cuda" if torch.cuda.is_available() else "cpu"

        # self.visual_encoder = DetectMultiBackend("yolov5s-seg.pt", device=device, data="data/coco128.yaml", fp16=False)
        # self.visual_encoder = visual_encoder(__C).eval()
        
        # self.visual_encoder = CustomModel("/data2/lv/DViN/ckpt/yolov8n-seg.pt")
        self.visual_encoder = CustomModel("/data2/lv/checkpoints/yolov5x-seg.pt")
        self.lang_encoder = language_encoder(__C, pretrained_emb, token_size)

        self.linear_vs = nn.Linear(1024, __C.HIDDEN_SIZE)
        self.linear_ts = nn.Linear(__C.HIDDEN_SIZE, __C.HIDDEN_SIZE)      
        self.head = WeakREShead(__C)
        ### origin
        ### self.multi_scale_manner = MultiScaleFusion(v_planes=(256, 512, 1024), hiden_planes=1024, scaled=True)
        
        self.multi_scale_manner = MultiScaleFusion(v_planes=(320, 640, 1280), hiden_planes=1024, scaled=True)

        self.convnext_linear = nn.Linear(1536, 1024)
        self.linear = nn.Linear(768,1024)
        self.linear_sam= nn.Linear(256,1024)
        self.clip_model = CLIPVisionTower(vision_tower = "/data2/lv/checkpoints/openaiclip-vit-base-patch32",input_image_size=224, select_layer=12)
        self.clip_model.eval()
        self.dino_model = Dinov2Model.from_pretrained('/data2/lv/checkpoints/dinov2-base')
        self.dino_model.eval()
        self.efficientsam = build_efficient_sam_vitt()
        self.efficientsam.eval()
        self.convnext_model.eval()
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
            nn.Linear(1024, 128))
        self.class_num = __C.CLASS_NUM
        if __C.VIS_FREEZE:
            self.frozen(self.efficientsam)        
            self.frozen(self.convnext_model)
            self.frozen(self.clip_model)
            # self.frozen(self.visual_encoder)
            freeze_model(self.visual_encoder)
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
    

    def forward(self, x, y, info_iter=None):
        orig_shape = x.shape[-2:]
        with torch.no_grad():
            # 返回：特征，掩码，输出，box的输出
            yolo_results, yolo_preds, yolo_features = self.visual_encoder(x)
            x_ = yolo_features[:3][::-1]  ## 从小anchors范围到大anchors范围 # x_.shape=[([1, 1280, 13, 13]), ([1, 640, 26, 26]), ([1, 320, 52, 52])]
            boxes_sml = extract_boxes_sml(yolo_preds[0]) ## 从小anchors范围到大anchors范围 ## [torch.Size([1, 169, 3, 117]), torch.Size([1, 676, 3, 117]), torch.Size([1, 2704, 3, 117])]
            # feature_output, proto_mask, output, boxes_output = self.visual_encoder(x)
        y_ = self.lang_encoder(y)
        x_new_pro = self.re_normalize(x)

        # 2. 多专家特征
        resized_image_feature_dino = F.interpolate(x, size=(364, 364), mode='bilinear', align_corners=False)
        resized_image_feature_sam = F.interpolate(x, size=(416, 416), mode='bilinear', align_corners=False)
        with torch.no_grad():
            clip_feature = self.clip_model(x_new_pro).to(x.device)
        clip_feature = self.linear(clip_feature)
        clip_feature = clip_feature.permute(0, 2, 1).view(clip_feature.size(0), clip_feature.size(2), 13, 13)
        with torch.no_grad():
            dino_feature = self.dino_model(resized_image_feature_dino).last_hidden_state.to(x.device)
        dino_feature = dino_feature[:,1:,:]
        dino_feature = dino_feature.transpose(1, 2).contiguous().view(dino_feature.size(0),dino_feature.size(2),26,26)
        dino_feature = F.avg_pool2d(dino_feature, kernel_size=2, stride=2)
        dino_feature = self.linear(dino_feature.permute(0,2,3,1)).permute(0,3,1,2)
        with torch.no_grad():
            convnext_feature = self.convnext_model.custom_encode_image(x_new_pro).to(x.device)
        convnext_feature = self.convnext_linear(convnext_feature.permute(0,2,3,1)).permute(0,3,1,2)
        with torch.no_grad():
            sam_feature = self.efficientsam.image_encoder(resized_image_feature_sam).to(x.device)
        sam_feature = self.linear_sam(sam_feature.permute(0,2,3,1))
        sam_feature = sam_feature.permute(0,3,1,2)
        sam_feature = F.avg_pool2d(sam_feature, kernel_size=2, stride=2)

        # 3. 多尺度特征融合
        pdb.set_trace()
        s, m, l = x_
        ### s）：最深层，感受野最大，空间分辨率最小，通道数最大;
        # s:torch.Size([1, 1280, 13, 13])
        # m:torch.Size([1, 640, 26, 26])
        # l:torch.Size([1, 320, 52, 52])
        x_input = [l, m, s]
        l_new, m_new, s_new = self.multi_scale_manner(x_input)
        s_new_original = s_new.clone()

        # 4. 路由与专家融合
        dynamic_features = [clip_feature, dino_feature, sam_feature, convnext_feature]
        yolo_feature = F.adaptive_avg_pool2d(s_new, (1, 1)).permute(0,2,3,1).squeeze(1)
        router_logits = self.linear_router(yolo_feature.detach()).squeeze(1)
        router_logits = torch.softmax(router_logits, dim=-1)
        sparse_loss = torch.sum(router_logits * torch.log(router_logits + 1e-10), dim=-1).mean()
        top1_probs, top1_idx = torch.topk(router_logits, 2, dim=1)
        selected_features = torch.stack(dynamic_features, dim=1)
        selected_feature1 = selected_features[torch.arange(selected_features.size(0)), top1_idx[:, 0]]
        batch_size = router_logits.size(0)
        selected_logits0 = router_logits[torch.arange(batch_size), top1_idx[:, 0]]
        selected_logits1 = router_logits[torch.arange(batch_size), top1_idx[:, 1]]
        logits_sum = selected_logits0 + selected_logits1
        selected_logits0 = selected_logits0 / logits_sum
        selected_logits1 = selected_logits1 / logits_sum
        s_new = s_new * selected_logits0[:, None, None, None] + \
                selected_feature1 * selected_logits1[:, None, None, None]

        # 5. 视觉对齐损失
        z_expert = self.projector_expert(selected_feature1)
        z_yolo = self.projector_yolo(s_new_original)
        temperature = 0.5
        z_expert_norm = F.normalize(z_expert, dim=1)
        z_yolo_norm = F.normalize(z_yolo, dim=1)
        similarity_matrix = torch.matmul(z_expert_norm, z_yolo_norm.T)
        labels = torch.arange(batch_size).to(x.device)
        criterion = nn.CrossEntropyLoss()
        logits = similarity_matrix / temperature
        loss_contrastive = criterion(logits, labels)
        features = [s_new, m_new, l_new]

        boxes_sml_new = []
        mean_i = torch.mean(boxes_sml[0], dim=2, keepdim=True)
        mean_i = mean_i.squeeze(2)[:, :, 4]
        vals, indices = mean_i.topk(k=int(self.select_num), dim=1, largest=True, sorted=True)
        bs, gridnum, anncornum, ch = boxes_sml[0].shape
        bs_, selnum = indices.shape
        box_sml_new = boxes_sml[0].masked_select(
            torch.zeros(bs, gridnum).to(boxes_sml[0].device).scatter(1, indices, 1).bool().unsqueeze(2).unsqueeze(
                3).expand(bs, gridnum, anncornum, ch)).contiguous().view(bs, selnum, anncornum, ch)
        boxes_sml_new.append(box_sml_new)
        batchsize, dim, h, w = features[0].size()
        # features[0].shape=torch.Size([B, 1024, 13, 13])
        i_new = features[0].view(batchsize, dim, h * w).permute(0, 2, 1)
        bs, gridnum, ch = i_new.shape
        i_new = i_new.masked_select(
            torch.zeros(bs, gridnum).to(i_new.device).scatter(1, indices, 1).
                bool().unsqueeze(2).expand(bs, gridnum,ch)).contiguous().view(bs, selnum, ch)
        
        recon_text_feature = self.linear_decoder(i_new)
        #pooling
        recon_text_feature_pooled = recon_text_feature.mean(dim=1,keepdim=True)
        recon_loss = F.mse_loss(recon_text_feature_pooled, y_['flat_lang_feat'].unsqueeze(1))
        
        # Anchor-based Contrastive Learning
        x_new = self.linear_vs(i_new)
        y_new = self.linear_ts(y_['flat_lang_feat'].unsqueeze(1))

        if self.training:
            seg_loss = self.head(x_new, y_new)
            total_loss = seg_loss + recon_loss + self.lambda_sparse * sparse_loss + loss_contrastive
            return total_loss, seg_loss, recon_loss, self.lambda_sparse * sparse_loss, loss_contrastive
        else:
            predictions_s = self.head(x_new, y_new) ## 要选择的某个锚点
            # predictions_s=torch.Size([1,1,17])
            # proto_mask.shape=torch.Size([1, 32, 104, 104])
            # boxes_sml_new, len=1 !!!!, shape = torch.Size([B, 17, 3, 117])
            # boxes_sml.shape=[torch.Size([1, 169, 3, 117]), torch.Size([1, 676, 3, 117]), torch.Size([1, 2704, 3, 117])]
            # 正确处理索引
            batch_indices, dim1_indices, anchor_indices = predictions_s.nonzero(as_tuple=True)
            selected_masks = boxes_sml_new[0][batch_indices, anchor_indices]  # [B, 3, 117]
            mask_pred = get_mask(predictions_s, boxes_sml_new, proto_mask, orig_shape)
            # def get_mask(predictions_s, boxes_sml_new, proto_mask, orig_shape=None, upsample=True):
            return mask_pred
            


def crop_mask(masks, boxes):
    """
    "Crop" predicted masks by zeroing out everything not in the predicted bbox. Vectorized by Chong (thanks Chong).

    Args:
        - masks should be a size [n, h, w] tensor of masks
        - boxes should be a size [n, 4] tensor of bbox coords in relative point form
    """
    # 根据给定的边界框（bounding boxes）对预测的掩码（masks）进行裁剪
    n, h, w = masks.shape
    x1, y1, x2, y2 = torch.chunk(boxes[:, :, None], 4, 1)  # x1 shape(1,1,n)
    r = torch.arange(w, device=masks.device, dtype=x1.dtype)[None, None, :]  # rows shape(1,w,1)
    c = torch.arange(h, device=masks.device, dtype=x1.dtype)[None, :, None]  # cols shape(h,1,1)
    return masks * ((r >= x1) * (r < x2) * (c >= y1) * (c < y2))



def refine_boxes(boxes_sml):
    # boxes_sml = torch.Size([1,4])
    refined_pred = torch.zeros_like(boxes_sml)
    ### 或者 = torch.zeros(boxes_sml.shape, dtype=boxes_sml.dtype, device=boxes_sml.device)
    refined_pred[:, 0] = boxes_sml[:, 0] - boxes_sml[:, 2]/2
    refined_pred[:, 1] = boxes_sml[:, 1] - boxes_sml[:, 3]/2
    refined_pred[:, 2] = boxes_sml[:, 0] + boxes_sml[:, 2]/2
    refined_pred[:, 3] = boxes_sml[:, 1] + boxes_sml[:, 3]/2
    return refined_pred

    # # boxes_sml - list - len=1, boxes_sml[0].shape=torch.Size([1, 17, 4, 85])
    
    # for i in range(len(predictionslist)):
    #     mask = predictionslist[i].squeeze(1)    # 这是挑选得到的box
    #     masked_pred = boxes_sml[i][mask]
    #     refined_pred = masked_pred.view(batchsize, -1, class_num+5)
    #     refined_pred[:, :, 0] = refined_pred[:, :, 0] - refined_pred[:, :, 2] / 2
    #     refined_pred[:, :, 1] = refined_pred[:, :, 1] - refined_pred[:, :, 3] / 2
    #     refined_pred[:, :, 2] = refined_pred[:, :, 0] + refined_pred[:, :, 2]
    #     refined_pred[:, :, 3] = refined_pred[:, :, 1] + refined_pred[:, :, 3]
    #     pred.append(refined_pred.data)
    # boxes = torch.cat(pred, 1) # boxes.shape=torch.Size([1, 4, 85])
    # score = boxes[:, :, 4]
    # max_score, ind = torch.max(score, -1)
    # ind_new = ind.unsqueeze(1).unsqueeze(1).repeat(1, 1, 5) # tensor([[[3, 3, 3, 3, 3]]], device='cuda:0')
    # box_new = torch.gather(boxes, 1, ind_new) # 沿着dim=1去获取值，选取了前五个值
    # return box_new  # box_new.shape=torch.Size([1,1,5]), 
    # # box_new=tensor([[[1.9059e+02, 2.2368e+02, 3.0263e+02, 3.4765e+02, 3.0768e-01]]], device='cuda:0')



def get_mask(predictions_s, boxes_sml_new, proto_mask, orig_shape=None, upsample=True):
    """
    predictions_s: [B, 1, num_anchors]  # 布尔掩码，表示选中的anchor
    boxes_sml_new: [B, num_anchors, 3, 117]  # 检测框信息
    proto_mask: [B, 32, H, W]  # 原型mask
    orig_shape: (h, w) 原图尺寸
    upsample: 是否上采样到原图
    """
    B, _, num_anchors = predictions_s.shape
    batch_indices, dim1_indices, anchor_indices = predictions_s.nonzero(as_tuple=True)

    mask_coef = boxes_sml_new[0][batch_indices, anchor_indices, :, 85:117]  # [num_selected, 3, 32]
    boxes = boxes_sml_new[0][batch_indices, anchor_indices, :, :4]          # [num_selected, 3, 4]
    class_id = boxes_sml_new[0][batch_indices, anchor_indices, :, 5].long() # [num_selected, 3]

    masks_list = []
    for b in range(B):
        batch_mask = batch_indices == b
        if batch_mask.any(): # 判断是否全为false；如果有true，则返回true
            batch_mask_coef = mask_coef[batch_mask][:, 0, :]  # [num_selected_in_batch, 32]
            batch_boxes = boxes[batch_mask][:, 0, :]          # [num_selected_in_batch, 4]
            batch_proto = proto_mask[b]                       # [32, H, W]
            # 1. 生成mask
            masks = torch.einsum('nc,chw->nhw', batch_mask_coef, batch_proto)
            masks = masks.sigmoid()
            # 2. box裁剪+上采样
            batch_boxes_new = refine_boxes(batch_boxes)  ### 通过这个果然就优化了box，然后得到了更加合适的mask
            '''
            (Pdb) p batch_boxes
            tensor([[247.0797, 287.3880,  98.9165, 113.9984]], device='cuda:0')
            (Pdb) n
            > /data2/lv/DViN/models/DViN/seg_net.py(384)get_mask()
            -> if orig_shape is not None:
            (Pdb) p batch_boxes_new
            tensor([[197.6214, 230.3888, 296.5380, 344.3872]], device='cuda:0')
            '''
            if orig_shape is not None:
                masks = process_mask(batch_proto, batch_mask_coef, batch_boxes_new, orig_shape, upsample=upsample)
            masks_list.append(masks)
        else:
            masks_list.append(torch.empty(0, *proto_mask.shape[2:], device=proto_mask.device))
    return {
        "masks": masks_list,         # list of [n, H, W]，已裁剪、上采样
        "boxes": boxes,
        "class_id": class_id}


def get_mask_v1(predictions_s, boxes_sml_new, proto_mask):
    """
    通过 predictions_s 找到被选中的 anchor。
    从 boxes_sml_new 里提取 mask 系数、boxes、class_id。
    用 mask 系数和 proto mask 通过 einsum 得到 mask。
    返回 mask 及相关信息。

    predictions_s: [B, 1, num_anchors]  # 布尔掩码，表示选中的anchor
    boxes_sml_new: [B, num_anchors, 3, 117]  # 检测框信息
    proto_mask: [B, 32, H, W]  # 原型mask
    """
    B, _, num_anchors = predictions_s.shape
    # 获取选中的anchor索引
    batch_indices, dim1_indices, anchor_indices = predictions_s.nonzero(as_tuple=True)

    '''
    [0:4]     - 边界框坐标 (x, y, w, h) - 4维
    [4]       - 目标置信度 (objectness confidence) - 1维  
    [5:85]    - 类别预测 (80个COCO类别) - 80维
    [85:117]  - mask系数 (32维) - 用于与proto_mask生成最终mask
    '''
    # 从boxes_sml_new中提取mask系数 (第85列开始是mask系数)
    mask_coef = boxes_sml_new[0][batch_indices, anchor_indices, :, 85:117]  # [B, 3, 32]
    
    # 从boxes_sml_new中提取边界框坐标 (前4列是坐标)
    boxes = boxes_sml_new[0][batch_indices, anchor_indices, :, :4]  # [B, 3, 4]
    
    # 从boxes_sml_new中提取类别ID (第5列是类别)
    class_id = boxes_sml_new[0][batch_indices, anchor_indices, :, 5].long()  # [B, 3]
    
    # 生成mask
    if proto_mask is not None:
        _, mask_dim, H, W = proto_mask.shape # torch.Size([2, 32, 104, 104])
        proto_flat = proto_mask.view(B, mask_dim, -1)  # [B, 32, H*W]
        
        # 为每个batch生成mask
        masks_list = []
        for b in range(B):
            # 找到当前batch的选中anchor
            batch_mask = batch_indices == b
            if batch_mask.any():
                batch_mask_coef = mask_coef[batch_mask]  # [num_selected_in_batch, 3, 32]
                batch_proto = proto_flat[b]  # [32, H*W]
                
                # 选择最佳anchor box (这里简单选择第一个，也可以基于置信度选择)
                best_mask_coef = batch_mask_coef[:, 0, :]  # [num_selected_in_batch, 32]
                
                # 生成mask: [num_selected_in_batch, H*W]
                batch_masks = torch.einsum('nc, ch -> nh', best_mask_coef, batch_proto)
                batch_masks = batch_masks.view(-1, H, W)
                batch_masks = batch_masks.sigmoid() # (1,104,104)
                masks_list.append(batch_masks)
            else:
                # 如果没有选中的anchor，创建空的mask
                masks_list.append(torch.empty(0, H, W, device=proto_mask.device))
        
        masks = masks_list
    else:
        masks = None
    
    return {
        "masks": masks,         # list of [1, H, W], len(list)=B
        "boxes": boxes,         # [num_selected, 3, 4]
        "class_id": class_id    # [num_selected, 3]
    }


def clip_boxes(boxes, shape):
    """Clips bounding box coordinates (xyxy) to fit within the specified image shape (height, width)."""
    if isinstance(boxes, torch.Tensor):  # faster individually
        boxes[..., 0].clamp_(0, shape[1])  # x1
        boxes[..., 1].clamp_(0, shape[0])  # y1
        boxes[..., 2].clamp_(0, shape[1])  # x2
        boxes[..., 3].clamp_(0, shape[0])  # y2
    else:  # np.array (faster grouped)
        boxes[..., [0, 2]] = boxes[..., [0, 2]].clip(0, shape[1])  # x1, x2
        boxes[..., [1, 3]] = boxes[..., [1, 3]].clip(0, shape[0])  # y1, y2


def scale_boxes(img1_shape, boxes, img0_shape, ratio_pad=None):
    """Rescales (xyxy) bounding boxes from img1_shape to img0_shape, optionally using provided `ratio_pad`."""
    if ratio_pad is None:  # calculate from img0_shape
        gain = min(img1_shape[0] / img0_shape[0], img1_shape[1] / img0_shape[1])  # gain  = old / new
        pad = (img1_shape[1] - img0_shape[1] * gain) / 2, (img1_shape[0] - img0_shape[0] * gain) / 2  # wh padding
    else:
        gain = ratio_pad[0][0]
        pad = ratio_pad[1]

    boxes[..., [0, 2]] -= pad[0]  # x padding
    boxes[..., [1, 3]] -= pad[1]  # y padding
    boxes[..., :4] /= gain
    clip_boxes(boxes, img0_shape)
    return boxes



def get_boxes(boxes_sml, predictionslist,class_num):
    batchsize = predictionslist[0].size()[0] # [1,1,1,17]
    pred = []
    for i in range(len(predictionslist)):
        mask = predictionslist[i].squeeze(1)
        masked_pred = boxes_sml[i][mask]
        # 将选择的边界框重塑为形状[batchsize, num_boxes, class_num+5]。其中，每个边界框有class_num+5个值（4个坐标，1个置信度，class_num个类别分数）。
        # masked_pred.shape=torch.Size([1, 3, 117])
        masked_pred = masked_pred[:,:,:class_num+5]
        refined_pred = masked_pred.view(batchsize, -1, class_num+5)
        # 将边界框的表示从(center_x, center_y, width, height)转换为(x_min, y_min, x_max, y_max)。
        refined_pred[:, :, 0] = refined_pred[:, :, 0] - refined_pred[:, :, 2] / 2
        refined_pred[:, :, 1] = refined_pred[:, :, 1] - refined_pred[:, :, 3] / 2
        refined_pred[:, :, 2] = refined_pred[:, :, 0] + refined_pred[:, :, 2]
        refined_pred[:, :, 3] = refined_pred[:, :, 1] + refined_pred[:, :, 3]
        pred.append(refined_pred.data)
    boxes = torch.cat(pred, 1) # （bs,nn,class_num+5)
    score = boxes[:, :, 4]
    max_score, ind = torch.max(score, -1)
    # 调整索引形状以便选择整个预测框
    ind_new = ind.unsqueeze(1).unsqueeze(1).repeat(1, 1, 5)
    # 使用索引选择每个图像中置信度最高的预测框
    box_new = torch.gather(boxes, 1, ind_new)
    return box_new



def non_max_suppression(
    prediction,
    conf_thres=0.25,
    iou_thres=0.45,
    classes=None,
    agnostic=False,
    multi_label=False,
    labels=(),
    max_det=300,
    nm=0,  # number of masks
):
    """
    Non-Maximum Suppression (NMS) on inference results to reject overlapping detections.

    Returns:
         list of detections, on (n,6) tensor per image [xyxy, conf, cls]
    """
    # Checks
    assert 0 <= conf_thres <= 1, f"Invalid Confidence threshold {conf_thres}, valid values are between 0.0 and 1.0"
    assert 0 <= iou_thres <= 1, f"Invalid IoU {iou_thres}, valid values are between 0.0 and 1.0"
    if isinstance(prediction, (list, tuple)):  # YOLOv5 model in validation model, output = (inference_out, loss_out)
        prediction = prediction[0]  # select only inference output

    device = prediction.device
    mps = "mps" in device.type  # Apple MPS
    if mps:  # MPS not fully supported yet, convert tensors to CPU before NMS
        prediction = prediction.cpu()
    bs = prediction.shape[0]  # batch size
    nc = prediction.shape[2] - nm - 5  # number of classes
    xc = prediction[..., 4] > conf_thres  # candidates

    # Settings
    # min_wh = 2  # (pixels) minimum box width and height
    max_wh = 7680  # (pixels) maximum box width and height
    max_nms = 30000  # maximum number of boxes into torchvision.ops.nms()
    time_limit = 0.5 + 0.05 * bs  # seconds to quit after
    redundant = True  # require redundant detections
    multi_label &= nc > 1  # multiple labels per box (adds 0.5ms/img)
    merge = False  # use merge-NMS

    t = time.time()
    mi = 5 + nc  # mask start index
    output = [torch.zeros((0, 6 + nm), device=prediction.device)] * bs
    for xi, x in enumerate(prediction):  # image index, image inference
        # Apply constraints
        # x[((x[..., 2:4] < min_wh) | (x[..., 2:4] > max_wh)).any(1), 4] = 0  # width-height
        x = x[xc[xi]]  # confidence

        # Cat apriori labels if autolabelling
        if labels and len(labels[xi]):
            lb = labels[xi]
            v = torch.zeros((len(lb), nc + nm + 5), device=x.device)
            v[:, :4] = lb[:, 1:5]  # box
            v[:, 4] = 1.0  # conf
            v[range(len(lb)), lb[:, 0].long() + 5] = 1.0  # cls
            x = torch.cat((x, v), 0)

        # If none remain process next image
        if not x.shape[0]:
            continue

        # Compute conf
        x[:, 5:] *= x[:, 4:5]  # conf = obj_conf * cls_conf

        # Box/Mask
        box = xywh2xyxy(x[:, :4])  # center_x, center_y, width, height) to (x1, y1, x2, y2)
        mask = x[:, mi:]  # zero columns if no masks

        # Detections matrix nx6 (xyxy, conf, cls)
        if multi_label:
            i, j = (x[:, 5:mi] > conf_thres).nonzero(as_tuple=False).T
            x = torch.cat((box[i], x[i, 5 + j, None], j[:, None].float(), mask[i]), 1)
        else:  # best class only
            conf, j = x[:, 5:mi].max(1, keepdim=True)
            x = torch.cat((box, conf, j.float(), mask), 1)[conf.view(-1) > conf_thres]

        # Filter by class
        if classes is not None:
            x = x[(x[:, 5:6] == torch.tensor(classes, device=x.device)).any(1)]

        # Apply finite constraint
        # if not torch.isfinite(x).all():
        #     x = x[torch.isfinite(x).all(1)]

        # Check shape
        n = x.shape[0]  # number of boxes
        if not n:  # no boxes
            continue
        x = x[x[:, 4].argsort(descending=True)[:max_nms]]  # sort by confidence and remove excess boxes

        # Batched NMS
        c = x[:, 5:6] * (0 if agnostic else max_wh)  # classes
        boxes, scores = x[:, :4] + c, x[:, 4]  # boxes (offset by class), scores
        i = torchvision.ops.nms(boxes, scores, iou_thres)  # NMS
        i = i[:max_det]  # limit detections
        if merge and (1 < n < 3e3):  # Merge NMS (boxes merged using weighted mean)
            # update boxes as boxes(i,4) = weights(i,n) * boxes(n,4)
            iou = box_iou(boxes[i], boxes) > iou_thres  # iou matrix
            weights = iou * scores[None]  # box weights
            x[i, :4] = torch.mm(weights, x[:, :4]).float() / weights.sum(1, keepdim=True)  # merged boxes
            if redundant:
                i = i[iou.sum(1) > 1]  # require redundancy

        output[xi] = x[i]
        if mps:
            output[xi] = output[xi].to(device)
        if (time.time() - t) > time_limit:
            LOGGER.warning(f"WARNING ⚠️ NMS time limit {time_limit:.3f}s exceeded")
            break  # time limit exceeded

    return output


def crop_mask(masks, boxes):
    """
    "Crop" predicted masks by zeroing out everything not in the predicted bbox. Vectorized by Chong (thanks Chong).

    Args:
        - masks should be a size [n, h, w] tensor of masks
        - boxes should be a size [n, 4] tensor of bbox coords in relative point form
    """
    n, h, w = masks.shape
    x1, y1, x2, y2 = torch.chunk(boxes[:, :, None], 4, 1)  # x1 shape(1,1,n)
    r = torch.arange(w, device=masks.device, dtype=x1.dtype)[None, None, :]  # rows shape(1,w,1)
    c = torch.arange(h, device=masks.device, dtype=x1.dtype)[None, :, None]  # cols shape(h,1,1)
    return masks * ((r >= x1) * (r < x2) * (c >= y1) * (c < y2))


def process_mask(protos, masks_in, bboxes, shape, upsample=False):
    """
    先根据box裁剪 后上采样
    Crop before upsample.
    proto_out: [mask_dim, mask_h, mask_w]
    out_masks: [n, mask_dim], n is number of masks after nms
    bboxes: [n, 4], n is number of masks after nms
    shape:input_image_size, (h, w).

    return: h, w, n

    (Pdb) p protos.shape
    torch.Size([32, 120, 160])
    # t 代表检测到的物体的总数
    (Pdb) p masks_in.shape
    torch.Size([t, 32])
    (Pdb) p bboxes.shape
    torch.Size([t, 4])
    (Pdb) p shape
    torch.Size([480, 640])
    """
    c, mh, mw = protos.shape  # CHW   #(32, 120, 160)
    ih, iw = shape # (480, 640)
    masks = (masks_in @ protos.float().view(c, -1)).sigmoid().view(-1, mh, mw)  # CHW
    ### torch.Size([2, 120, 160])

    downsampled_bboxes = bboxes.clone()
    downsampled_bboxes[:, 0] *= mw / iw
    downsampled_bboxes[:, 2] *= mw / iw
    downsampled_bboxes[:, 3] *= mh / ih
    downsampled_bboxes[:, 1] *= mh / ih

    masks = crop_mask(masks, downsampled_bboxes)  # CHW
    if upsample:
        masks = F.interpolate(masks[None], shape, mode="bilinear", align_corners=False)[0]  # CHW
    
    ## todo：
    
    return masks.gt_(0.5)


def xywh2xyxy(x):
    """Convert nx4 boxes from [x, y, w, h] to [x1, y1, x2, y2] where xy1=top-left, xy2=bottom-right."""
    y = x.clone() if isinstance(x, torch.Tensor) else np.copy(x)
    y[..., 0] = x[..., 0] - x[..., 2] / 2  # top left x
    y[..., 1] = x[..., 1] - x[..., 3] / 2  # top left y
    y[..., 2] = x[..., 0] + x[..., 2] / 2  # bottom right x
    y[..., 3] = x[..., 1] + x[..., 3] / 2  # bottom right y
    return y

