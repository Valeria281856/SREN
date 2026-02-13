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
        self.person_class_idx = getattr(__C, 'PERSON_CLASS_INDEX', 0)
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
    

    def forward(self, x, y, cat=None):
        # Vision and Language Encoding
        # x.shape=torch.Size([1, 3, 416, 416])
        B = x.size(0)  # 添加batch size变量
        device = x.device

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
            # convnext_feature = self.convnext_model.encode_image(x_new_pro).to(x.device)
            convnext_feature = self.convnext_model.custom_encode_image(x_new_pro).to(x.device) ## new add

        # convnext_feature = self.linear(convnext_feature.permute(0,2,3,1)).permute(0,3,1,2)
        convnext_feature = self.convnext_linear(convnext_feature.permute(0,2,3,1)).permute(0,3,1,2) # new add
        
        #load sam model
        with torch.no_grad():  # 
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

        # Anchor Selection (by target class)
        boxes_sml_new = []
        mean_i = torch.mean(boxes_sml[0], dim=2, keepdim=True)
        mean_i = mean_i.squeeze(2)[:, :, 4]
        vals, orig_indices = mean_i.topk(k=int(self.select_num), dim=1, largest=True, sorted=True)
        bs, gridnum, anncornum, ch = boxes_sml[0].shape
        bs_, selnum = orig_indices.shape
        box_sml_new = boxes_sml[0].masked_select(
            torch.zeros(bs, gridnum).to(boxes_sml[0].device).scatter(1, orig_indices, 1).bool().unsqueeze(2).unsqueeze(
                3).expand(bs, gridnum, anncornum, ch)).contiguous().view(bs, selnum, anncornum, ch)
        
        # Per-grid, per-anchor tensors（使用第一阶段初选后的局部张量）
        obj_scores_local = box_sml_new[:, :, :, 4]  # [B, selnum, A]
        cls_probs_local = box_sml_new[:, :, :, 5:5 + self.class_num]  # [B, selnum, A, C]
        pred_cls_local = torch.argmax(cls_probs_local, dim=-1)  # [B, selnum, A]
 
        # newk = min(12, selnum)
        # print(f"newk: {newk}")
        newk = 17
        B = bs
        device = boxes_sml[0].device
        if cat is not None:
            cat_exp = cat.view(B, 1, 1, 1).expand(-1, selnum, obj_scores_local.size(2), 1)
            class_prob_local = torch.gather(cls_probs_local, dim=3, index=cat_exp).squeeze(3)  # [B, selnum, A]
            has_target = (pred_cls_local == cat.view(B, 1, 1)).any(dim=2)  # [B, selnum]
            score_target = (obj_scores_local * class_prob_local).max(dim=2).values  # [B, selnum]
        else:
            has_target = torch.zeros(B, selnum, dtype=torch.bool, device=device)
            score_target = torch.zeros(B, selnum, device=device)

        # 置信度回退分数：max_anchor(obj)
        score_conf = obj_scores_local.max(dim=2).values  # [B, selnum]

        # 目标优先 top-k（对非目标格点置为极小值）
        neg_inf = score_target.new_tensor(torch.finfo(score_target.dtype).min)
        score_target_masked = torch.where(has_target, score_target, neg_inf)
        t_vals, t_idx = torch.topk(score_target_masked, k=newk, dim=1, largest=True, sorted=True)  # [B,k]
        # 置信度 top-k 备用
        c_vals, c_idx = torch.topk(score_conf, k=newk, dim=1, largest=True, sorted=True)  # [B,k]

        # 合并去重，逐位置（最多2k步，无batch循环）
        candidates = torch.cat([t_idx, c_idx], dim=1)  # [B, 2k]
        selected_mask = torch.zeros(B, selnum, dtype=torch.bool, device=device)
        indices_local = torch.empty(B, newk, dtype=torch.long, device=device)
        counts = torch.zeros(B, dtype=torch.long, device=device)

        for p in range(candidates.size(1)):
            prop = candidates[:, p]  # [B]
            not_sel = ~selected_mask[torch.arange(B, device=device), prop]
            need = counts < newk
            take = not_sel & need
            if not take.any():
                continue
            rows = torch.nonzero(take).squeeze(1)
            cols = counts[rows]
            indices_local[rows, cols] = prop[rows]
            selected_mask[rows, prop[rows]] = True
            counts[rows] = counts[rows] + 1
            if (counts == newk).all():
                break

        # 极端情况下，如仍未填满，用置信度顺序继续补齐
        if (counts < newk).any():
            arangeB = torch.arange(B, device=device)
            for j in range(newk):
                prop = c_idx[:, j]
                not_sel = ~selected_mask[arangeB, prop]
                need = counts < newk
                take = not_sel & need
                if not take.any():
                    continue
                rows = torch.nonzero(take).squeeze(1)
                cols = counts[rows]
                indices_local[rows, cols] = prop[rows]
                selected_mask[rows, prop[rows]] = True
                counts[rows] = counts[rows] + 1
                if (counts == newk).all():
                    break

        # 映射到全局格点索引
        indices = torch.gather(orig_indices, 1, indices_local)

        # 创建选择掩码并筛选锚框
        mask = torch.zeros(bs, gridnum, device=boxes_sml[0].device)
        mask.scatter_(1, indices, 1)
        box_sml_new = boxes_sml[0].masked_select(
            mask.bool().unsqueeze(2).unsqueeze(3).expand(bs, gridnum, anncornum, ch)
        ).contiguous().view(bs, newk, anncornum, ch)
        boxes_sml_new.append(box_sml_new)

        batchsize, dim, h, w = x_[0].size()
        i_new = x_[0].view(batchsize, dim, h * w).permute(0, 2, 1)
        bs, gridnum, ch = i_new.shape
        i_new = i_new.masked_select(
            torch.zeros(bs, gridnum).to(i_new.device).scatter(1, indices, 1).
                bool().unsqueeze(2).expand(bs, gridnum,ch)).contiguous().view(bs, newk, ch)
        
        recon_text_feature = self.linear_decoder(i_new)
        #pooling
        recon_text_feature_pooled = recon_text_feature.mean(dim=1,keepdim=True)
        recon_loss = F.mse_loss(recon_text_feature_pooled, y_['flat_lang_feat'].unsqueeze(1))
        
        # Anchor-based Contrastive Learning
        x_new = self.linear_vs(i_new)
        y_new = self.linear_ts(y_['flat_lang_feat'].unsqueeze(1))
        if self.training:
            loss = self.head(x_new, y_new)
            total_loss = loss + recon_loss + self.lambda_sparse * sparse_loss + loss_contrastive
            return total_loss, loss, recon_loss, self.lambda_sparse * sparse_loss, loss_contrastive
        else:
            predictions_s = self.head(x_new, y_new)
            predictions_list = [predictions_s]
            box_pred = get_boxes(boxes_sml_new, predictions_list,self.class_num,cat)
            return box_pred


# def get_boxes(boxes_sml, predictionslist,class_num):
#     # boxes_sml - list - len=1, boxes_sml[0].shape=torch.Size([1, 17, 4, 85])
#     # predictionslist[0].shape = torch.Size([1, 1, 17])
#     # predictionslist[0] = tensor([[[False, False, False, False, False, False, False, False, False, False, False, False, False,  True, False, False, False]]], device='cuda:0')
#     batchsize = predictionslist[0].size()[0]
#     pred = []
#     for i in range(len(predictionslist)):
#         mask = predictionslist[i].squeeze(1)    # 这是挑选得到的box
#         masked_pred = boxes_sml[i][mask]
#         refined_pred = masked_pred.view(batchsize, -1, class_num+5)
#         refined_pred[:, :, 0] = refined_pred[:, :, 0] - refined_pred[:, :, 2] / 2
#         refined_pred[:, :, 1] = refined_pred[:, :, 1] - refined_pred[:, :, 3] / 2
#         refined_pred[:, :, 2] = refined_pred[:, :, 0] + refined_pred[:, :, 2]
#         refined_pred[:, :, 3] = refined_pred[:, :, 1] + refined_pred[:, :, 3]
#         pred.append(refined_pred.data)
#     boxes = torch.cat(pred, 1) # boxes.shape=torch.Size([1, 4, 85])
#     score = boxes[:, :, 4]
#     max_score, ind = torch.max(score, -1)
#     ind_new = ind.unsqueeze(1).unsqueeze(1).repeat(1, 1, 5) # tensor([[[3, 3, 3, 3, 3]]], device='cuda:0')
#     box_new = torch.gather(boxes, 1, ind_new) # 沿着dim=1去获取值，选取了前五个值
#     return box_new  # box_new.shape=torch.Size([1,1,5]), 




def get_boxes(boxes_sml, predictionslist, class_num, conf_thresh=0.5, cat=None):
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
        cls_idx = torch.argmax(cls_probs, dim=-1) # [batch,total_boxes,1]
        cat_exp = cat.view(batch_size,1,1).expand(-1, total_boxes, 1)
        has_target = (cls_idx.unsqueeze(-1) == cat_exp).squeeze(-1)
        confidences = boxes[:, :, 4]
        
        ### 需求
        ### 只保留那些有目标的框，然后选取置信度最高的
        ### 如果不包括有目标的框，直接选取置信度最高的
        valid_detections = has_target & (confidences > conf_thresh)  # [batch, total_boxes]
        masked_confidences = torch.where(valid_detections, confidences,
                                    torch.tensor(-1.0, device=confidences.device))
        has_valid_targets = torch.any(valid_detections, dim=1)  # [batch]
        final_confidences = torch.where(has_valid_targets.unsqueeze(1),
                                    masked_confidences,
                                    confidences)
        _, max_indices = torch.max(final_confidences, dim=1)  # [batch]
        batch_indices = torch.arange(batch_size, device=boxes.device)
        selected_boxes = boxes[batch_indices, max_indices, :5].unsqueeze(1)  # [batch, 1, 5]
        return selected_boxes
    