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


class Net(nn.Module):
    def __init__(self, __C, pretrained_emb, token_size):
        super(Net, self).__init__()

        self.convnext_model, preprocess_train, preprocess_val = open_clip.create_model_and_transforms(
            model_name="convnext_large_d_320",
            pretrained="/data2/lv/checkpoints/laionCLIP-convnext_large_d_320-laion2B-s29B-b131K-ft/open_clip_pytorch_model.bin"
        )
        self.select_num = __C.SELECT_NUM
        device = "cuda" if torch.cuda.is_available() else "cpu"

        # self.visual_encoder = DetectMultiBackend("yolov5s-seg.pt", device=device, data="data/coco128.yaml", fp16=False)
        self.visual_encoder = visual_encoder(__C).eval()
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
    

    def forward(self, x, y, info_iter=None):
        # 1. 视觉特征提取
        # with torch.no_grad():
        #     '''
        #     origin_predictions:[torch.Size([1, 3, 52, 52, 117]), torch.Size([1, 3, 26, 26, 117]), torch.Size([1, 3, 13, 13, 117])]
        #     (Pdb) features[0].shape
        #     torch.Size([1, 1024, 13, 13])
        #     (Pdb) features[1].shape
        #     torch.Size([1, 1024, 26, 26])
        #     (Pdb) features[2].shape
        #     torch.Size([1, 1024, 52, 52])
        #     '''
        #     origin_predictions, features, proto_mask = self.visual_encoder(x)
        #     if isinstance(origin_predictions, list):
        #         predictions = [p.view(p.shape[0], -1, p.shape[-1]) for p in origin_predictions]
        #         predictions = torch.cat(predictions, dim=1)

        '''
        feature_output[0].shape:torch.Size([1, 320, 52, 52])
        feature_output[1].shape:torch.Size([1, 640, 26, 26])
        feature_output[2].shape:torch.Size([1, 1280, 13, 13])

        (Pdb) p proto_mask.shape
        torch.Size([1, 32, 104, 104])

        (Pdb) p output[0].shape
        torch.Size([1, 8112, 117])
        (Pdb) p output[1].shape
        torch.Size([1, 2028, 117])
        (Pdb) p output[2].shape
        torch.Size([1, 507, 117])

        (Pdb) p boxes_output[0].shape
        torch.Size([1, 2704, 3, 117])
        (Pdb) p boxes_output[1].shape
        torch.Size([1, 676, 3, 117])
        (Pdb) p boxes_output[2].shape
        torch.Size([1, 169, 3, 117])
        '''
        with torch.no_grad():
            feature_output, proto_mask, output, boxes_output = self.visual_encoder(x)
            boxes_sml = boxes_output[::-1]
            if isinstance(output, list):
                boxes_all = torch.cat(output, dim=1)
            x_ = feature_output[::-1]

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

        # 6. anchor选择（只用最深层特征和预测，严格对齐net.py）
        # origin_predictions[2]: [B, 3, 13, 13, 117]，features[0]: [B, 1024, 13, 13]

        if self.training:
            # 训练时origin_predictions为list
            pred = boxes_sml[0]
            B, A, H, W, D = pred.shape
            # 对anchor维做平均，取objectness分数
            mean_pred = pred.mean(dim=1)  # [B, 13, 13, 117]
            mean_pred_flat = mean_pred.view(B, -1, D)  # [B, 169, 117]
            objectness = mean_pred_flat[..., 4]  # [B, 169]
            vals, indices = objectness.topk(k=int(self.select_num), dim=1, largest=True, sorted=True)  # [B, select_num]
            # gather最深层特征
            deep_feat = features[0]  # [B, 1024, 13, 13]
            deep_feat_flat = deep_feat.permute(0, 2, 3, 1).reshape(B, -1, deep_feat.shape[1])  # [B, 169, 1024]
            indices_expanded = indices.unsqueeze(-1).expand(-1, -1, deep_feat_flat.shape[-1])
            feat_selected = deep_feat_flat.gather(1, indices_expanded)  # [B, select_num, 1024]
            # 7. 对齐损失/重构
            recon_text_feature = self.linear_decoder(feat_selected)
            recon_text_feature_pooled = recon_text_feature.mean(dim=1, keepdim=True)
            recon_loss = F.mse_loss(recon_text_feature_pooled, y_['flat_lang_feat'].unsqueeze(1))
            x_new = self.linear_vs(feat_selected)
            y_new = self.linear_ts(y_['flat_lang_feat'].unsqueeze(1))
            seg_loss = self.head(x_new, y_new)
            total_loss = seg_loss + recon_loss + self.lambda_sparse * sparse_loss + loss_contrastive
            return total_loss, seg_loss, recon_loss, self.lambda_sparse * sparse_loss, loss_contrastive
        else:
            # 推理时origin_predictions为tensor，需切分最深层
            # predictions: [B, 10647, 117] or [10647, 117]
            pdb.set_trace()
            if predictions.ndim == 2:
                predictions = predictions.unsqueeze(0)
            B = predictions.size(0)
            num_p5 = 13 * 13 * 3  # 507
            num_p4 = 26 * 26 * 3  # 2028
            num_p3 = 52 * 52 * 3  # 8112
            pred_p5 = predictions[:, :num_p5, :]  # [B, 507, 117]
            A, H, W, D = 3, 13, 13, pred_p5.shape[-1]
            pred_p5 = pred_p5.view(B, A, H, W, D)
            mean_pred = pred_p5.mean(dim=1)  # [B, 13, 13, 117]
            mean_pred_flat = mean_pred.view(B, -1, D)  # [B, 169, 117]
            objectness = mean_pred_flat[..., 4]  # [B, 169]
            vals, indices = objectness.topk(k=int(self.select_num), dim=1, largest=True, sorted=True)  # [B, select_num]
            deep_feat = features[0]  # [B, 1024, 13, 13]
            deep_feat_flat = deep_feat.permute(0, 2, 3, 1).reshape(B, -1, deep_feat.shape[1])  # [B, 169, 1024]
            indices_expanded = indices.unsqueeze(-1).expand(-1, -1, deep_feat_flat.shape[-1])
            feat_selected = deep_feat_flat.gather(1, indices_expanded)  # [B, select_num, 1024]
            x_new = self.linear_vs(feat_selected)
            y_new = self.linear_ts(y_['flat_lang_feat'].unsqueeze(1))

            # 推理时：用head输出one-hot预
            pred_mask = self.head(x_new, y_new)  # [B, 1, select_num] 或 [B, select_num, 1]
            pdb.set_trace()
            # 1. 获取mask系数
            mask_dim = proto_mask.shape[1]  # proto_mask: [B, mask_dim, H, W]
            mask_coef = topk_pred[..., -mask_dim:]  # [B, select_num, mask_dim]
            # 2. 生成分割掩码
            proto_flat = proto_mask.view(B, mask_dim, -1)  # [B, mask_dim, H*W]
            masks = torch.einsum('bqc, bch -> bqh', mask_coef, proto_flat)  # [B, select_num, H*W]
            masks = masks.view(B, -1, H, W)  # [B, select_num, H, W]
            masks_prob = masks.sigmoid()  # [0,1]

            # 3. NMS后处理（对topk_pred做NMS，筛选最终mask）
            # topk_pred: [B, select_num, D]，masks_prob: [B, select_num, H, W]
            # 只对每个batch做NMS
            final_masks = []
            final_preds = []
            for i in range(B):
                # 取topk_pred中前5+nc维（xywh+conf+cls）
                pred_for_nms = topk_pred[i, :, :5+1+1]  # [select_num, 7]，假设1类
                # 这里假设类别数为1，若多类请调整
                nms_out = non_max_suppression(pred_for_nms.unsqueeze(0), conf_thres=0.25, iou_thres=0.45, max_det=10)
                keep = nms_out[0][:, -1].long() if nms_out[0].shape[0] > 0 else []
                if len(keep) > 0:
                    final_masks.append(masks_prob[i, keep])
                    final_preds.append(topk_pred[i, keep])
                else:
                    final_masks.append(masks_prob[i, :1])  # 至少保留一个
                    final_preds.append(topk_pred[i, :1])
            # 拼回batch
            final_masks = torch.cat(final_masks, dim=0) if len(final_masks) > 0 else masks_prob[:, :1]
            final_preds = torch.cat(final_preds, dim=0) if len(final_preds) > 0 else topk_pred[:, :1]
            return final_masks, final_preds, proto_mask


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
    batchsize = predictionslist[0].size()[0]
    pred = []
    for i in range(len(predictionslist)):
        mask = predictionslist[i].squeeze(1)
        masked_pred = boxes_sml[i][mask]
        # 将选择的边界框重塑为形状[batchsize, num_boxes, class_num+5]。其中，每个边界框有class_num+5个值（4个坐标，1个置信度，class_num个类别分数）。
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


def xywh2xyxy(x):
    """Convert nx4 boxes from [x, y, w, h] to [x1, y1, x2, y2] where xy1=top-left, xy2=bottom-right."""
    y = x.clone() if isinstance(x, torch.Tensor) else np.copy(x)
    y[..., 0] = x[..., 0] - x[..., 2] / 2  # top left x
    y[..., 1] = x[..., 1] - x[..., 3] / 2  # top left y
    y[..., 2] = x[..., 0] + x[..., 2] / 2  # bottom right x
    y[..., 3] = x[..., 1] + x[..., 3] / 2  # bottom right y
    return y


def process_mask(protos, masks_in, bboxes, shape, upsample=False):
    """
    Crop before upsample.
    proto_out: [mask_dim, mask_h, mask_w]
    out_masks: [n, mask_dim], n is number of masks after nms
    bboxes: [n, 4], n is number of masks after nms
    shape:input_image_size, (h, w).

    return: h, w, n
    """
    c, mh, mw = protos.shape  # CHW
    ih, iw = shape
    masks = (masks_in @ protos.float().view(c, -1)).sigmoid().view(-1, mh, mw)  # CHW

    downsampled_bboxes = bboxes.clone()
    downsampled_bboxes[:, 0] *= mw / iw
    downsampled_bboxes[:, 2] *= mw / iw
    downsampled_bboxes[:, 3] *= mh / ih
    downsampled_bboxes[:, 1] *= mh / ih

    masks = crop_mask(masks, downsampled_bboxes)  # CHW
    if upsample:
        masks = F.interpolate(masks[None], shape, mode="bilinear", align_corners=False)[0]  # CHW
    return masks.gt_(0.5)