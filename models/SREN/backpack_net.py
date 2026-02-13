import sys
sys.path.append("/data2/lv/DViN")
import torch
import torch.nn as nn
from PIL import Image
from models.language_encoder import language_encoder
from models.visual_encoder import visual_encoder
from models.RefCLIP.head import WeakREChead
from models.DViN.seg_head import WeakREShead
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
from transformers import ConvNextModel, ConvNextConfig
from transformers import ConvNextImageProcessor, ConvNextForImageClassification
from transformers import CLIPVisionModel
from utils.segment.general import process_mask


class Net(nn.Module):
    def __init__(self, __C, pretrained_emb, token_size):
        super(Net, self).__init__()

        # self.convnext_model, preprocess_train, preprocess_val = open_clip.create_model_and_transforms(
        #     model_name="convnext_tiny",  # 👈 使用官方支持的模型名称
        #     pretrained="/data2/lv/checkpoints/convnext_tiny_1k_224_ema.pth"  # 👈 预训练数据集名称
        # )
        # self.convnext_model, preprocess_train, preprocess_val = open_clip.create_model_and_transforms(
        #     model_name="convnext_base_w",
        #     pretrained="/data2/lv/checkpoints/laionCLIP-convnext_base_w-laion2B-s13B-b82K/open_clip_pytorch_model.bin"
        # )

        ### dim=1024, 但论文里写的是768
        # self.convnext_model, preprocess_train, preprocess_val = open_clip.create_model_and_transforms(
        #     model_name="convnext_base_w",
        #     pretrained="/data2/lv/checkpoints/CLIP-convnext_base_w_320-laion_aesthetic-s13B-b82K/open_clip_pytorch_model.bin"
        # )
        # self.convnext_model, preprocess_train, preprocess_val = open_clip.create_model_and_transforms(
        # self.convnext_model, preprocess_train, preprocess_val = open_clip.create_model_and_transforms(
        #     model_name="convnext_base_w",
        #     pretrained="/data2/lv/checkpoints/laionCLIP-convnext_base_w-laion2B-s13B-b82K/open_clip_pytorch_model.bin"
        # )
        # self.convnext_model, preprocess_train, preprocess_val = open_clip.create_model_and_transforms(
        #     model_name="convnext_tiny",  # 👈 使用官方支持的模型名称
        #     pretrained="/data2/lv/checkpoints/convnext_tiny_1k_224_ema.pth"  # 👈 预训练数据集名称
        # )
        self.convnext_model, preprocess_train, preprocess_val = open_clip.create_model_and_transforms(
            model_name="convnext_large_d_320",
            pretrained="/data2/lv/checkpoints/laionCLIP-convnext_large_d_320-laion2B-s29B-b131K-ft/open_clip_pytorch_model.bin"
        )


        ## 报错，不符合
        # self.convnext_model, preprocess_train, preprocess_val = open_clip.create_model_and_transforms(
        #     model_name="convnext_small",
        #     pretrained="/data2/lv/checkpoints/facebookconvnext-small-224/pytorch_model.bin"
        # )

        #### 肯定选的不是图像分类模型，不然里面就不包括 encode_img 和 encode_text 操作了
        # self.convnext_model = ConvNextForImageClassification.from_pretrained("/data2/lv/checkpoints/facebookconvnext-small-224")
        # self.preprocess_train = ConvNextImageProcessor.from_pretrained("/data2/lv/checkpoints/facebookconvnext-small-224")

        # self.config = ConvNextConfig.from_pretrained("/data2/lv/checkpoints/CLIP-convnext_base_w_320-laion_aesthetic-s13B-b82K")
        # self.convnext_model = ConvNextModel.from_pretrained("/data2/lv/checkpoints/CLIP-convnext_base_w_320-laion_aesthetic-s13B-b82K")
        
        self.select_num = __C.SELECT_NUM
        self.visual_encoder = visual_encoder(__C).eval()  ### 加载模型
        self.lang_encoder = language_encoder(__C, pretrained_emb, token_size)

        self.linear_vs = nn.Linear(1024, __C.HIDDEN_SIZE)
        self.linear_ts = nn.Linear(__C.HIDDEN_SIZE, __C.HIDDEN_SIZE)      
        self.head = WeakREShead(__C)
        self.multi_scale_manner = MultiScaleFusion(v_planes=(256, 512, 1024), hiden_planes=1024, scaled=True)
        
        self.convnext_linear = nn.Linear(1536, 1024)
        self.linear = nn.Linear(768,1024)
        self.linear_sam= nn.Linear(256,1024)
        # self.clip_model = CLIPVisionTower(vision_tower = "clip model path",input_image_size=224, select_layer=12)
        
        self.clip_model = CLIPVisionTower(vision_tower = "/data2/lv/checkpoints/openaiclip-vit-base-patch32",input_image_size=224, select_layer=12)
        # self.clip_model = CLIPVisionModel.from_pretrained("/data2/lv/checkpoints/openaiclip-vit-base-patch32")
        # self.clip_model.gradient_checkpointing_enable({"use_reentrant": True})
        
    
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
    
    def forward(self, x, y):
        # x.shape=torch.Size([8, 3, 416, 416]); y.shape=torch.Size([8, 15])
        # Vision and Language Encoding
        # 这里应该是yolov3得到的结果

        # yolov3的检测效果如下
        # x.shape=torch.Size([32, 3, 416, 416])
        # 14196：这是将所有尺度的预测框（anchor boxes）合并后的总数。在YOLOv3中，每个尺度上每个单元格预测4个边界框
        # boxes_all.shape=torch.Size([32, 14196, 85])
        # x_:list, len(x_)=3, len(x_[0])=32, len(x_[0][0])=1024, len(x_[0][0][0])=13, len(x_[0][0][0][0])=13
        # len(x_[1])=32, len(x_[1][0])=512, len(x_[1][0][0])=26, len(x_[1][0][0][0])=26
        # len(x_[2])=32, len(x_[2][0])=256, len(x_[2][0][0])=52, len(x_[2][0][0][0])=52
        '''
        (Pdb) len(boxes_sml)
        3
        (Pdb) len(boxes_sml[0])
        32
        (Pdb) len(boxes_sml[0][0])
        169
        (Pdb) len(boxes_sml[0][0][0])
        4
        (Pdb) len(boxes_sml[0][0][0][0])
        85
        '''
        ##### boxes_all.shape=torch.Size([32, 14196, 85])
        # x_.shape=[torch.Size([32, 1024, 13, 13]), torch.Size([32, 512, 26, 26]), torch.Size([32, 256, 52, 52])]
        # boxes_sml[0].shape=torch.Size([32, 169, 4, 85])
        # boxes_sml[1].shape=torch.Size([32, 676, 4, 85])
        # boxes_sml[2].shape=torch.Size([32, 2704, 4, 85])
        
        with torch.no_grad():
            # x_为 原始特征图列表（三个尺度）
            # boxes_sml为 解码后的边界框预测结果
            # 对于RIS任务，可能需要proto_mask用于生成分割掩码
            if hasattr(self.visual_encoder, 'proto_mask'):
                # yolov5-seg格式
                boxes_all, x_, boxes_sml = self.visual_encoder(x)
            else:
                # yolov3格式
                boxes_all, x_, boxes_sml = self.visual_encoder(x)
                proto_mask = None
        y_ = self.lang_encoder(y)
        x_new_pro = self.re_normalize(x)

        resized_image_feature_dino = F.interpolate(x, size=(364, 364), mode='bilinear', align_corners=False)
        resized_image_feature_sam = F.interpolate(x, size=(416, 416), mode='bilinear', align_corners=False)     
        # resized_image_feature_sam = F.interpolate(x, size=(1024, 1024), mode='bilinear', align_corners=False)     
        # patch_size=16, 13 patches --> 13* 6=208
        # 416/16=26, 416/32=13

        # load clip model
        with torch.no_grad():
            # # x_new_pro.shape = torch.Size([8, 3, 416, 416])
            clip_feature = self.clip_model(x_new_pro).to(x.device)
            # print('1', clip_feature.shape) # torch.Size([8, 676, 768])
        clip_feature = self.linear(clip_feature)
        # print('2', clip_feature.shape)  # torch.Size([8, 676, 1024])
        # (8,1024,676) -> 
        clip_feature = clip_feature.permute(0, 2, 1).view(clip_feature.size(0), clip_feature.size(2), 13, 13)
        
        #load dino model
        with torch.no_grad():
            # resized_image_feature_dino = torch.Size([8, 3, 364, 364])
            dino_feature = self.dino_model(resized_image_feature_dino).last_hidden_state.to(x.device)
            # dino_feature.shape = torch.Size([8, 677, 768])
        dino_feature = dino_feature[:,1:,:]
        # dino_feature.shape = torch.Size([8, 768, 26, 26])
        dino_feature = dino_feature.transpose(1, 2).contiguous().view(dino_feature.size(0),dino_feature.size(2),26,26)
        dino_feature = F.avg_pool2d(dino_feature, kernel_size=2, stride=2)  
        dino_feature = self.linear(dino_feature.permute(0,2,3,1)).permute(0,3,1,2)
        # dino_feature = torch.Size([8, 1024, 13, 13])
        
        ### 768*2==1536
        # # load convnext model
        with torch.no_grad():
            # x_new_pro.shape = torch.Size([8, 3, 416, 416])
            convnext_feature = self.convnext_model.custom_encode_image(x_new_pro).to(x.device)
            # 0615
            # convnext_feature = self.convnext_model.encode_image(x_new_pro).to(x.device)
            # print(f"convnext_feature:{convnext_feature.shape}") # convnext_feature:torch.Size([64, 1536, 13, 13])
        convnext_feature = self.convnext_linear(convnext_feature.permute(0,2,3,1)).permute(0,3,1,2)

        #load sam model
        with torch.no_grad():
            sam_feature = self.efficientsam.image_encoder(resized_image_feature_sam).to(x.device)
        sam_feature = self.linear_sam(sam_feature.permute(0,2,3,1))
        sam_feature = sam_feature.permute(0,3,1,2)
        # torch.Size([64, 1024, 26, 26])
        sam_feature = F.avg_pool2d(sam_feature, kernel_size=2, stride=2) # 池化
        # sam_feature.shape = torch.Size([64, 1024, 13, 13])

        
        # Vision Multi Scale Fusion
        s, m, l = x_ # s：[b,1024,13,13]; m:[b,512,26,26]; l:[b,256,52,52]
        x_input = [l, m, s]
        l_new, m_new, s_new = self.multi_scale_manner(x_input)
        
        s_new_original = s_new.clone()
        
        # 拼接的时候，必须保证这几个特征的 H,W 一致，应该都是13，13
        # [b, dim, 13, 13] -> [b,4,dim,13,13] （其实现在还没有变，之后stack之后才变）
        dynamic_features = [clip_feature, dino_feature, sam_feature, convnext_feature]
        '''
        (Pdb) clip_feature.shape
        torch.Size([8, 1024, 26, 26])
        (Pdb) dino_feature.shape
        torch.Size([8, 1024, 13, 13])
        (Pdb) sam_feature.shape
        torch.Size([8, 1024, 32, 32])
        ''' 
        yolo_feature = F.adaptive_avg_pool2d(s_new, (1, 1)).permute(0,2,3,1).squeeze(1) #(64, 1,1024)

        # Calculate the probability distribution of router_logits
        router_logits = self.linear_router(yolo_feature.detach()).squeeze(1)
        router_logits= torch.softmax(router_logits,dim=-1)

        ## 0618 add
        ## 分布均匀，概率值尽量不是0/1，即xlogx值为负，且不接近0；为了说明这是损失，那就使用1+entropy=loss， entropy为负，entropy越小越好
        # sparse_loss = -torch.sum(router_logits * torch.log(router_logits + 1e-10), dim=-1).mean()
        # sparse_loss = 1 - sparse_loss
        
        sparse_loss = torch.sum(router_logits * torch.log(router_logits + 1e-10), dim=-1).mean()

        # sparse_loss = torch.tensor(0.0)

        top1_probs, top1_idx = torch.topk(router_logits, 2, dim=1)

        # [b,4,1024,13,13]
        selected_features = torch.stack(dynamic_features, dim=1)
        # [b,1024,13,13] 选出最优的那个特征
        selected_feature1 = selected_features[torch.arange(selected_features.size(0)), top1_idx[:, 0]]


        # Get the value of router_logits for the corresponding index
        batch_size = router_logits.size(0)
        selected_logits0 = router_logits[torch.arange(batch_size), top1_idx[:, 0]]
        selected_logits1 = router_logits[torch.arange(batch_size), top1_idx[:, 1]] 


        logits_sum = selected_logits0 + selected_logits1 
        selected_logits0 = selected_logits0 / logits_sum
        selected_logits1 = selected_logits1 / logits_sum


        # 融合 s_new(应该是darknet获取的) 和 可选的多个特征
        # s_new=[b, 1024，13，13]是原yolo特征， 进行加权求和。
        s_new = s_new * selected_logits0[:, None, None, None] + \
                selected_feature1 * selected_logits1[:, None, None, None]            

        z_expert = self.projector_expert(selected_feature1)
        z_yolo = self.projector_yolo(s_new_original)

        temperature = 0.5
        batch_size = z_expert.size(0)
        z_expert_norm = F.normalize(z_expert, dim=1)
        z_yolo_norm = F.normalize(z_yolo, dim=1)
        # 这里获取了一个similarity矩阵，注意！！！！这里其实就是在对齐 yolo得到的特征 和 多专家得到的特征！！！
        similarity_matrix = torch.matmul(z_expert_norm, z_yolo_norm.T)
        positive_sample = torch.diag(similarity_matrix)
        labels = torch.arange(batch_size).to(x.device)
        criterion = nn.CrossEntropyLoss()
        logits = similarity_matrix / temperature
        ### 然后这里就是对应的损失，就是视觉对齐损失
        loss_contrastive = criterion(logits, labels)
        x_ = [s_new, m_new, l_new]

        # Anchor Selection
        boxes_sml_new = []

        # 考虑13*13维度的anchor特征
        mean_i = torch.mean(boxes_sml[0], dim=2, keepdim=True)
        mean_i = mean_i.squeeze(2)[:, :, 4] # 获取boxes_sml里面的置信度
        vals, indices = mean_i.topk(k=int(self.select_num), dim=1, largest=True, sorted=True)
        bs, gridnum, anncornum, ch = boxes_sml[0].shape
        bs_, selnum = indices.shape
        box_sml_new = boxes_sml[0].masked_select(
            torch.zeros(bs, gridnum).to(boxes_sml[0].device).scatter(1, indices, 1).bool().unsqueeze(2).unsqueeze(
                3).expand(bs, gridnum, anncornum, ch)).contiguous().view(bs, selnum, anncornum, ch)
        boxes_sml_new.append(box_sml_new)

        batchsize, dim, h, w = x_[0].size()
        i_new = x_[0].view(batchsize, dim, h * w).permute(0, 2, 1)
        bs, gridnum, ch = i_new.shape
        i_new = i_new.masked_select(
            torch.zeros(bs, gridnum).to(i_new.device).scatter(1, indices, 1).
                bool().unsqueeze(2).expand(bs, gridnum,ch)).contiguous().view(bs, selnum, ch)
        
        recon_text_feature = self.linear_decoder(i_new)
        #pooling
        recon_text_feature_pooled = recon_text_feature.mean(dim=1,keepdim=True)
        recon_loss = F.mse_loss(recon_text_feature_pooled, y_['flat_lang_feat'].unsqueeze(1))   # 文本对齐损失，
        
        # Anchor-based Contrastive Learning
        x_new = self.linear_vs(i_new)
        y_new = self.linear_ts(y_['flat_lang_feat'].unsqueeze(1))

        '''
        loss: 锚点-文本损失
        recon_loss: 文本引导对齐损失
        loss_contrastive: 视觉对比损失

        文本引导对齐（text-guided alignment）​​：论文中通过公式9（文本特征与路由特征的距离最小化）实现。代码中通过一个重构损失recon_loss体现：
        这类似于论文的文本对齐损失（公式9），但实现方式不同（论文是直接计算特征距离，这里是解码后计算MSE）。
     
        # 计算对比损失（类似InfoNCE）
        similarity_matrix = torch.matmul(z_expert_norm, z_yolo_norm.T)
        loss_contrastive: 视觉对比损失...
        '''
        if self.training:
            loss = self.head(x_new, y_new)
            total_loss = loss + recon_loss + self.lambda_sparse * sparse_loss + loss_contrastive
            return total_loss, loss, recon_loss, self.lambda_sparse * sparse_loss, loss_contrastive
        else:
            # RIS任务：输出分割掩码
            # 1. 获取topk anchor的预测
            predictions_s = self.head(x_new, y_new)  # [B, 1, K]
            
            # 2. 生成分割掩码
            batch_size = predictions_s.size(0)
            select_num = predictions_s.size(-1)
            
            if proto_mask is not None:
                # 使用yolov5-seg的proto_mask生成分割掩码
                # 取topk anchor的box坐标
                bs, gridnum, anncornum, ch = boxes_sml[0].shape
                box_topk = boxes_sml[0][torch.arange(bs).unsqueeze(1), indices, 0, :4]  # [B, K, 4]
                
                # 使用predictions_s作为mask系数
                mask_coeff = predictions_s.squeeze(1)  # [B, K]
                
                # 生成mask
                masks = []
                for b in range(batch_size):
                    pm = proto_mask[b]  # [mask_dim, H, W]
                    coeff = mask_coeff[b].unsqueeze(0)  # [1, K] -> [K, mask_dim]
                    box = box_topk[b]  # [K, 4]
                    
                    # 调用process_mask生成分割掩码
                    mask = process_mask(pm, coeff, box, x.shape[2:], upsample=True)  # [K, H, W]
                    masks.append(mask)
                
                masks = torch.stack(masks, dim=0)  # [B, K, H, W]
                return masks
            else:
                # 直接使用预测结果
                if len(predictions_s.shape) == 3:
                    mask_pred = predictions_s.squeeze(1)  # [B, K]
                    return mask_pred
                else:
                    return predictions_s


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