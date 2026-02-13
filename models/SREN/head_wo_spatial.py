# coding=utf-8
import torch
import pdb
import torch.nn as nn
import torch.nn.functional as F

'''
getContrast函数变量维度讲解：
vis_emb: [64,17,512]
lan_emb: [64,1,512]

sim_map: [64,64,1,17] # 计算每个锚框与语言特征的相似度
max_sims: [64,64,2] # 每个位置取两个最大值（压缩了q维度）
max_sim_0: [64,64] # 每个样本的每个锚框与语言特征的最大相似度
max_sim_1: [64,64] # 第二大相似度
'''


def getContrast(vis_emb, lan_emb, add_recon_loss=False):
    sim_map = torch.einsum('avd, bqd -> baqv',vis_emb,lan_emb) # 若想保留两个独立的 batch 维，必须用不同字母
    batchsize = sim_map.shape[0]
    max_sims,_ = sim_map.topk(k=2, dim=-1, largest=True, sorted=True)   # (b,a,q,v)->(b,a,q,2)
    max_sims = max_sims.squeeze(2) # 保证q为1，(b,a,q,2)->(b,a,2)

    # Negative Anchor Augmentation
    max_sim_0,max_sim_1 = max_sims[...,0],max_sims[...,1]   # 选sim_0为正样本，sim_1为负样本
    max_sim_1 = max_sim_1.masked_select(~torch.eye(batchsize).bool().to(max_sim_1.device)).contiguous().view(batchsize,batchsize-1)
    '''
    max_sim_1 是来自同一批次的其他样本的次高相似性的区域为负样本；

    1.使用 torch.eye(64)创建对角矩阵（对角线为 True，其余为 False）。
    2.~取反后，masked_select会剔除对角线元素（即避免同一样本的视觉和语言特征被误判为负样本）。
    3.最终 max_sim_1形状变为 [64, 63]（每个样本保留 63 个负样本）。
    ### 这里的负样本是 [64,63]里面的；
    '''
    new_logits = torch.cat([max_sim_0,max_sim_1],dim=1)

    target = torch.eye(batchsize).to(vis_emb.device) ### 在这里又做了一次对角线的计算，所以只会将[64,64]里面的对角线元素当成正样本
    target_pred = torch.argmax(target, dim=1)
    contrast_loss = nn.CrossEntropyLoss(reduction="mean")(new_logits, target_pred)

    if add_recon_loss:
        diag_sim_map = torch.diagonal(sim_map, dim1=0, dim2=1).permute(2, 0, 1)  # [bs, 1, 17]
        sim_scores = diag_sim_map.squeeze(1)  # [bs, 17]
        
        # 选择相似度最高的视觉特征
        _, best_indices = sim_scores.max(dim=1)  # [bs]
        best_vis_features = vis_emb[torch.arange(vis_emb.size(0)), best_indices]  # [bs, hidden_size]
        
        # 简单的线性变换重建文本
        recon_text_feature = F.linear(best_vis_features, 
                                    weight=torch.randn(512, vis_emb.size(-1), device=vis_emb.device, requires_grad=True))
        original_text_feature = lan_emb.squeeze(1)  # [bs, hidden_size]
        recon_loss = F.mse_loss(recon_text_feature, original_text_feature)
        return contrast_loss, recon_loss

    return contrast_loss



def getPrediction(vis_emb, lan_emb):
    sim_map = torch.einsum('bkd, byd -> byk', vis_emb, lan_emb)
    maxval, v = sim_map.max(dim=2, keepdim=True)  
    predictions = torch.zeros_like(sim_map).to(sim_map.device).scatter(2,v.expand(sim_map.shape), 1).bool()
    return predictions



class WeakREChead(nn.Module):
    def __init__(self, __C):
        super(WeakREChead, self).__init__()

    def forward(self, vis_fs, lan_fs, neg_fs=None):
        if self.training:
            # contrast_loss = getContrast_0930(vis_fs, lan_fs, neg_fs)
            contrast_loss = getContrast(vis_fs, lan_fs)
            return contrast_loss
        else:
            predictions = getPrediction(vis_fs, lan_fs)
            return predictions