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



def getContrast_0930(vis_emb, lan_emb, neg_emb):
    """
    基于归一化的对比学习损失函数
    目标：让正样本相似度接近1，负样本相似度接近0
    """
    
    sim_map = torch.einsum('avd, bqd -> baqv', vis_emb, lan_emb)
    batchsize = sim_map.shape[0]
    max_sims, _ = sim_map.topk(k=2, dim=-1, largest=True, sorted=True)
    max_sims = max_sims.squeeze(2)

    # 批次内负样本
    max_sim_0, max_sim_1 = max_sims[..., 0], max_sims[..., 1]
    max_sim_1 = max_sim_1.masked_select(~torch.eye(batchsize).bool().to(max_sim_1.device)).contiguous().view(batchsize, batchsize-1)
    
    # 额外负样本
    sample_neg_sim = []
    if neg_emb.numel() > 0:
        neg_sim = torch.einsum('bkd, byd -> byk', neg_emb, lan_emb)
        neg_sim = neg_sim.squeeze(1)

        max_neg_sim, _ = neg_sim.max(dim=1, keepdim=True) # torch.Size([64, 1])
        sample_neg_sim.append(max_neg_sim)
        
        # 选择中等相似度的负样本（更稳定）
        # median_idx = neg_sim.size(1) // 2
        # sorted_indices = torch.argsort(neg_sim, dim=1)
        # median_neg_sim = neg_sim.gather(1, sorted_indices[:, median_idx:median_idx+1])
        # sample_neg_sim.append(median_neg_sim)
    
    # 组合所有负样本
    all_neg_sim = [max_sim_1] + sample_neg_sim
    all_neg_sim = torch.cat(all_neg_sim, dim=1)
    pos_sim = torch.diagonal(max_sim_0).unsqueeze(1)
    
    # 归一化到[0,1]范围
    # 使用sigmoid函数进行归一化
    pos_sim_norm = torch.sigmoid(pos_sim)  # [B, 1]
    neg_sim_norm = torch.sigmoid(all_neg_sim)  # [B, N_neg]
    
    # 计算损失：正样本接近1，负样本接近0
    pos_loss = F.mse_loss(pos_sim_norm, torch.ones_like(pos_sim_norm))
    neg_loss = F.mse_loss(neg_sim_norm, torch.zeros_like(neg_sim_norm))
    
    # 组合损失
    contrast_loss = pos_loss + neg_loss
    
    return contrast_loss


def getContrast_0930_normalized_v2(vis_emb, lan_emb, neg_emb):
    """
    改进的归一化对比学习损失函数
    使用更稳定的归一化策略
    """
    sim_map = torch.einsum('avd, bqd -> baqv', vis_emb, lan_emb)
    batchsize = sim_map.shape[0]
    max_sims, _ = sim_map.topk(k=2, dim=-1, largest=True, sorted=True)
    max_sims = max_sims.squeeze(2)

    # 批次内负样本
    max_sim_0, max_sim_1 = max_sims[..., 0], max_sims[..., 1]
    max_sim_1 = max_sim_1.masked_select(~torch.eye(batchsize).bool().to(max_sim_1.device)).contiguous().view(batchsize, batchsize-1)
    
    # 额外负样本
    sample_neg_sim = []
    if neg_emb.numel() > 0:
        neg_sim = torch.einsum('bkd, byd -> byk', neg_emb, lan_emb)
        neg_sim = neg_sim.squeeze(1)
        
        # 随机选择一个负样本
        if neg_sim.size(1) > 0:
            rand_indices = torch.randint(0, neg_sim.size(1), (batchsize, 1), device=neg_sim.device)
            rand_neg_sim = neg_sim.gather(1, rand_indices)
            sample_neg_sim.append(rand_neg_sim)
    
    # 组合所有负样本
    all_neg_sim = [max_sim_1] + sample_neg_sim
    all_neg_sim = torch.cat(all_neg_sim, dim=1)
    pos_sim = torch.diagonal(max_sim_0).unsqueeze(1)
    
    # 使用温度参数和归一化
    temperature = 0.1
    pos_sim_scaled = pos_sim / temperature
    neg_sim_scaled = all_neg_sim / temperature
    
    # 归一化到[0,1]范围
    pos_sim_norm = torch.sigmoid(pos_sim_scaled)
    neg_sim_norm = torch.sigmoid(neg_sim_scaled)
    
    # 计算损失
    pos_loss = F.mse_loss(pos_sim_norm, torch.ones_like(pos_sim_norm))
    neg_loss = F.mse_loss(neg_sim_norm, torch.zeros_like(neg_sim_norm))
    
    # 加权组合
    contrast_loss = 2.0 * pos_loss + neg_loss  # 正样本损失权重更高
    
    return contrast_loss


def getContrast_0930_normalized_v3(vis_emb, lan_emb, neg_emb):
    """
    基于margin的归一化对比学习损失函数
    使用margin来增强正负样本的分离度
    """
    sim_map = torch.einsum('avd, bqd -> baqv', vis_emb, lan_emb)
    batchsize = sim_map.shape[0]
    max_sims, _ = sim_map.topk(k=2, dim=-1, largest=True, sorted=True)
    max_sims = max_sims.squeeze(2)

    # 批次内负样本
    max_sim_0, max_sim_1 = max_sims[..., 0], max_sims[..., 1]
    max_sim_1 = max_sim_1.masked_select(~torch.eye(batchsize).bool().to(max_sim_1.device)).contiguous().view(batchsize, batchsize-1)
    
    # 额外负样本
    sample_neg_sim = []
    if neg_emb.numel() > 0:
        neg_sim = torch.einsum('bkd, byd -> byk', neg_emb, lan_emb)
        neg_sim = neg_sim.squeeze(1)
        
        # 选择中位数负样本
        median_idx = neg_sim.size(1) // 2
        sorted_indices = torch.argsort(neg_sim, dim=1)
        median_neg_sim = neg_sim.gather(1, sorted_indices[:, median_idx:median_idx+1])
        sample_neg_sim.append(median_neg_sim)
    
    # 组合所有负样本
    all_neg_sim = [max_sim_1] + sample_neg_sim
    all_neg_sim = torch.cat(all_neg_sim, dim=1)
    pos_sim = torch.diagonal(max_sim_0).unsqueeze(1)
    
    # 归一化
    pos_sim_norm = torch.sigmoid(pos_sim)
    neg_sim_norm = torch.sigmoid(all_neg_sim)
    
    # 使用margin loss
    margin = 0.5  # 正负样本之间的margin
    pos_target = torch.ones_like(pos_sim_norm)
    neg_target = torch.zeros_like(neg_sim_norm)
    
    # 正样本损失：希望接近1
    pos_loss = F.mse_loss(pos_sim_norm, pos_target)
    
    # 负样本损失：希望接近0，并且与正样本有足够margin
    neg_loss = F.mse_loss(neg_sim_norm, neg_target)
    
    # Margin loss：确保正负样本分离度
    margin_loss = F.relu(margin - (pos_sim_norm - neg_sim_norm.max(dim=1, keepdim=True)[0])).mean()
    
    # 组合损失
    contrast_loss = pos_loss + neg_loss + margin_loss
    
    return contrast_loss


class WeakREChead(nn.Module):
    def __init__(self, __C):
        super(WeakREChead, self).__init__()
        # 添加对比学习策略选择
        # self.contrast_strategy = getattr(__C, 'CONTRAST_STRATEGY', 'normalized')  # 'original', 'normalized', 'normalized_v2', 'normalized_v3'
        self.contrast_strategy = 'normalized'
        # 打印当前使用的策略
        print(f"Using contrast learning strategy: {self.contrast_strategy}")

    def forward(self, vis_fs, lan_fs, neg_fs=None):
        if self.training:
            if self.contrast_strategy == 'original':
                # 使用原始对比学习（最稳定）
                contrast_loss = getContrast(vis_fs, lan_fs)
            elif self.contrast_strategy == 'normalized':
                # 使用归一化版本（推荐）
                contrast_loss = getContrast_0930(vis_fs, lan_fs, neg_fs)
            elif self.contrast_strategy == 'normalized_v2':
                # 使用改进的归一化版本
                contrast_loss = getContrast_0930_normalized_v2(vis_fs, lan_fs, neg_fs)
            elif self.contrast_strategy == 'normalized_v3':
                # 使用基于margin的归一化版本
                contrast_loss = getContrast_0930_normalized_v3(vis_fs, lan_fs, neg_fs)
            else:
                # 默认使用归一化版本
                contrast_loss = getContrast_0930(vis_fs, lan_fs, neg_fs)
            
            return contrast_loss
        else:
            predictions = getPrediction(vis_fs, lan_fs)
            return predictions



'''
我怀疑问题可能在于：
负样本来源问题：
1.neg_emb 来自第二阶段被过滤掉的候选框
这些候选框可能质量太差，作为负样本不够有效
2.对比学习目标冲突：
空间信息的选择可能与对比学习目标冲突
空间奖励可能让模型选择了错误的候选框
3.训练不稳定：
从日志看，损失在波动，可能训练不稳定
'''