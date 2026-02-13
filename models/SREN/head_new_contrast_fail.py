# coding=utf-8
import torch
import pdb
import torch.nn as nn
import torch.nn.functional as F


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
    改进的两步对比学习函数：
    1. 第一步：使用 (B, B) 矩阵 AA 做对比学习
    2. 第二步：使用 (B, 2) 矩阵 CC 做对比学习，正样本来自 AA，负样本来自 neg_emb
    """
    sim_map = torch.einsum('avd, bqd -> baqv', vis_emb, lan_emb)
    batchsize = sim_map.shape[0]
    max_sims, _ = sim_map.topk(k=2, dim=-1, largest=True, sorted=True)
    max_sims = max_sims.squeeze(2)  # (b,a,2)

    # 第一步：构建 (B, B) 矩阵 AA 做对比学习，与 getContrast 保持一致
    max_sim_0, max_sim_1 = max_sims[..., 0], max_sims[..., 1]
    max_sim_1 = max_sim_1.masked_select(~torch.eye(batchsize).bool().to(max_sim_1.device)).contiguous().view(batchsize, batchsize-1)
    
    # 构建 logits，与 getContrast 完全一致
    new_logits = torch.cat([max_sim_0, max_sim_1], dim=1)  # [B, B + (B-1)] = [B, 2B-1]
    
    # 目标标签，与 getContrast 完全一致
    target = torch.eye(batchsize).to(vis_emb.device)
    target_pred = torch.argmax(target, dim=1)
    loss_AA = nn.CrossEntropyLoss(reduction="mean")(new_logits, target_pred)
    
    # 第二步：构建 (B, 2) 矩阵 CC 做对比学习
    # 正样本：来自 AA 的对角线元素（真正的正样本）
    pos_sim = torch.diagonal(max_sim_0).unsqueeze(1)  # [B, 1] - 正样本
    
    # 负样本：来自 neg_emb
    if neg_emb.numel() > 0:
        neg_sim = torch.einsum('bkd, byd -> byk', neg_emb, lan_emb)
        neg_sim = neg_sim.squeeze(1)  # [B, N_neg]
        
        # 选择每个样本的最强负样本
        max_neg_sim, _ = neg_sim.max(dim=1, keepdim=True)  # [B, 1]
        
        # 构建 (B, 2) 矩阵 CC
        CC = torch.cat([pos_sim, max_neg_sim], dim=1)  # [B, 2]
        
        # 目标：第一个位置为正样本
        target_CC = torch.zeros(batchsize, dtype=torch.long, device=vis_emb.device)
        loss_CC = nn.CrossEntropyLoss(reduction="mean")(CC, target_CC)
    else:
        # 如果没有 neg_emb，loss_CC = 0
        loss_CC = torch.tensor(0.0, device=vis_emb.device)
    
    # 组合两个损失
    total_loss = loss_AA + loss_CC
    
    return total_loss


def getContrast_weighted(vis_emb, lan_emb, neg_emb, temperature=0.07, wh=1.0, we=0.5):
    """
    基于图像公式的加权对比损失函数：
    Lw-contrast = -log(exp(s+/τ) / (exp(s+/τ) + wh*Σexp(s_hard-/τ) + we*Σexp(s_easy-/τ)))
    
    Args:
        vis_emb: 视觉特征 [B, A, D]
        lan_emb: 语言特征 [B, Q, D]
        neg_emb: 难负样本特征 [B, N_hard, D]
        temperature: 温度参数 τ
        wh: 难负样本权重
        we: 简单负样本权重
    """
    sim_map = torch.einsum('avd, bqd -> baqv', vis_emb, lan_emb)
    batchsize = sim_map.shape[0]
    max_sims, _ = sim_map.topk(k=2, dim=-1, largest=True, sorted=True)
    max_sims = max_sims.squeeze(2)  # (b,a,2)
    
    # 正样本：对角线元素 s+ = s(ts, v+)
    pos_sim = torch.diagonal(max_sims[..., 0])  # [B] - 正样本相似度
    
    # 简单负样本：来自同一批次的其他样本（除了对角线）
    max_sim_0, max_sim_1 = max_sims[..., 0], max_sims[..., 1]
    easy_neg_sim = max_sim_1.masked_select(~torch.eye(batchsize).bool().to(max_sim_1.device)).contiguous().view(batchsize, batchsize-1)
    
    # 难负样本：来自 neg_emb
    if neg_emb.numel() > 0:
        hard_neg_sim = torch.einsum('bkd, byd -> byk', neg_emb, lan_emb)
        hard_neg_sim = hard_neg_sim.squeeze(1)  # [B, N_hard]
    else:
        hard_neg_sim = torch.empty(batchsize, 0, device=vis_emb.device)
    
    # 计算加权对比损失
    total_loss = 0.0
    
    for i in range(batchsize):
        # 正样本相似度
        s_pos = pos_sim[i] / temperature  # s+/τ
        
        # 难负样本相似度
        if hard_neg_sim.size(1) > 0:
            s_hard_neg = hard_neg_sim[i] / temperature  # s_hard-/τ
            hard_term = wh * torch.sum(torch.exp(s_hard_neg))
        else:
            hard_term = 0.0
        
        # 简单负样本相似度
        s_easy_neg = easy_neg_sim[i] / temperature  # s_easy-/τ
        easy_term = we * torch.sum(torch.exp(s_easy_neg))
        
        # 分母：exp(s+/τ) + wh*Σexp(s_hard-/τ) + we*Σexp(s_easy-/τ)
        denominator = torch.exp(s_pos) + hard_term + easy_term
        
        # 分子：exp(s+/τ)
        numerator = torch.exp(s_pos)
        
        # 损失：-log(numerator / denominator)
        loss_i = -torch.log(numerator / denominator)
        total_loss += loss_i
    
    # 平均损失
    total_loss = total_loss / batchsize
    
    return total_loss


def getContrast_weighted_v2(vis_emb, lan_emb, neg_emb, temperature=0.1, wh=1.0, we=0.5):
    """
    优化版本的加权对比损失函数，使用向量化操作提高效率：
    Lw-contrast = -log(exp(s+/τ) / (exp(s+/τ) + wh*Σexp(s_hard-/τ) + we*Σexp(s_easy-/τ)))
    """

    sim_map = torch.einsum('avd, bqd -> baqv', vis_emb, lan_emb) # torch.Size([64, 64, 1, 17])
    batchsize = sim_map.shape[0]
    max_sims, _ = sim_map.topk(k=2, dim=-1, largest=True, sorted=True) # torch.Size([64, 64, 1, 2])
    max_sims = max_sims.squeeze(2)  # (b,a,2)
    
    # 正样本：对角线元素 s+ = s(ts, v+)
    pos_sim = torch.diagonal(max_sims[..., 0])  # [B] - 正样本相似度
    
    # 简单负样本：来自同一批次的其他样本（除了对角线）
    max_sim_0, max_sim_1 = max_sims[..., 0], max_sims[..., 1]
    easy_neg_sim = max_sim_1.masked_select(~torch.eye(batchsize).bool().to(max_sim_1.device)).contiguous().view(batchsize, batchsize-1)
    
    # 难负样本：来自 neg_emb
    if neg_emb.numel() > 0:
        # 计算neg_emb与lan_emb的相似度
        hard_neg_sim = torch.einsum('bkd, bqd -> bqk', neg_emb, lan_emb)   # torch.Size([64, 1, 17])
        hard_neg_sim = hard_neg_sim.squeeze(1)  # [B, K] - 移除Q维度
    else:
        hard_neg_sim = torch.empty(batchsize, 0, device=vis_emb.device)
    
    # 数值稳定性处理：使用log-sum-exp技巧
    # 计算 log(exp(s+/τ) + wh*Σexp(s_hard-/τ) + we*Σexp(s_easy-/τ))
    
    # 正样本项
    pos_logits = pos_sim / temperature  # [B]
    
    # 难负样本项
    if hard_neg_sim.size(1) > 0:
        hard_neg_logits = hard_neg_sim / temperature  # [B, K]
        # 使用logsumexp避免数值溢出
        hard_term = wh * torch.logsumexp(hard_neg_logits, dim=1)  # [B]
    else:
        hard_term = torch.full((batchsize,), float('-inf'), device=vis_emb.device)
    
    # 简单负样本项
    easy_neg_logits = easy_neg_sim / temperature  # [B, B-1]
    easy_term = we * torch.logsumexp(easy_neg_logits, dim=1)  # [B]
    
    # 计算log分母：log(exp(pos) + exp(hard) + exp(easy))
    # 使用logsumexp技巧：log(exp(a) + exp(b) + exp(c)) = logsumexp([a, b, c])
    log_denominator = torch.logsumexp(torch.stack([pos_logits, hard_term, easy_term], dim=1), dim=1)  # [B]
    
    # 损失：-log(exp(pos) / denominator) = -pos + log(denominator)
    loss = -pos_logits + log_denominator  # [B]
    
    # 平均损失
    total_loss = torch.mean(loss)
    
    return total_loss



class WeakREChead(nn.Module):
    def __init__(self, __C):
        super(WeakREChead, self).__init__()
        # 添加损失函数配置参数
        self.loss_type = getattr(__C, 'CONTRAST_LOSS_TYPE', 'weighted_v2')  # 'original', '0930', 'weighted', 'weighted_v2'
        self.temperature = getattr(__C, 'TEMPERATURE', 0.07)
        self.wh = getattr(__C, 'HARD_NEG_WEIGHT', 1.0)  # 难负样本权重
        self.we = getattr(__C, 'EASY_NEG_WEIGHT', 0.5)  # 简单负样本权重

    def forward(self, vis_fs, lan_fs, neg_fs=None):
        if self.training:
            if self.loss_type == 'original':
                contrast_loss = getContrast(vis_fs, lan_fs)
            elif self.loss_type == '0930':
                contrast_loss = getContrast_0930(vis_fs, lan_fs, neg_fs)
            elif self.loss_type == 'weighted':
                contrast_loss = getContrast_weighted(vis_fs, lan_fs, neg_fs, 
                                                   self.temperature, self.wh, self.we)
            elif self.loss_type == 'weighted_v2':
                contrast_loss = getContrast_weighted_v2(vis_fs, lan_fs, neg_fs, 
                                                      self.temperature, self.wh, self.we)
            else:
                raise ValueError(f"Unknown loss type: {self.loss_type}")
            return contrast_loss
        else:
            predictions = getPrediction(vis_fs, lan_fs)
            return predictions