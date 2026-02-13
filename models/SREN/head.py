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


# ### 可以尝试构建更加丰富的负样本;;;不同批次之间的
def getContrast_v2(vis_emb, lan_emb, num_negatives=5):
    sim_map = torch.einsum('avd, bqd -> baqv', vis_emb, lan_emb)
    batchsize = sim_map.shape[0]
    
    # 选择top-k个相似度，k > 2 来获得更多负样本
    k = min(num_negatives + 1, batchsize)  # +1 是为了包含正样本
    max_sims, _ = sim_map.topk(k=k, dim=-1, largest=True, sorted=True)
    max_sims = max_sims.squeeze(2)  # (b,a,k)
    
    # 第一个为正样本，其余为负样本
    positive_sim = max_sims[..., 0]  # (b,a)
    negative_sims = max_sims[..., 1:]  # (b,a,k-1)
    
    # 直接使用当前batch的负样本
    new_logits_list = []
    for b in range(batchsize):
        pos = positive_sim[b:b+1, :]  # (1,a)
        neg = negative_sims[b, :, :].flatten().unsqueeze(0)  # (1, a*(k-1))
        batch_logits = torch.cat([pos, neg], dim=1)  # (1, a + a*(k-1))
        new_logits_list.append(batch_logits)
    
    new_logits = torch.cat(new_logits_list, dim=0)  # (b, a + a*(k-1))
    
    # 创建目标标签（第一个位置为正样本）
    target = torch.zeros(batchsize, dtype=torch.long, device=vis_emb.device)
    
    loss = nn.CrossEntropyLoss(reduction="mean")(new_logits, target)
    return loss

'''
正样本：同一样本中与语言描述最匹配的锚框
负样本：同一样本中的其他锚框
'''
# 样本内部对比学习，使用同一样本内的不同锚框进行对比。
def get_sample_internal_contrast(vis_emb, lan_emb, num_negatives=None):
    """
    样本内部对比学习函数：
    1. 针对每个样本，找到与该样本语言描述最匹配的锚框作为正样本
    2. 使用同一样本内其他锚框作为负样本
    3. 不需要其他样本的锚框参与
    
    参数:
        vis_emb: 视觉特征 [batch_size, num_anchors, embedding_dim]
        lan_emb: 语言特征 [batch_size, 1, embedding_dim] 或 [batch_size, embedding_dim]
        num_negatives: 每个正样本使用的负样本数量（如为None，使用所有其他锚框）
    
    返回:
        对比损失值
    """
    # 确保语言特征维度正确
    if lan_emb.dim() == 3:
        lan_emb = lan_emb.squeeze(1)  # [batch_size, embedding_dim]
    
    # 计算所有锚框与语言描述的相似度
    # [batch_size, num_anchors, embedding_dim] * [batch_size, embedding_dim] -> [batch_size, num_anchors]
    similarity_scores = torch.sum(vis_emb * lan_emb.unsqueeze(1), dim=-1)
    
    # 获取每个样本的最高相似度锚框（正样本）
    max_sim_values, max_sim_indices = similarity_scores.max(dim=1, keepdim=True)
    
    # 创建正样本掩码
    batch_size, num_anchors = similarity_scores.shape
    pos_mask = torch.zeros_like(similarity_scores, dtype=torch.bool)
    pos_mask.scatter_(1, max_sim_indices, True)
    
    # 损失初始化
    loss = 0.0
    valid_samples = 0
    
    for i in range(batch_size):
        # 当前样本的正样本分数
        pos_score = max_sim_values[i]  # [1]
        
        # 当前样本的负样本分数（同一样本内其他锚框）
        neg_mask_i = ~pos_mask[i]  # [num_anchors]
        neg_scores = similarity_scores[i][neg_mask_i]  # [num_neg]
        
        # 如果没有负样本可用，跳过该样本（只发生在num_anchors=1的情况）
        if len(neg_scores) == 0:
            continue
        
        # 如果指定负样本数量，则随机选择
        if num_negatives is not None and len(neg_scores) > num_negatives:
            rand_indices = torch.randperm(len(neg_scores))[:num_negatives]
            neg_scores = neg_scores[rand_indices]
        
        # 确保维度正确：pos_score是标量，neg_scores是一维张量
        # 修复维度问题：将pos_score转换为与neg_scores相同的维度
        pos_score_expanded = pos_score.expand(1)  # [1]
        
        # 构建正负样本对比logits
        logits = torch.cat([pos_score_expanded, neg_scores])  # [1 + num_neg]
        
        # 目标：第一个位置为正样本
        target = torch.zeros(1, dtype=torch.long, device=logits.device)
        
        # 计算当前样本的对比损失
        # 添加批次维度：logits从[1+num_neg]变为[1, 1+num_neg]
        loss += F.cross_entropy(logits.unsqueeze(0), target)
        valid_samples += 1
    
    # 计算平均损失
    if valid_samples > 0:
        loss /= valid_samples
    else:
        # 如果没有有效样本，返回0损失
        loss = torch.tensor(0.0, device=vis_emb.device)
    
    return loss


def get_sample_internal_contrast_improved(vis_emb, lan_emb, num_negatives=None):
    if lan_emb.dim() == 3:
        lan_emb = lan_emb.squeeze(1)
    
    # 计算所有锚框与语言描述的相似度
    similarity_scores = torch.sum(vis_emb * lan_emb.unsqueeze(1), dim=-1)
    
    # 获取每个样本的最高相似度锚框（正样本）
    max_sim_values, max_sim_indices = similarity_scores.max(dim=1, keepdim=True)
    
    batch_size, num_anchors = similarity_scores.shape
    loss = 0.0
    valid_samples = 0
    
    for i in range(batch_size):
        # 正样本分数
        pos_score = max_sim_values[i]  # [1]
        
        # 负样本：同一样本内其他锚框
        neg_mask_i = torch.ones(num_anchors, dtype=torch.bool, device=similarity_scores.device)
        neg_mask_i[max_sim_indices[i]] = False
        neg_scores = similarity_scores[i][neg_mask_i]  # [num_anchors-1]
        
        if len(neg_scores) == 0:
            continue
            
        # 添加温度系数和margin来增强学习信号
        temperature = 0.1
        margin = 0.1
        
        # 计算对比损失（带margin的 triplet loss风格）
        pos_exp = torch.exp(pos_score / temperature)
        neg_exp_sum = torch.sum(torch.exp(neg_scores / temperature))
        
        # 带margin的损失
        loss_item = -torch.log(pos_exp / (pos_exp + neg_exp_sum + 1e-8)) + margin
        loss += loss_item
        valid_samples += 1
    
    if valid_samples > 0:
        loss /= valid_samples
    else:
        loss = torch.tensor(0.0, device=vis_emb.device)
    
    return loss


#### 使用混合策略
def get_mixed_contrast(vis_emb, lan_emb, alpha=0.5):
    # 批次级别对比损失
    batch_loss = getContrast(vis_emb, lan_emb)
    
    # 样本内对比损失
    internal_loss = get_sample_internal_contrast(vis_emb, lan_emb)
    
    # 混合损失
    # return alpha * batch_loss + (1 - alpha) * internal_loss
    print(f"batch_loss:{batch_loss}, internal_loss:{internal_loss}")
    return batch_loss + internal_loss


##### 使用混合策略，同时使用锚点级别和批次级别的 作为负样本
def getContrast_v3(vis_emb, lan_emb, num_anchor_negatives=3, num_batch_negatives=2):
    """
    混合策略：既使用锚点级别的负样本，也使用批次级别的负样本
    """
    sim_map = torch.einsum('avd, bqd -> baqv', vis_emb, lan_emb)  # [b, a, 1, v]
    batchsize, num_anchors = sim_map.shape[0], sim_map.shape[1]
    
    # 锚点级别的对比
    sim_map_anchor = sim_map.reshape(batchsize * num_anchors, 1, -1)  # [b*a, 1, v]
    
    # 选择锚点级别的top-k
    k_anchor = min(num_anchor_negatives + 1, batchsize * num_anchors)
    max_sims_anchor, _ = sim_map_anchor.topk(k=k_anchor, dim=-1, largest=True, sorted=True)
    max_sims_anchor = max_sims_anchor.squeeze(-1)  # [b*a, k_anchor]
    
    # 批次级别的对比
    sim_map_batch = sim_map.mean(dim=2)  # [b, a] - 对每个batch的anchor求平均
    k_batch = min(num_batch_negatives + 1, batchsize)
    max_sims_batch, _ = sim_map_batch.topk(k=k_batch, dim=-1, largest=True, sorted=True)  # [b, k_batch]
    
    # 构建混合logits
    new_logits_list = []
    for b in range(batchsize):
        # 锚点级别的正负样本
        anchor_pos = max_sims_anchor[b*num_anchors:(b+1)*num_anchors, 0:1]  # [a, 1]
        anchor_neg = max_sims_anchor[b*num_anchors:(b+1)*num_anchors, 1:]  # [a, k_anchor-1]
        
        # 批次级别的负样本
        batch_pos = max_sims_batch[b:b+1, 0:1]  # [1, 1]
        batch_neg = max_sims_batch[b:b+1, 1:]  # [1, k_batch-1]
        
        # 组合所有负样本
        all_negatives = torch.cat([anchor_neg.flatten(), batch_neg.flatten()], dim=0)  # [a*(k_anchor-1) + k_batch-1]
        
        # 构建logits
        batch_logits = torch.cat([anchor_pos, all_negatives.unsqueeze(0).expand(num_anchors, -1)], dim=1)
        new_logits_list.append(batch_logits)
    
    new_logits = torch.cat(new_logits_list, dim=0)  # [b*a, 1 + a*(k_anchor-1) + k_batch-1]
    
    # 目标标签
    target = torch.zeros(batchsize * num_anchors, dtype=torch.long, device=vis_emb.device)
    
    loss = nn.CrossEntropyLoss(reduction="mean")(new_logits, target)
    return loss


def getContrast_0816(vis_emb, lan_emb):
    sim_map = torch.einsum('avd, bqd -> baqv', vis_emb, lan_emb)
    batchsize = sim_map.shape[0]
    # 修改：获取前4个最大值
    max_sims, _ = sim_map.topk(k=4, dim=-1, largest=True, sorted=True)   # (b,a,q,4)
    max_sims = max_sims.squeeze(2) # 保证q为1，(b,a,q,4)->(b,a,4)

    # 正样本：相似度最高的
    max_sim_0 = max_sims[..., 0]   # 选sim_0为正样本
    # 负样本：相似度第二、第三、第四高的
    max_sim_1 = max_sims[..., 1]   # 第二大相似度
    max_sim_2 = max_sims[..., 2]   # 第三大相似度
    # max_sim_3 = max_sims[..., 3]   # 第四大相似度
    
    # Negative Anchor Augmentation
    # 过滤掉自己样本的负样本（对角线元素）
    mask = ~torch.eye(batchsize).bool().to(max_sim_1.device)
    max_sim_1_filtered = max_sim_1.masked_select(mask).contiguous().view(batchsize, batchsize-1)
    max_sim_2_filtered = max_sim_2.masked_select(mask).contiguous().view(batchsize, batchsize-1)
    # max_sim_3_filtered = max_sim_3.masked_select(mask).contiguous().view(batchsize, batchsize-1)
    
    # 连接正样本和所有负样本
    new_logits = torch.cat([max_sim_0, max_sim_1_filtered, max_sim_2_filtered], dim=1)

    # 目标：正样本在位置0
    target = torch.zeros(batchsize, device=vis_emb.device, dtype=torch.long)
    
    loss = nn.CrossEntropyLoss(reduction="mean")(new_logits, target)
    return loss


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