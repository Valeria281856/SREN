"""
Spatial-Aware Visual Grounding Network (SAVGNet)
一个端到端学习空间关系的视觉定位网络

核心创新：
1. 可学习的空间关系编码器 (Learnable Spatial Relation Encoder)
2. 多层级空间注意力机制 (Multi-level Spatial Attention)
3. 对比学习的空间关系对齐 (Contrastive Spatial Alignment)
4. 自适应空间感知锚框选择 (Adaptive Spatial-aware Anchor Selection)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import math
from typing import Dict, List, Tuple, Optional

class SpatialRelationEncoder(nn.Module):
    """
    可学习的空间关系编码器
    将文本中的空间描述编码为连续的空间表示
    """
    def __init__(self, text_dim=512, spatial_dim=256, num_relations=9):
        super().__init__()
        self.text_dim = text_dim
        self.spatial_dim = spatial_dim
        self.num_relations = num_relations
        
        # 空间关系词汇表嵌入
        self.spatial_vocab_embedding = nn.Embedding(num_relations, spatial_dim)
        
        # 文本到空间关系的注意力机制
        self.text_to_spatial_attn = nn.MultiheadAttention(
            embed_dim=spatial_dim, 
            num_heads=8, 
            dropout=0.1,
            batch_first=True
        )
        
        # 空间关系融合网络
        self.spatial_fusion = nn.Sequential(
            nn.Linear(text_dim + spatial_dim, spatial_dim),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(spatial_dim, spatial_dim),
            nn.LayerNorm(spatial_dim)
        )
        
        # 序数编码器 (处理"第二个"等序数信息)
        self.ordinal_encoder = nn.Sequential(
            nn.Linear(spatial_dim, spatial_dim // 2),
            nn.ReLU(),
            nn.Linear(spatial_dim // 2, spatial_dim)
        )
        
    def forward(self, text_features, spatial_tokens=None):
        """
        Args:
            text_features: [B, seq_len, text_dim] 文本特征
            spatial_tokens: [B, num_spatial] 空间关系token索引 (可选)
        
        Returns:
            spatial_encoding: [B, spatial_dim] 空间关系编码
            attention_weights: [B, seq_len] 注意力权重
        """
        batch_size, seq_len, _ = text_features.shape
        
        if spatial_tokens is not None:
            # 使用提供的空间token
            spatial_embeddings = self.spatial_vocab_embedding(spatial_tokens)  # [B, num_spatial, spatial_dim]
        else:
            # 学习从文本中提取空间关系
            # 创建可学习的空间查询
            spatial_queries = self.spatial_vocab_embedding.weight.unsqueeze(0).expand(batch_size, -1, -1)  # [B, num_relations, spatial_dim]
            
            # 使用注意力机制从文本中提取空间信息
            spatial_context, attention_weights = self.text_to_spatial_attn(
                query=spatial_queries,
                key=text_features,
                value=text_features
            )  # [B, num_relations, spatial_dim], [B, num_relations, seq_len]
            
            # 聚合空间信息
            spatial_embeddings = spatial_context.mean(dim=1, keepdim=True)  # [B, 1, spatial_dim]
            attention_weights = attention_weights.mean(dim=1)  # [B, seq_len]
        
        # 融合文本和空间信息
        text_pooled = text_features.mean(dim=1)  # [B, text_dim]
        spatial_pooled = spatial_embeddings.mean(dim=1)  # [B, spatial_dim]
        
        fused_features = torch.cat([text_pooled, spatial_pooled], dim=-1)  # [B, text_dim + spatial_dim]
        spatial_encoding = self.spatial_fusion(fused_features)  # [B, spatial_dim]
        
        return spatial_encoding, attention_weights if spatial_tokens is None else None


class SpatialAwareAttention(nn.Module):
    """
    空间感知注意力机制
    根据空间关系动态调整对不同区域的注意力
    """
    def __init__(self, visual_dim=1024, spatial_dim=256, num_heads=8):
        super().__init__()
        self.visual_dim = visual_dim
        self.spatial_dim = spatial_dim
        self.num_heads = num_heads
        
        # 位置编码生成器
        self.position_encoder = PositionalEncoder2D(visual_dim)
        
        # 空间条件的多头注意力
        self.spatial_conditioned_attn = nn.MultiheadAttention(
            embed_dim=visual_dim,
            num_heads=num_heads,
            dropout=0.1,
            batch_first=True
        )
        
        # 空间门控机制
        self.spatial_gate = nn.Sequential(
            nn.Linear(spatial_dim + visual_dim, visual_dim),
            nn.Sigmoid()
        )
        
        # 输出投影
        self.output_proj = nn.Linear(visual_dim, visual_dim)
        
    def forward(self, visual_features, spatial_encoding, grid_size):
        """
        Args:
            visual_features: [B, H*W, visual_dim] 视觉特征
            spatial_encoding: [B, spatial_dim] 空间关系编码
            grid_size: int, 网格大小 (H=W=grid_size)
        
        Returns:
            attended_features: [B, H*W, visual_dim] 空间感知的视觉特征
            attention_map: [B, H*W] 注意力图
        """
        batch_size, num_patches, _ = visual_features.shape
        
        # 添加位置编码
        visual_with_pos = self.position_encoder(visual_features, grid_size)  # [B, H*W, visual_dim]
        
        # 生成空间条件的查询
        spatial_query = spatial_encoding.unsqueeze(1).expand(-1, num_patches, -1)  # [B, H*W, spatial_dim]
        spatial_visual_query = torch.cat([visual_with_pos, spatial_query], dim=-1)  # [B, H*W, visual_dim + spatial_dim]
        
        # 空间门控
        spatial_gates = self.spatial_gate(spatial_visual_query)  # [B, H*W, visual_dim]
        gated_visual = visual_with_pos * spatial_gates  # [B, H*W, visual_dim]
        
        # 空间条件注意力
        attended_features, attention_weights = self.spatial_conditioned_attn(
            query=gated_visual,
            key=visual_with_pos,
            value=visual_with_pos
        )  # [B, H*W, visual_dim], [B, H*W, H*W]
        
        # 获取注意力图 (对每个位置的注意力权重求和)
        attention_map = attention_weights.sum(dim=-1)  # [B, H*W]
        
        # 输出投影
        output_features = self.output_proj(attended_features)  # [B, H*W, visual_dim]
        
        return output_features, attention_map


class PositionalEncoder2D(nn.Module):
    """2D位置编码器"""
    def __init__(self, d_model):
        super().__init__()
        self.d_model = d_model
        
    def forward(self, features, grid_size):
        """
        Args:
            features: [B, H*W, d_model]
            grid_size: int
        """
        batch_size, num_patches, _ = features.shape
        device = features.device
        
        # 生成2D位置编码
        pe = torch.zeros(num_patches, self.d_model, device=device)
        
        # 计算位置
        positions = torch.arange(num_patches, device=device).float()
        y_pos = (positions // grid_size) / grid_size  # 归一化的y坐标
        x_pos = (positions % grid_size) / grid_size   # 归一化的x坐标
        
        # 正弦位置编码
        div_term = torch.exp(torch.arange(0, self.d_model, 2, device=device).float() * 
                           -(math.log(10000.0) / self.d_model))
        
        pe[:, 0::4] = torch.sin(x_pos.unsqueeze(1) * div_term[::2])
        pe[:, 1::4] = torch.cos(x_pos.unsqueeze(1) * div_term[::2])
        pe[:, 2::4] = torch.sin(y_pos.unsqueeze(1) * div_term[::2])
        pe[:, 3::4] = torch.cos(y_pos.unsqueeze(1) * div_term[::2])
        
        # 扩展到batch维度
        pe = pe.unsqueeze(0).expand(batch_size, -1, -1)
        
        return features + pe


class ContrastiveSpatialAlignment(nn.Module):
    """
    对比学习的空间关系对齐
    学习正确的空间关系表示
    """
    def __init__(self, visual_dim=1024, spatial_dim=256, temperature=0.07):
        super().__init__()
        self.temperature = temperature
        
        # 视觉和空间特征的投影层
        self.visual_proj = nn.Sequential(
            nn.Linear(visual_dim, spatial_dim),
            nn.ReLU(),
            nn.Linear(spatial_dim, spatial_dim),
            nn.LayerNorm(spatial_dim)
        )
        
        self.spatial_proj = nn.Sequential(
            nn.Linear(spatial_dim, spatial_dim),
            nn.ReLU(),
            nn.Linear(spatial_dim, spatial_dim),
            nn.LayerNorm(spatial_dim)
        )
        
    def forward(self, visual_features, spatial_features, positive_pairs=None):
        """
        Args:
            visual_features: [B, visual_dim] 视觉特征
            spatial_features: [B, spatial_dim] 空间特征
            positive_pairs: [B] 正样本对索引 (可选)
        
        Returns:
            contrastive_loss: 对比损失
            similarity_matrix: [B, B] 相似度矩阵
        """
        # 特征投影和归一化
        visual_proj = F.normalize(self.visual_proj(visual_features), dim=-1)  # [B, spatial_dim]
        spatial_proj = F.normalize(self.spatial_proj(spatial_features), dim=-1)  # [B, spatial_dim]
        
        # 计算相似度矩阵
        similarity_matrix = torch.matmul(visual_proj, spatial_proj.T) / self.temperature  # [B, B]
        
        # 生成标签
        if positive_pairs is not None:
            labels = positive_pairs
        else:
            labels = torch.arange(visual_features.size(0), device=visual_features.device)
        
        # 对比损失 (InfoNCE)
        contrastive_loss = F.cross_entropy(similarity_matrix, labels)
        
        return contrastive_loss, similarity_matrix


class AdaptiveSpatialAnchorSelector(nn.Module):
    """
    自适应空间感知锚框选择器
    基于学习的空间表示选择最相关的锚框
    """
    def __init__(self, visual_dim=1024, spatial_dim=256, num_anchors=17):
        super().__init__()
        self.num_anchors = num_anchors
        
        # 锚框重要性评分网络
        self.anchor_scorer = nn.Sequential(
            nn.Linear(visual_dim + spatial_dim, 512),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(512, 256),
            nn.ReLU(),
            nn.Linear(256, 1)
        )
        
        # 空间一致性约束
        self.spatial_consistency = SpatialConsistencyLoss()
        
    def forward(self, visual_features, spatial_encoding, anchor_boxes=None):
        """
        Args:
            visual_features: [B, H*W, visual_dim] 视觉特征
            spatial_encoding: [B, spatial_dim] 空间编码
            anchor_boxes: [B, H*W, num_anchors_per_grid, 5] 锚框信息 (可选)
        
        Returns:
            selected_indices: [B, num_anchors] 选择的锚框索引
            selection_scores: [B, H*W] 选择分数
            spatial_loss: 空间一致性损失
        """
        batch_size, num_grids, _ = visual_features.shape
        
        # 扩展空间编码到每个网格
        spatial_expanded = spatial_encoding.unsqueeze(1).expand(-1, num_grids, -1)  # [B, H*W, spatial_dim]
        
        # 融合视觉和空间特征
        fused_features = torch.cat([visual_features, spatial_expanded], dim=-1)  # [B, H*W, visual_dim + spatial_dim]
        
        # 计算每个网格的重要性分数
        selection_scores = self.anchor_scorer(fused_features).squeeze(-1)  # [B, H*W]
        
        # 选择top-k网格
        _, selected_indices = torch.topk(selection_scores, k=self.num_anchors, dim=-1)  # [B, num_anchors]
        
        # 计算空间一致性损失
        spatial_loss = self.spatial_consistency(selection_scores, spatial_encoding) if self.training else torch.tensor(0.0)
        
        return selected_indices, selection_scores, spatial_loss


class SpatialConsistencyLoss(nn.Module):
    """空间一致性损失"""
    def __init__(self):
        super().__init__()
        
    def forward(self, selection_scores, spatial_encoding):
        """
        确保选择的区域在空间上是一致的
        """
        # 这里可以实现各种空间一致性约束
        # 例如：相邻区域的分数应该相似，或者符合空间关系的区域应该有更高分数
        return torch.tensor(0.0, device=selection_scores.device)  # 占位符


class SAVGNet(nn.Module):
    """
    Spatial-Aware Visual Grounding Network
    主网络架构
    """
    def __init__(self, config):
        super().__init__()
        
        # 基础组件 (复用原有的visual_encoder, language_encoder等)
        self.visual_encoder = None  # 从原网络继承
        self.language_encoder = None  # 从原网络继承
        
        # 新增的空间感知组件
        self.spatial_relation_encoder = SpatialRelationEncoder(
            text_dim=config.HIDDEN_SIZE,
            spatial_dim=256
        )
        
        self.spatial_aware_attention = SpatialAwareAttention(
            visual_dim=1024,
            spatial_dim=256
        )
        
        self.contrastive_spatial_alignment = ContrastiveSpatialAlignment(
            visual_dim=1024,
            spatial_dim=256
        )
        
        self.adaptive_anchor_selector = AdaptiveSpatialAnchorSelector(
            visual_dim=1024,
            spatial_dim=256,
            num_anchors=config.SELECT_NUM
        )
        
    def forward(self, images, text, spatial_annotations=None):
        """
        Args:
            images: [B, 3, H, W] 输入图像
            text: [B, seq_len] 文本token
            spatial_annotations: [B, ...] 空间标注 (训练时使用)
        
        Returns:
            predictions: 预测结果
            losses: 各种损失
        """
        # 1. 基础特征提取
        visual_features = self.visual_encoder(images)  # [B, H*W, visual_dim]
        text_features = self.language_encoder(text)    # [B, seq_len, text_dim]
        
        # 2. 空间关系编码
        spatial_encoding, spatial_attention = self.spatial_relation_encoder(text_features)
        
        # 3. 空间感知注意力
        attended_visual, attention_map = self.spatial_aware_attention(
            visual_features, spatial_encoding, grid_size=int(math.sqrt(visual_features.size(1)))
        )
        
        # 4. 对比学习空间对齐
        visual_pooled = attended_visual.mean(dim=1)  # [B, visual_dim]
        contrastive_loss, similarity_matrix = self.contrastive_spatial_alignment(
            visual_pooled, spatial_encoding
        )
        
        # 5. 自适应锚框选择
        selected_indices, selection_scores, spatial_loss = self.adaptive_anchor_selector(
            attended_visual, spatial_encoding
        )
        
        # 6. 最终预测 (使用选择的锚框)
        # ... 后续的预测逻辑
        
        losses = {
            'contrastive_loss': contrastive_loss,
            'spatial_loss': spatial_loss,
        }
        
        return selected_indices, losses 