# coding=utf-8

import torch
import torch.nn as nn
from transformers import BertModel, BertTokenizer, BertConfig
from models.network_blocks import SA, AttFlat
from utils.utils import make_mask
import pdb


class BERT_SA(nn.Module):
    def __init__(self, __C, pretrained_emb=None, token_size=None):
        super(BERT_SA, self).__init__()
        
        # BERT模型配置
        self.bert_model_name = getattr(__C, 'BERT_MODEL_NAME', 'bert-base-uncased')
        self.bert_hidden_size = getattr(__C, 'BERT_HIDDEN_SIZE', 768)
        self.hidden_size = __C.HIDDEN_SIZE
        self.bert_pth = "/data/lv/aaa_pretrainedmodel/bert-base-uncased"

        # 加载预训练的BERT模型
        try:
            # self.bert = BertModel.from_pretrained(self.bert_model_name)
            # print(f"Successfully loaded BERT model: {self.bert_model_name}")
            self.bert = BertModel.from_pretrained(self.bert_pth)
            print(f"Successfully loaded BERT model: {self.bert_pth}")
        except Exception as e:
            print(f"Failed to load BERT model: {self.bert_model_name}, using random initialization")
            config = BertConfig.from_pretrained(self.bert_model_name)
            self.bert = BertModel(config)
        
        # 冻结BERT参数（可选）
        if getattr(__C, 'BERT_FREEZE', True):
            self.frozen(self.bert)
            print("BERT parameters are frozen")
        
        # 投影层：将BERT的768维输出投影到目标维度
        self.projection = nn.Linear(self.bert_hidden_size, self.hidden_size)
        
        # 自注意力层
        self.sa_list = nn.ModuleList([SA(__C) for _ in range(__C.N_SA)])
        
        # 注意力扁平化层
        self.att_flat = AttFlat(__C)
        
        # Dropout层
        self.dropout = nn.Dropout(__C.DROPOUT_R)
        
        # Layer Normalization
        self.layer_norm = nn.LayerNorm(self.hidden_size)
        
    def frozen(self, module):
        """冻结模块参数"""
        if getattr(module, 'module', False):
            for child in module.module():
                for param in child.parameters():
                    param.requires_grad = False
        else:
            for param in module.parameters():
                param.requires_grad = False
    
    def forward(self, ques_ix):
        """
        Args:
            ques_ix: 输入的token ids，形状为 [batch_size, seq_len]
        Returns:
            dict: 包含语言特征的字典
        """
        # 创建注意力掩码
        attention_mask = (ques_ix != 0).long()  # 0是BERT的PAD token
        
        # 通过BERT模型
        with torch.no_grad() if getattr(self, 'bert_frozen', False) else torch.enable_grad():
            bert_outputs = self.bert(
                input_ids=ques_ix,
                attention_mask=attention_mask,
                return_dict=True
            )
        
        # 获取最后一层的隐藏状态
        lang_feat = bert_outputs.last_hidden_state  # [batch_size, seq_len, 768]
        
        # 投影到目标维度
        lang_feat = self.projection(lang_feat)  # [batch_size, seq_len, hidden_size]
        lang_feat = self.dropout(lang_feat)
        lang_feat = self.layer_norm(lang_feat)
        
        # 创建特征掩码（用于后续的自注意力层）
        lang_feat_mask = make_mask(lang_feat) # [B,1,1,L]
        
        # 通过自注意力层
        for sa in self.sa_list:
            lang_feat = sa(lang_feat, lang_feat_mask)
        
        # 注意力扁平化
        flat_lang_feat = self.att_flat(lang_feat, lang_feat_mask)
        
        return {
            'flat_lang_feat': flat_lang_feat,
            'lang_feat': lang_feat,
            'lang_feat_mask': lang_feat_mask
        }
        '''
        -> return {
        (Pdb) p flat_lang_feat.shape
        torch.Size([32, 512])
        (Pdb) p lang_feat.shape
        torch.Size([32, 15, 512])
        (Pdb) p lang_feat.mask
        *** AttributeError: 'Tensor' object has no attribute 'mask'
        (Pdb) p lang_feat_mask.shape
        torch.Size([32, 1, 1, 15])
        '''



# 更新backbone字典
backbone_dict = {
    'lstm': 'LSTM_SA',  # 保持向后兼容
    'bert': BERT_SA
}


def language_encoder(__C, pretrained_emb=None, token_size=None):
    """
    语言编码器工厂函数
    
    Args:
        __C: 配置对象
        pretrained_emb: 预训练嵌入（BERT模式下不使用）
        token_size: 词汇表大小（BERT模式下不使用）
    
    Returns:
        语言编码器实例
    """
    lang_enc_type = __C.LANG_ENC
    
    if lang_enc_type == 'lstm':
        # 导入原有的LSTM编码器
        from models.language_encoder import LSTM_SA
        return LSTM_SA(__C, pretrained_emb, token_size)
    elif lang_enc_type == 'bert':
        return BERT_SA(__C, pretrained_emb, token_size)
    else:
        raise ValueError(f"Unsupported language encoder type: {lang_enc_type}")


# 便捷的tokenizer类
class BERTTokenizer:
    """BERT tokenizer包装器"""
    
    def __init__(self, model_name='bert-base-uncased', max_length=15):
        self.bert_path = "/data/lv/aaa_pretrainedmodel/bert-base-uncased"
        # self.tokenizer = BertTokenizer.from_pretrained(model_name)
        self.tokenizer = BertTokenizer.from_pretrained(self.bert_path)
        self.max_length = max_length
        
        # 添加特殊token（如果需要）
        # special_tokens = {'additional_special_tokens': ['<obj>', '</obj>']}
        # self.tokenizer.add_special_tokens(special_tokens)
    
    def encode(self, text, add_special_tokens=False, max_length=None, padding='max_length', truncation=True):
        """编码文本为token ids"""
        if max_length is None:
            max_length = self.max_length
        
        return self.tokenizer.encode(
            text,
            add_special_tokens=add_special_tokens,
            max_length=max_length,
            padding=padding,
            truncation=truncation,
            return_tensors='pt'
        )
    
    def decode(self, token_ids, skip_special_tokens=True):
        """解码token ids为文本"""
        return self.tokenizer.decode(token_ids, skip_special_tokens=skip_special_tokens)
    
    def get_vocab_size(self):
        """获取词汇表大小"""
        return len(self.tokenizer) 