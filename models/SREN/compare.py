import torch
import os
import sys
from importlib import import_module


# 添加项目根目录到路径
# x = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
# print('x:', x)
# sys.path.append(x)

sys.path.append('/data2/lv/DViN')
import utils.config as config
# from utils import config

class ModelLoader:
    def __init__(self, __C):
        self.model_use = __C.MODEL
        model_moudle_path = 'models.' + self.model_use + '.net_bert'
        print(f" model_moudle_path:{model_moudle_path}")
        self.model_moudle = import_module(model_moudle_path)

    def Net(self, __arg1, __arg2, __arg3):
        return self.model_moudle.Net(__arg1, __arg2, __arg3)


def compare_model_structures(checkpoint_path, current_model):
    """
    比较检查点模型和当前模型的结构差异
    
    Args:
        checkpoint_path: 检查点文件路径
        current_model: 当前模型实例
    """
    print("=" * 60)
    print("模型结构比较")
    print("=" * 60)
    
    # 加载检查点
    checkpoint = torch.load(checkpoint_path, map_location='cpu')
    if 'state_dict' in checkpoint:
        checkpoint_state = checkpoint['state_dict']
    elif 'model_state_dict' in checkpoint:
        checkpoint_state = checkpoint['model_state_dict']
    else:
        checkpoint_state = checkpoint
    
    # 获取当前模型状态
    current_state = current_model.state_dict()
    
    print(f"检查点参数数量: {len(checkpoint_state)}")
    print(f"当前模型参数数量: {len(current_state)}")
    print()
    
    # 比较参数
    checkpoint_keys = set(checkpoint_state.keys())
    current_keys = set(current_state.keys())
    
    # 检查点独有的参数
    checkpoint_only = checkpoint_keys - current_keys
    if checkpoint_only:
        print("检查点独有的参数:")
        for key in sorted(checkpoint_only):
            print(f"  + {key}: {checkpoint_state[key].shape}")
        print()
    
    # 当前模型独有的参数
    current_only = current_keys - checkpoint_keys
    if current_only:
        print("当前模型独有的参数:")
        for key in sorted(current_only):
            print(f"  + {key}: {current_state[key].shape}")
        print()
    
    # 共同的参数
    common_keys = checkpoint_keys & current_keys
    print(f"共同参数数量: {len(common_keys)}")
    
    # 检查形状不匹配的参数
    shape_mismatch = []
    for key in common_keys:
        checkpoint_shape = checkpoint_state[key].shape
        current_shape = current_state[key].shape
        if checkpoint_shape != current_shape:
            shape_mismatch.append((key, checkpoint_shape, current_shape))
    
    if shape_mismatch:
        print("\n形状不匹配的参数:")
        for key, checkpoint_shape, current_shape in shape_mismatch:
            print(f"  {key}:")
            print(f"    检查点: {checkpoint_shape}")
            print(f"    当前模型: {current_shape}")
            print()
    
    return checkpoint_state, current_state


def analyze_model_parameters(checkpoint_path, current_model):
    """
    详细分析模型参数
    """
    print("=" * 60)
    print("详细参数分析")
    print("=" * 60)
    
    checkpoint_state, current_state = compare_model_structures(checkpoint_path, current_model)
    
    # 分析语言编码器参数
    print("语言编码器参数分析:")
    lang_encoder_params = {k: v for k, v in checkpoint_state.items() if 'lang_encoder' in k}
    
    for key, param in lang_encoder_params.items():
        print(f"  {key}: {param.shape}")
        if 'embedding' in key:
            print(f"    - 词汇表大小: {param.shape[0]}")
            print(f"    - 嵌入维度: {param.shape[1]}")
    print()
    
    # 分析视觉编码器参数
    print("视觉编码器参数分析:")
    visual_encoder_params = {k: v for k, v in checkpoint_state.items() if 'visual_encoder' in k}
    
    for key, param in visual_encoder_params.items():
        print(f"  {key}: {param.shape}")
    print()
    
    # 分析其他关键参数
    print("其他关键参数:")
    other_params = {k: v for k, v in checkpoint_state.items() 
                   if 'lang_encoder' not in k and 'visual_encoder' not in k}
    
    for key, param in list(other_params.items())[:10]:  # 只显示前10个
        print(f"  {key}: {param.shape}")
    print()


def quick_diagnosis(checkpoint_path, current_model):
    """
    快速诊断模型问题
    """
    print("🔍 快速诊断模型问题")
    print("=" * 40)
    
    try:
        checkpoint = torch.load(checkpoint_path, map_location='cpu')
        if 'state_dict' in checkpoint:
            checkpoint_state = checkpoint['state_dict']
        elif 'model_state_dict' in checkpoint:
            checkpoint_state = checkpoint['model_state_dict']
        else:
            checkpoint_state = checkpoint
        
        current_state = current_model.state_dict()
        
        # 检查关键参数
        key_params = [
            'lang_encoder.embedding.weight',
            'lang_encoder.lstm.weight_ih_l0',
            'visual_encoder.backbone.conv1.weight'
        ]
        
        for param in key_params:
            if param in checkpoint_state and param in current_state:
                checkpoint_shape = checkpoint_state[param].shape
                current_shape = current_state[param].shape
                
                if checkpoint_shape == current_shape:
                    print(f"✅ {param}: 形状匹配 {checkpoint_shape}")
                else:
                    print(f"❌ {param}: 形状不匹配")
                    print(f"   检查点: {checkpoint_shape}")
                    print(f"   当前模型: {current_shape}")
            else:
                if param in checkpoint_state:
                    print(f"⚠️  {param}: 检查点有，当前模型无")
                elif param in current_state:
                    print(f"⚠️  {param}: 当前模型有，检查点无")
                else:
                    print(f"❓ {param}: 两个模型都没有")
        
        print("\n📊 统计信息:")
        print(f"检查点参数总数: {len(checkpoint_state)}")
        print(f"当前模型参数总数: {len(current_state)}")
        
        # 检查词汇表大小
        if 'lang_encoder.embedding.weight' in checkpoint_state:
            vocab_size = checkpoint_state['lang_encoder.embedding.weight'].shape[0]
            print(f"检查点词汇表大小: {vocab_size}")
        
        if hasattr(current_model, 'lang_encoder') and hasattr(current_model.lang_encoder, 'embedding'):
            current_vocab_size = current_model.lang_encoder.embedding.num_embeddings
            print(f"当前模型词汇表大小: {current_vocab_size}")
            
    except Exception as e:
        print(f"❌ 诊断过程中出错: {e}")


def main():
    """主函数"""
    # 配置路径
    config_path = './config/refcocog.yaml'  # 根据你的配置文件修改
    checkpoint_path = '/data2/lv/DViN/logs/refcocog/19076/ckpt/det_best.pth'  # 根据你的检查点路径修改
    
    print("开始加载配置和模型...")
    
    try:
        # 加载配置
        __C = config.load_cfg_from_cfg_file(config_path)
        print(f"✅ 成功加载配置文件: {config_path}")
        
        # 创建数据集实例以获取必要参数
        from datasets.dataloader_cls import RefCOCODataSet
        train_set = RefCOCODataSet(__C, split='train')
        
        print(f"✅ 成功创建数据集实例")
        print(f"   - 词汇表大小: {train_set.token_size}")
        print(f"   - 预训练嵌入: {train_set.pretrained_emb is not None}")
        
        # 使用ModelLoader创建模型
        model_loader = ModelLoader(__C)
        current_model = model_loader.Net(
            __C,
            train_set.pretrained_emb,
            train_set.token_size
        )
        
        print(f"✅ 成功创建模型实例")
        print(f"   - 模型类型: {__C.MODEL}")
        print(f"   - 语言编码器: {__C.LANG_ENC}")
        
        # 打印模型参数统计
        total_params = sum([param.nelement() for param in current_model.parameters()])
        trainable_params = sum([param.nelement() for param in current_model.parameters() if param.requires_grad])
        print(f"   - 总参数数量: {total_params / 1e6:.2f}M")
        print(f"   - 可训练参数数量: {trainable_params / 1e6:.2f}M")
        
        print("\n" + "=" * 60)
        print("开始比较模型结构...")
        print("=" * 60)
        
        # 执行比较
        compare_model_structures(checkpoint_path, current_model)
        
        print("\n" + "=" * 60)
        print("开始详细参数分析...")
        print("=" * 60)
        
        analyze_model_parameters(checkpoint_path, current_model)
        
        print("\n" + "=" * 60)
        print("开始快速诊断...")
        print("=" * 60)
        
        quick_diagnosis(checkpoint_path, current_model)
        
    except Exception as e:
        print(f"❌ 程序执行出错: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()