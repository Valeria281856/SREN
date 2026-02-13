import json
import logging
from typing import List, Dict, Any

# 配置日志
logging.basicConfig(level=logging.INFO, filename="merge.log")
logger = logging.getLogger(__name__)

def merge_spatial_data_precise():
    """精确合并spatial数据，确保refs和spatial_outputs按顺序匹配"""
    
    # 文件路径
    original_file = "/data2/lv/DViN/data/anns/refcoco_spatial.json"
    new_file = "/data2/lv/DViN/data/anns/refcoco_spatial_0917.json"
    output_file = "/data2/lv/DViN/data/anns/refcoco_spatial_merge.json"
    
    logger.info("开始精确合并spatial数据...")
    
    try:
        # 1. 加载原始数据
        logger.info(f"加载原始数据: {original_file}")
        with open(original_file, 'r', encoding='utf-8') as f:
            original_data = json.load(f)
        
        # 2. 加载新数据
        logger.info(f"加载新数据: {new_file}")
        with open(new_file, 'r', encoding='utf-8') as f:
            new_data = json.load(f)
        
        # 4. 精确合并数据
        logger.info("开始精确合并数据...")
        merged_data = {}
        
        for dataset_name in ['train', 'val', 'testA', 'testB']:
            if dataset_name not in original_data:
                logger.warning(f"原始数据中缺少 {dataset_name} 数据集")
                continue
                
            logger.info(f"处理 {dataset_name} 数据集...")
            
            original_samples = original_data[dataset_name]
            new_samples = new_data.get(dataset_name, [])
            
            cur_len = 0
            for item in original_samples:
                spatial_outputs = []
                for ref in item['refs']:
                    spatial_outputs.append(new_samples[cur_len])
                    cur_len += 1
                item['spatial_outputs'] = spatial_outputs
            merged_data[dataset_name] = original_samples

                
        # 5. 保存合并后的数据
        logger.info(f"保存合并后的数据到: {output_file}")
        with open(output_file, 'w', encoding='utf-8') as f:
            json.dump(merged_data, f, indent=2, ensure_ascii=False)
        
        # 6. 详细统计
        logger.info("=== 合并完成统计 ===")
        total_samples = 0
        total_spatial_outputs = 0
        total_non_null_outputs = 0
        
        for dataset_name in ['train', 'val', 'testA', 'testB']:
            if dataset_name in merged_data:
                samples = merged_data[dataset_name]
                sample_count = len(samples)
                spatial_count = 0
                non_null_count = 0
                
                for sample in samples:
                    if 'spatial_outputs' in sample:
                        spatial_outputs = sample['spatial_outputs']
                        spatial_count += len(spatial_outputs)
                        non_null_count += sum(1 for x in spatial_outputs if x is not None)
                
                total_samples += sample_count
                total_spatial_outputs += spatial_count
                total_non_null_outputs += non_null_count
                
                logger.info(f"{dataset_name}: {sample_count} 样本, {spatial_count} spatial_outputs, "
                           f"{non_null_count} 非null输出 ({non_null_count/spatial_count*100:.1f}%)")
        
        logger.info(f"总计: {total_samples} 样本, {total_spatial_outputs} spatial_outputs, "
                   f"{total_non_null_outputs} 非null输出 ({total_non_null_outputs/total_spatial_outputs*100:.1f}%)")
        
        logger.info("精确合并完成！")
        
    except Exception as e:
        logger.error(f"合并过程中出现错误: {str(e)}")
        raise

def validate_data_structure(sample: Dict[str, Any]) -> bool:
    """验证样本数据结构是否正确"""
    required_fields = ['iid', 'refs', 'spatial_outputs']
    
    for field in required_fields:
        if field not in sample:
            logger.error(f"缺少必需字段: {field}")
            return False
    
    refs = sample['refs']
    spatial_outputs = sample['spatial_outputs']
    
    if len(refs) != len(spatial_outputs):
        logger.error(f"refs和spatial_outputs数量不匹配: {len(refs)} vs {len(spatial_outputs)}")
        return False
    
    return True

if __name__ == "__main__":
    merge_spatial_data_precise()