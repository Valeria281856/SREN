import requests
from prompt import easy_prompt_v3
import ast
import json
import time
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
import logging

# 配置日志
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# API配置
url = "https://openai.qiniu.com/v1/chat/completions"
headers = {
    "Authorization": "sk-6fe3707a71173e3f6cf313bb843ff1b06963ce85fb062b325bbd409dc10a1059",
    "Content-Type": "application/json"
}


def get_batch_result(texts, max_workers=5, dataset_name=""):
    """批量处理文本"""
    logger.info(f"Starting batch processing for {dataset_name} | Texts: {len(texts)} | Workers: {max_workers}")
    data_size = len(texts)
    global_result = [None] * data_size
    result_lock = threading.Lock()
    processed_count = 0
    st = time.time()

    def worker(task_indices):
        nonlocal processed_count
        local_result = []
        
        for idx in task_indices:
            try:
                payload = {
                    "stream": False,
                    "model": "deepseek-v3",
                    "messages": [
                        {
                            "role": "user",
                            "content": texts[idx]
                        }
                    ]
                }
                response = requests.post(url, json=payload, headers=headers)
                response.raise_for_status()
                response_data = response.json()
                
                output = response_data['choices'][0]['message']['content'].strip()
                
                try:
                    # 尝试解析为Python对象
                    parsed_output = ast.literal_eval(output)
                    result = parsed_output
                except (ValueError, SyntaxError):
                    # 如果解析失败，检查是否为null
                    if output.lower().strip() == "null":
                        result = None
                    else:
                        result = output
                
                local_result.append(result)

                # 进度日志
                with result_lock:
                    processed_count += 1
                    if processed_count % 10 == 0:
                        elapsed = time.time() - st
                        rate = processed_count / elapsed if elapsed > 0 else 0
                        logger.info(
                            f"[{dataset_name}] Processed: {processed_count}/{data_size} "
                            f"({processed_count/data_size*100:.1f}%) | "
                            f"Rate: {rate:.1f} texts/s"
                        )
   
            except Exception as e:
                logger.error(f"Error processing text {idx}: {e}")
                local_result.append(None)
                time.sleep(1)  # 避免频率限制
        
        # 将结果写入全局结果
        st_idx = task_indices[0]
        with result_lock:
            for i, res in enumerate(local_result):
                global_result[st_idx + i] = res
        logger.debug(f"Thread completed {len(task_indices)} texts")

    # 分割任务
    indices = list(range(data_size))
    chunk_size = (data_size + max_workers - 1) // max_workers
    futures = []

    logger.info(f"Splitting data into {max_workers} chunks (~{chunk_size} texts each)")

    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        for i in range(0, data_size, chunk_size):
            chunk = indices[i:i+chunk_size]
            logger.debug(f"Submitting chunk [{i}:{i+len(chunk)}]")
            futures.append(executor.submit(worker, chunk))

        for i, future in enumerate(as_completed(futures)):
            try:
                future.result()
                logger.debug(f"Chunk {i+1}/{len(futures)} completed")
            except Exception as e:
                logger.error(f"Chunk {i+1} execution failed: {str(e)}")

    duration = time.time() - st
    success_count = sum(1 for r in global_result if r is not None)
    error_count = data_size - success_count
    
    logger.info(
        f"Batch processing complete for {dataset_name} | "
        f"Success: {success_count} | Errors: {error_count} | "
        f"Time: {duration:.2f}s | Avg: {data_size/duration:.2f} texts/s"
    )
    return global_result


def process_dataset(dataset, dataset_name="test"):
    """处理数据集"""
    texts = []
    # 准备文本
    for sample in dataset:
        for sent in sample['refs']:
            formatted_txt = easy_prompt_v3.format(sent)
            texts.append(formatted_txt)
    # 批量处理
    results = get_batch_result(texts, max_workers=5, dataset_name=dataset_name)
    
    return results


if __name__ == "__main__":
    logger.info("====== BATCH PROCESSING STARTED ======")
    start_main = time.time()

    data_path = "/data2/lv/DViN/data/anns/refcoco_spatial.json"
    logger.info(f"Loading data from: {data_path}")

    with open(data_path, 'r', encoding='utf-8') as f:
        data = json.load(f)
    print("data loading ok")

    datasets = {
        "train": data.get("train", []),
        "val": data.get("val", []),
        "testA": data.get("testA", []),
        "testB": data.get("testB", [])}
    
    output_data = {}  # 存储处理后的数据
    
    for name, dataset in datasets.items():
        if not dataset:
            logger.warning(f"Skipping empty dataset: {name}")
            continue
        
        logger.info(f"====== PROCESSING {name.upper()} DATASET ======")
        processed_dataset = process_dataset(dataset, name)  # 获取更新后的dataset
        output_data[name] = processed_dataset
        logger.info(f"Completed processing for {name} dataset")

    # 保存结果
    spatial_path = "/data2/lv/DViN/data/anns/refcoco_spatial_0917.json"
    logger.info(f"Saving results to: {spatial_path}")
    
    try:
        with open(spatial_path, "w", encoding='utf-8') as f:
            json.dump(output_data, f, indent=2, ensure_ascii=False)
        logger.info("Results saved successfully")
    except Exception as e:
        logger.error(f"Failed to save results: {str(e)}")
    
    total_time = time.time() - start_main
    logger.info(f"====== PROCESSING COMPLETED ======")
    logger.info(f"Total time: {total_time/60:.2f} minutes")