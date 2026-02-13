from openai import OpenAI
import json
import time
from prompt import easy_prompt_v3
import os
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
import pdb
import logging
from datetime import datetime
import ast

os.environ['CUDA_VISIBLE_DEVICES'] = '1'
thread_local = threading.local()

def getLogger(name):
    logger = logging.getLogger(name)
    fileName = "qwen_0702.log"
    fh = logging.FileHandler(fileName, mode='w', encoding='utf-8')
    formatter = logging.Formatter('%(asctime)s %(name)s %(levelname)s %(message)s')
    logger.setLevel(logging.INFO)
    fh.setFormatter(formatter)
    logger.addHandler(fh)
    return logger
 

logger = getLogger("qwen_multhread")

def get_client():
    if not hasattr(thread_local, "client"):
        thread_local.client = OpenAI(
            api_key="sk-R2Q55K7gh4YbS3qoe85Jxbb92d3b7",
            base_url="https://thcp-nm.lenovomm.com/llm-mem-qwen-32b/v1")
        logger.debug(f"Created new API client for thread {threading.current_thread().name}")
    return thread_local.client


def get_prompt(dataset, dataset_name):
    texts = []
    text_origins = []
    # sentences = []

    start_time = time.time()
    for sample_idx, sample in enumerate(dataset):
        if sample_idx % 100 == 0:
            logger.info(f"Processing sample {sample_idx}/{len(dataset)} in {dataset_name}")

        for sent_idx, sent in enumerate(sample['refs']):
            formatted_txt = easy_prompt_v3.format(sent)
            texts.append(formatted_txt)
            # sentences.append(sent)
            text_origins.append((sample_idx, sent_idx))  # Record origin
    
    duration = time.time() - start_time
    logger.info(f"Batch preparation complete for {dataset_name}. Total texts: {len(texts)}, Time: {duration:.2f}s")
    return texts, text_origins


def get_batch_result(texts, max_workers=10, dataset_name=""):
    logger.info(f"Starting batch processing for {dataset_name} | Texts: {len(texts)} | Workers: {max_workers}")
    
    data_size = len(texts)
    global_result = [None] * data_size
    result_lock = threading.Lock()
    processed_count = 0
    st = time.time()

    ### 定义线程函数
    def worker(task_indices):
        nonlocal processed_count
        local_result = []
        client = get_client()
        thread_name = threading.current_thread().name

        for idx in task_indices:
            try:
                completion = client.chat.completions.create(
                    model = 'qwen2.5-32b-instruct',
                    messages=[
                        {
                            "role": "user",
                            "content": [
                                {"type": "text", "text": texts[idx]},
                            ],
                        }
                    ],
                    max_tokens=100
                )
                output = completion.choices[0].message.content.strip()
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
                    if processed_count % 100 == 0:
                        elapsed = time.time() - st
                        rate = processed_count / elapsed if elapsed > 0 else 0
                        logger.info(
                            f"[{dataset_name}] Processed: {processed_count}/{data_size} "
                            f"({processed_count/data_size*100:.1f}%) | "
                            f"Rate: {rate:.1f} texts/s"
                        )
   
            except Exception as e:
                print(f"Error processing text: {e}")
                local_result.append("")  # Append empty string if error occurs
                time.sleep(1)  # Add delay to avoid rate limiting
        
        st_idx = task_indices[0]
        with result_lock:
            for i, res in enumerate(local_result):
                global_result[st_idx + i] = res
        logger.debug(f"Thread {thread_name} completed {len(task_indices)} texts")

    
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
    success_count = sum(1 for r in global_result if r is not None and r != "")
    error_count = data_size - success_count
    
    logger.info(
        f"Batch processing complete for {dataset_name} | "
        f"Success: {success_count} | Errors: {error_count} | "
        f"Time: {duration:.2f}s | Avg: {data_size/duration:.2f} texts/s"
    )
    return global_result


if __name__ == "__main__":
    logger.info("====== BATCH PROCESSING STARTED ======")
    start_main = time.time()

    data_path = "/data2/lv/DViN/data/anns/refcoco_spatial.json"
    logger.info(f"Loading data from: {data_path}")

    with open(data_path, 'r', encoding='utf-8') as f:
        data = json.load(f)
    print("data loading ok")
    
    # train, val, testA, testB = data["train"], data["val"], data["testA"], data["testB"]
    # num_train, num_val, num_testA, num_testB = len(train), len(val), len(testA), len(testB)
    
    datasets = {
        "train": data.get("train", []),
        "val": data.get("val", []),
        "testA": data.get("testA", []),
        "testB": data.get("testB", [])
    }
    
    max_workers = 8
    output_data = {}

    for name, dataset in datasets.items():
        if not dataset:
            logger.warning(f"Skipping empty dataset: {name}")
            continue
            
        logger.info(f"====== PROCESSING {name.upper()} DATASET ======")

        # 准备数据
        texts, text_origins = get_prompt(dataset, name)
        
        # 处理批次
        results = get_batch_result(
            texts,
            max_workers=max_workers,
            dataset_name=name
        )
        
        # # 先将当前的results存储到某个文件里面，省的之后再报错

        # 整理结果
        processed_dataset = dataset.copy()
        for (sample_idx, sent_idx), result in zip(text_origins, results):
            if "spatial_outputs" not in processed_dataset[sample_idx]:
                processed_dataset[sample_idx]["spatial_outputs"] = [None] * len(processed_dataset[sample_idx]["refs"])
            processed_dataset[sample_idx]["spatial_outputs"][sent_idx] = result
        
        output_data[name] = processed_dataset
        logger.info(f"Completed processing for {name} dataset")


    spatial_path = "/data2/lv/DViN/data/anns/refcoco_spatial_0917.json"
    logger.info(f"Saving results to: {spatial_path}")

    try:
        with open(spatial_path, "w", encoding='utf-8') as f:
            json.dump(output_data, f, indent=2, ensure_ascii=False)
        logger.info("Results saved successfully")
    except Exception as e:
        logger.error(f"Failed to save results: {str(e)}")
    
    # 最终统计
    total_time = time.time() - start_main
    logger.info(f"====== PROCESSING COMPLETED ======")
    logger.info(f"Total time: {total_time/60:.2f} minutes")
    logger.info(f"Final output: {spatial_path}")


# nohup python qwen_multhread.py > 0729.log 2>&1 &
