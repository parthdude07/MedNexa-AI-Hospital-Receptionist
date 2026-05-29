import time
import argparse
from llama_cpp import Llama
from huggingface_hub import hf_hub_download
import os

def download_model(repo_id, filename):
    print(f"Downloading {filename} from {repo_id}...")
    # This will use the cached version if already downloaded
    model_path = hf_hub_download(repo_id=repo_id, filename=filename)
    print(f"Model ready at: {model_path}")
    return model_path

def run_benchmark(model_path, prompt, n_predict=100):
    print(f"\n--- Loading Model ---")
    start_load = time.time()
    
    # Initialize the model
    # We use all available CPU cores for evaluation
    llm = Llama(
        model_path=model_path,
        n_ctx=2048,
        n_threads=os.cpu_count(),
        verbose=False # Set to True if you want to see llama.cpp debug output
    )
    load_time = time.time() - start_load
    print(f"Model loaded in {load_time:.2f} seconds.")

    print(f"\n--- Starting Benchmark ---")
    print(f"System Context & Prompt:\n{prompt.strip()}")
    
    start_eval = time.time()
    
    # We stream the output to accurately capture the Time To First Token (TTFT)
    stream = llm(
        prompt,
        max_tokens=n_predict,
        stream=True,
        stop=["<|eot_id|>", "<|im_end|>"]
    )
    
    first_token_time = None
    token_count = 0
    
    print("\n--- LLM Response ---")
    for chunk in stream:
        if first_token_time is None:
            first_token_time = time.time()
            ttft = first_token_time - start_eval
            print(f"\n[TTFT: {ttft:.3f}s] ", end="", flush=True)
            
        text = chunk['choices'][0]['text']
        print(text, end="", flush=True)
        token_count += 1
        
    end_eval = time.time()
    print("\n--------------------")
    
    # Calculate Metrics
    total_generation_time = end_eval - first_token_time
    tps = token_count / total_generation_time if total_generation_time > 0 else 0
    
    print("\n=== Benchmark Results ===")
    print(f"Total Tokens Generated : {token_count}")
    print(f"Time to First Token    : {ttft:.3f} seconds (Goal: < 1.0s)")
    print(f"Tokens per Second (TPS): {tps:.2f} tokens/s (Goal: > 15-20 t/s)")
    print(f"Total Inference Time   : {end_eval - start_eval:.3f} seconds")
    print("=========================\n")
    
    return ttft, tps

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="MedNexa CPU LLM Benchmark (Phase 1)")
    parser.add_argument("--model", type=str, choices=["llama", "qwen"], default="llama",
                        help="Choose model to benchmark: 'llama' (Llama-3.2-1B) or 'qwen' (Qwen-2.5-1.5B)")
    args = parser.parse_args()

    # Define model configurations (We use Q4_K_M as it offers the best balance of speed and memory footprint for edge devices)
    models = {
        "llama": {
            "repo_id": "bartowski/Llama-3.2-1B-Instruct-GGUF",
            "filename": "Llama-3.2-1B-Instruct-Q4_K_M.gguf",
            "prompt": "<|start_header_id|>system<|end_header_id|>\n\nYou are a helpful hospital AI receptionist. Keep your answers brief and concise.<|eot_id|><|start_header_id|>user<|end_header_id|>\n\nHi, I would like to know the OPD timings for Dr. Sharma, the cardiologist.<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\n"
        },
        "qwen": {
            "repo_id": "Qwen/Qwen2.5-1.5B-Instruct-GGUF",
            "filename": "qwen2.5-1.5b-instruct-q4_k_m.gguf",
            "prompt": "<|im_start|>system\nYou are a helpful hospital AI receptionist. Keep your answers brief and concise.<|im_end|>\n<|im_start|>user\nHi, I would like to know the OPD timings for Dr. Sharma, the cardiologist.<|im_end|>\n<|im_start|>assistant\n"
        }
    }
    
    selected_model = models[args.model]
    
    print(f"=== MedNexa LLM Edge Benchmark ===")
    print(f"Targeting: {args.model.capitalize()} class SLM (Q4_K_M Quantization GGUF)")
    
    # Download or fetch cached model
    model_path = download_model(selected_model["repo_id"], selected_model["filename"])
    
    # Run the benchmark
    run_benchmark(model_path, selected_model["prompt"], n_predict=50)
