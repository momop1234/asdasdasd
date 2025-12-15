
import time
import torch
import psutil
import os
from transformers import AutoTokenizer
from recpre.tokenizer import Tokenizer

def get_memory_usage():
    process = psutil.Process(os.getpid())
    return process.memory_info().rss / 1024 / 1024  # MB

def benchmark_tokenizer(tokenizer_name_or_path, sample_text, name, is_recpre=False):
    print(f"--- Benchmarking {name} ---")
    
    start_mem = get_memory_usage()
    
    start_load = time.time()
    if is_recpre:
        tokenizer = Tokenizer(tokenizer_name_or_path, broken_state_load_fallback=False)
        hf_tokenizer = tokenizer.processor
    else:
        tokenizer = AutoTokenizer.from_pretrained(tokenizer_name_or_path)
        hf_tokenizer = tokenizer
        
    end_load = time.time()
    
    end_mem = get_memory_usage()
    print(f"Load time: {end_load - start_load:.4f} s")
    print(f"Memory increase: {end_mem - start_mem:.2f} MB")
    
    # Repeat text to make it substantial
    text = sample_text * 100 
    
    start_enc = time.time()
    encoded = hf_tokenizer.encode(text)
    end_enc = time.time()
    
    num_tokens = len(encoded)
    chars = len(text)
    
    enc_time = end_enc - start_enc
    print(f"Encoding time: {enc_time:.4f} s")
    print(f"Tokens: {num_tokens}")
    print(f"Chars: {chars}")
    print(f"Throughput: {num_tokens / enc_time:.2f} tokens/s")
    print(f"Compression ratio: {chars / num_tokens:.2f} chars/token")
    
    # Decoding benchmark
    start_dec = time.time()
    decoded = hf_tokenizer.decode(encoded)
    end_dec = time.time()
    
    dec_time = end_dec - start_dec
    print(f"Decoding time: {dec_time:.4f} s")
    print(f"Throughput: {num_tokens / dec_time:.2f} tokens/s")

    return {
        "name": name,
        "vocab_size": hf_tokenizer.vocab_size,
        "tokens": num_tokens,
        "compression": chars / num_tokens,
        "enc_throughput": num_tokens / enc_time,
        "dec_throughput": num_tokens / dec_time
    }

def main():
    # Load sample text
    with open("/home/engine/project/README.md", "r") as f:
        sample_text = f.read()
    
    # H-Net Tokenizer (Huginn)
    hnet_results = benchmark_tokenizer("tomg-group-umd/huginn-0125", sample_text, "H-Net (Huginn)", is_recpre=True)
    
    print("\n")
    
    # Llama 2 Tokenizer (Reference)
    try:
        llama_results = benchmark_tokenizer("meta-llama/Llama-2-7b-hf", sample_text, "Llama-2", is_recpre=False)
    except Exception as e:
        print(f"Could not load Llama-2 tokenizer: {e}")
        # Fallback to GPT-2 if Llama-2 is not available/authorized
        print("Falling back to gpt2")
        llama_results = benchmark_tokenizer("gpt2", sample_text, "GPT-2", is_recpre=False)

    print("\n--- Comparison ---")
    print(f"{'Metric':<20} | {'H-Net':<15} | {'Reference':<15} | {'Diff (%)':<10}")
    print("-" * 65)
    
    metrics = ["vocab_size", "tokens", "compression", "enc_throughput", "dec_throughput"]
    for m in metrics:
        h_val = hnet_results[m]
        l_val = llama_results[m]
        if m == "tokens":
            # fewer tokens is better (usually implies better compression for same text)
            diff = (h_val - l_val) / l_val * 100
        elif m == "compression":
            # higher chars/token is better
            diff = (h_val - l_val) / l_val * 100
        else:
            diff = (h_val - l_val) / l_val * 100
            
        print(f"{m:<20} | {h_val:<15.2f} | {l_val:<15.2f} | {diff:<10.2f}")

    # Generate report file
    with open("/home/engine/project/tokenizer_performance_report.md", "w") as f:
        f.write("# Tokenizer Performance Report\n\n")
        f.write("## Integration Status\n")
        f.write("- Verified loading of `tomg-group-umd/huginn-0125`.\n")
        f.write("- Fixed `ImportError` in `recpre/utils.py`.\n")
        f.write("- Updated `recpre/settings.py` to point to correct tokenizer repo.\n\n")
        
        f.write("## Performance Comparison\n\n")
        f.write(f"Reference tokenizer: {llama_results['name']}\n\n")
        f.write(f"| Metric | H-Net | Reference | Diff (%) |\n")
        f.write("|---|---|---|---|\n")
        for m in metrics:
            h_val = hnet_results[m]
            l_val = llama_results[m]
            diff = (h_val - l_val) / l_val * 100
            f.write(f"| {m} | {h_val:.2f} | {l_val:.2f} | {diff:.2f} |\n")
            
        f.write("\n## Analysis\n")
        f.write(f"- Vocab Size: H-Net has {hnet_results['vocab_size']}, Reference has {llama_results['vocab_size']}.\n")
        f.write(f"- Compression: H-Net is {hnet_results['compression']:.2f} chars/token, Reference is {llama_results['compression']:.2f} chars/token.\n")
        if hnet_results['compression'] > llama_results['compression']:
             f.write("  - H-Net is more efficient in representing text (higher compression).\n")
        else:
             f.write("  - H-Net is less efficient in representing text.\n")
             
        f.write(f"- Speed: Encoding throughput H-Net {hnet_results['enc_throughput']:.2f} vs Reference {llama_results['enc_throughput']:.2f}.\n")

if __name__ == "__main__":
    main()
