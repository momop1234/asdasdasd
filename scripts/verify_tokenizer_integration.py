
import os
from transformers import AutoTokenizer
from recpre.tokenizer import Tokenizer

def test_tokenizer_loading():
    print("Testing direct loading from HF (tomg-group-umd/huginn-0125)...")
    try:
        tokenizer = AutoTokenizer.from_pretrained("tomg-group-umd/huginn-0125")
        print("Successfully loaded tokenizer from HF.")
        print(f"Vocab size: {tokenizer.vocab_size}")
    except Exception as e:
        print(f"Failed to load from HF: {e}")

    print("\nTesting recpre.tokenizer.Tokenizer wrapper...")
    repo_id = "tomg-group-umd/huginn-0125"
    try:
        tokenizer_wrapper = Tokenizer(repo_id, broken_state_load_fallback=False)
        print("Successfully loaded via wrapper.")
        print(f"Wrapper vocab size: {tokenizer_wrapper.vocab_size}")
        
        text = "Hello world! This is a test of the h-net tokenizer."
        encoded = tokenizer_wrapper.encode(text)
        print(f"Encoded '{text}': {encoded}")
        decoded = tokenizer_wrapper.decode(encoded)
        print(f"Decoded: '{decoded}'")
        
    except Exception as e:
        print(f"Failed to load via wrapper: {e}")

if __name__ == "__main__":
    test_tokenizer_loading()
