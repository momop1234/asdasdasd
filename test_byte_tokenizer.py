#!/usr/bin/env python3
"""
Test script for ByteTokenizer to verify it works correctly.

Run this to verify the tokenizer replacement was successful.
"""

import torch
import sys
from pathlib import Path

# Add project to path
sys.path.insert(0, str(Path(__file__).parent))

# Import tokenizer directly to avoid other import issues
exec(open(Path(__file__).parent / "recpre" / "tokenizer.py").read())


def test_basic_properties():
    """Test basic tokenizer properties."""
    print("Testing basic properties...")
    tokenizer = Tokenizer()
    
    assert tokenizer.vocab_size == 256, f"Expected vocab_size=256, got {tokenizer.vocab_size}"
    assert len(tokenizer) == 256, f"Expected len=256, got {len(tokenizer)}"
    assert tokenizer.bos_id == 254, f"Expected bos_id=254, got {tokenizer.bos_id}"
    assert tokenizer.eos_id == 255, f"Expected eos_id=255, got {tokenizer.eos_id}"
    assert tokenizer.pad_id == 255, f"Expected pad_id=255, got {tokenizer.pad_id}"
    assert tokenizer.backend == "byte", f"Expected backend='byte', got {tokenizer.backend}"
    
    print("✅ Basic properties test passed")


def test_english_text():
    """Test encoding/decoding English text."""
    print("\nTesting English text...")
    tokenizer = Tokenizer()
    
    text = "Hello, world!"
    tokens = tokenizer.encode(text)
    decoded = tokenizer.decode(tokens)
    
    assert decoded == text, f"Encoding/decoding failed: {text} != {decoded}"
    assert tokens.dtype == torch.int, f"Expected dtype=torch.int, got {tokens.dtype}"
    assert tokens.ndim == 1, f"Expected 1D tensor, got {tokens.ndim}D"
    
    print(f"  Input: '{text}'")
    print(f"  Tokens: {tokens.tolist()}")
    print(f"  Decoded: '{decoded}'")
    print("✅ English text test passed")


def test_special_tokens():
    """Test BOS/EOS tokens."""
    print("\nTesting special tokens...")
    tokenizer = Tokenizer()
    
    text = "Test"
    
    # Test BOS
    tokens_bos = tokenizer.encode(text, bos=True)
    assert tokens_bos[0] == 254, f"Expected first token to be BOS (254), got {tokens_bos[0]}"
    
    # Test EOS
    tokens_eos = tokenizer.encode(text, eos=True)
    assert tokens_eos[-1] == 255, f"Expected last token to be EOS (255), got {tokens_eos[-1]}"
    
    # Test both
    tokens_both = tokenizer.encode(text, bos=True, eos=True)
    assert tokens_both[0] == 254, "Expected BOS at start"
    assert tokens_both[-1] == 255, "Expected EOS at end"
    
    # Test skip_special_tokens
    decoded = tokenizer.decode(tokens_both, skip_special_tokens=True)
    assert decoded == text, f"Skip special tokens failed: {text} != {decoded}"
    
    print(f"  Text: '{text}'")
    print(f"  With BOS: {tokens_bos.tolist()}")
    print(f"  With EOS: {tokens_eos.tolist()}")
    print(f"  With both: {tokens_both.tolist()}")
    print("✅ Special tokens test passed")


def test_multilingual():
    """Test multilingual text."""
    print("\nTesting multilingual text...")
    tokenizer = Tokenizer()
    
    test_cases = [
        ("Korean", "안녕하세요 세계"),
        ("Chinese", "你好世界"),
        ("Japanese", "こんにちは世界"),
        ("Arabic", "مرحبا بالعالم"),
        ("Russian", "Привет мир"),
        ("Emoji", "Hello 🌍 World 🚀"),
    ]
    
    for name, text in test_cases:
        tokens = tokenizer.encode(text)
        decoded = tokenizer.decode(tokens)
        assert decoded == text, f"{name} failed: {text} != {decoded}"
        print(f"  {name}: '{text}' -> {len(tokens)} tokens -> '{decoded}' ✓")
    
    print("✅ Multilingual test passed")


def test_edge_cases():
    """Test edge cases."""
    print("\nTesting edge cases...")
    tokenizer = Tokenizer()
    
    # Empty string
    tokens = tokenizer.encode("")
    decoded = tokenizer.decode(tokens)
    assert decoded == "", "Empty string failed"
    print("  Empty string: ✓")
    
    # Single character
    text = "a"
    tokens = tokenizer.encode(text)
    decoded = tokenizer.decode(tokens)
    assert decoded == text, "Single character failed"
    print("  Single character: ✓")
    
    # Newlines and special chars
    text = "Line1\nLine2\tTab\rCarriage"
    tokens = tokenizer.encode(text)
    decoded = tokenizer.decode(tokens)
    assert decoded == text, "Special characters failed"
    print("  Special characters: ✓")
    
    # Very long string
    text = "a" * 10000
    tokens = tokenizer.encode(text)
    decoded = tokenizer.decode(tokens)
    assert decoded == text, "Long string failed"
    assert len(tokens) == 10000, f"Expected 10000 tokens, got {len(tokens)}"
    print("  Long string (10k chars): ✓")
    
    print("✅ Edge cases test passed")


def test_device_placement():
    """Test device placement."""
    print("\nTesting device placement...")
    tokenizer = Tokenizer()
    
    text = "Hello"
    
    # CPU
    tokens_cpu = tokenizer.encode(text, device="cpu")
    assert tokens_cpu.device.type == "cpu", "CPU device failed"
    print("  CPU placement: ✓")
    
    # CUDA (if available)
    if torch.cuda.is_available():
        tokens_cuda = tokenizer.encode(text, device="cuda")
        assert tokens_cuda.device.type == "cuda", "CUDA device failed"
        print("  CUDA placement: ✓")
    else:
        print("  CUDA not available, skipping")
    
    print("✅ Device placement test passed")


def test_max_length():
    """Test max_length parameter."""
    print("\nTesting max_length...")
    tokenizer = Tokenizer()
    
    text = "Hello, world!"
    
    # No truncation
    tokens = tokenizer.encode(text, max_length=-1)
    full_length = len(tokens)
    
    # With truncation
    tokens_5 = tokenizer.encode(text, max_length=5)
    assert len(tokens_5) == 5, f"Expected 5 tokens, got {len(tokens_5)}"
    
    # Decode truncated
    decoded = tokenizer.decode(tokens_5)
    assert decoded == text[:5], f"Truncation decode failed"
    
    print(f"  Full length: {full_length} tokens")
    print(f"  Truncated to 5: {len(tokens_5)} tokens")
    print("✅ Max length test passed")


def test_state_dict():
    """Test serialization."""
    print("\nTesting serialization...")
    tokenizer1 = Tokenizer("/some/path")
    
    state = tokenizer1.state_dict()
    assert "dir" in state, "state_dict missing 'dir'"
    assert "backend" in state, "state_dict missing 'backend'"
    assert state["backend"] == "byte", f"Expected backend='byte', got {state['backend']}"
    
    tokenizer2 = Tokenizer()
    tokenizer2.load_state_dict(state)
    
    # Test they work the same
    text = "Test"
    tokens1 = tokenizer1.encode(text)
    tokens2 = tokenizer2.encode(text)
    assert torch.equal(tokens1, tokens2), "Loaded tokenizer differs"
    
    print("  state_dict: ✓")
    print("  load_state_dict: ✓")
    print("✅ Serialization test passed")


def main():
    """Run all tests."""
    print("=" * 80)
    print("ByteTokenizer Test Suite")
    print("=" * 80)
    
    try:
        test_basic_properties()
        test_english_text()
        test_special_tokens()
        test_multilingual()
        test_edge_cases()
        test_device_placement()
        test_max_length()
        test_state_dict()
        
        print("\n" + "=" * 80)
        print("✅ ALL TESTS PASSED!")
        print("=" * 80)
        print("\nThe ByteTokenizer is working correctly.")
        return 0
        
    except AssertionError as e:
        print("\n" + "=" * 80)
        print(f"❌ TEST FAILED: {e}")
        print("=" * 80)
        return 1
    except Exception as e:
        print("\n" + "=" * 80)
        print(f"❌ ERROR: {e}")
        print("=" * 80)
        import traceback
        traceback.print_exc()
        return 1


if __name__ == "__main__":
    sys.exit(main())
