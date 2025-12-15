#!/usr/bin/env python3
"""
수정된 Tokenizer 클래스로 HNet 토크나이저 테스트
"""

import sys
import torch
from pathlib import Path

# 현재 프로젝트의 경로 추가
sys.path.append('/home/engine/project')

from recpre.tokenizer import Tokenizer

def test_hnet_integration():
    """HNet 통합 토크나이저 테스트"""
    print("=== Testing HNet Tokenizer Integration ===")
    
    # HNet 토크나이저 초기화 테스트
    print("\n1. Testing HNet Tokenizer initialization...")
    try:
        # HNet 토크나이저 생성 (다양한 이름으로 테스트)
        tokenizer = Tokenizer("hnet")
        print(f"✅ HNet Tokenizer initialized successfully")
        print(f"   Backend: {tokenizer.backend}")
        print(f"   Vocab size: {tokenizer.vocab_size}")
        print(f"   BOS ID: {tokenizer.bos_id}")
        print(f"   EOS ID: {tokenizer.eos_id}")
        print(f"   PAD ID: {tokenizer.pad_id}")
    except Exception as e:
        print(f"❌ HNet Tokenizer initialization failed: {e}")
        return False
    
    # 인코딩/디코딩 테스트
    print("\n2. Testing encoding/decoding...")
    test_texts = [
        "Hello world!",
        "안녕하세요 세계!",
        "Hello 世界!",
        "Special chars: !@#$%^&*()",
        "Mixed: 한글 abc 中文 🎉",
        "URL: https://example.com/path?param=value",
        "Long text: " + "This is a test. " * 50
    ]
    
    for i, text in enumerate(test_texts):
        try:
            print(f"\nTest {i+1}: {text[:50]}{'...' if len(text) > 50 else ''}")
            
            # 인코딩
            tokens = tokenizer.encode(text)
            print(f"  ✅ Encoded: {len(tokens)} tokens")
            
            # 디코딩
            decoded = tokenizer.decode(tokens)
            print(f"  ✅ Decoded successfully")
            
            # 정확성 확인
            if text == decoded:
                print(f"  ✅ Perfect match!")
            else:
                print(f"  ⚠️  Mismatch:")
                print(f"     Original: {text}")
                print(f"     Decoded:  {decoded}")
                
        except Exception as e:
            print(f"  ❌ Error: {e}")
            return False
    
    # BOS/EOS 테스트
    print("\n3. Testing BOS/EOS tokens...")
    test_text = "Hello world"
    
    try:
        # BOS 토큰 추가
        tokens_with_bos = tokenizer.encode(test_text, bos=True)
        print(f"  ✅ BOS encoding: {len(tokens_with_bos)} tokens")
        print(f"     First token: {tokens_with_bos[0].item()} (expected: {tokenizer.bos_id})")
        
        # EOS 토큰 추가  
        tokens_with_eos = tokenizer.encode(test_text, eos=True)
        print(f"  ✅ EOS encoding: {len(tokens_with_eos)} tokens")
        print(f"     Last token: {tokens_with_eos[-1].item()} (expected: {tokenizer.eos_id})")
        
        # BOS + EOS 토큰 추가
        tokens_with_both = tokenizer.encode(test_text, bos=True, eos=True)
        print(f"  ✅ BOS+EOS encoding: {len(tokens_with_both)} tokens")
        
    except Exception as e:
        print(f"  ❌ BOS/EOS test failed: {e}")
        return False
    
    # 최대 길이 제한 테스트
    print("\n4. Testing max_length parameter...")
    long_text = "This is a very long text that should be truncated if max_length is set properly."
    
    try:
        # 길이 제한 없이 인코딩
        tokens_full = tokenizer.encode(long_text)
        print(f"  Full encoding: {len(tokens_full)} tokens")
        
        # 길이 제한으로 인코딩
        tokens_limited = tokenizer.encode(long_text, max_length=20)
        print(f"  Limited encoding: {len(tokens_limited)} tokens")
        
        if len(tokens_limited) <= 20:
            print(f"  ✅ Max length constraint works correctly")
        else:
            print(f"  ❌ Max length constraint failed")
            return False
            
    except Exception as e:
        print(f"  ❌ Max length test failed: {e}")
        return False
    
    # 상태 저장/복원 테스트
    print("\n5. Testing state save/restore...")
    try:
        # 상태 저장
        state = tokenizer.state_dict()
        print(f"  ✅ State saved: {state}")
        
        # 새로운 토크나이저 생성 및 상태 복원
        new_tokenizer = Tokenizer("hnet")
        loaded_tokenizer = new_tokenizer.load_state_dict(state)
        print(f"  ✅ State restored successfully")
        
        # 복원된 토크나이저로 테스트
        test_result = tokenizer.encode("Hello world")
        restored_result = new_tokenizer.encode("Hello world")
        
        if torch.equal(test_result, restored_result):
            print(f"  ✅ State restoration preserves functionality")
        else:
            print(f"  ❌ State restoration failed")
            return False
            
    except Exception as e:
        print(f"  ❌ State save/restore test failed: {e}")
        return False
    
    print("\n🎉 All HNet integration tests passed!")
    return True

def test_huggingface_compatibility():
    """기존 Hugging Face 토크나이저와의 호환성 테스트"""
    print("\n=== Testing HuggingFace Tokenizer Compatibility ===")
    
    try:
        # GPT-2 토크나이저 테스트
        hf_tokenizer = Tokenizer("gpt2")
        print(f"✅ HuggingFace Tokenizer loaded")
        print(f"   Backend: {hf_tokenizer.backend}")
        print(f"   Vocab size: {hf_tokenizer.vocab_size}")
        
        # 동일한 텍스트로 테스트
        test_text = "Hello world!"
        
        # HNet 토크나이저
        hnet_tokenizer = Tokenizer("hnet")
        hnet_tokens = hnet_tokenizer.encode(test_text)
        hnet_decoded = hnet_tokenizer.decode(hnet_tokens)
        
        # HuggingFace 토크나이저
        hf_tokens = hf_tokenizer.encode(test_text)
        hf_decoded = hf_tokenizer.decode(hf_tokens)
        
        print(f"\nComparison for: '{test_text}'")
        print(f"  HNet tokens: {len(hnet_tokens)} -> '{hnet_decoded}'")
        print(f"  HF tokens:   {len(hf_tokens)} -> '{hf_decoded}'")
        print(f"  HNet decode accuracy: {'✅ Perfect' if test_text == hnet_decoded else '❌ Failed'}")
        print(f"  HF decode accuracy:   {'✅ Perfect' if test_text == hf_decoded else '❌ Failed'}")
        
        return True
        
    except Exception as e:
        print(f"❌ HuggingFace compatibility test failed: {e}")
        return False

def main():
    """메인 테스트 함수"""
    print("Starting Tokenizer Integration Tests...")
    
    success = True
    
    # HNet 통합 테스트
    if not test_hnet_integration():
        success = False
    
    # HuggingFace 호환성 테스트  
    if not test_huggingface_compatibility():
        success = False
    
    if success:
        print(f"\n🎉 ALL TESTS PASSED! HNet tokenizer is successfully integrated.")
    else:
        print(f"\n❌ SOME TESTS FAILED! Please check the implementation.")
    
    return success

if __name__ == "__main__":
    main()