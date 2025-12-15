# ByteTokenizer Migration

## Overview

The project has been updated to use a **ByteTokenizer** (adapted from [H-Net](https://github.com/goombalab/hnet)), replacing the previous HuggingFace-based BPE tokenizer.

## What Changed

### Old Tokenizer (Removed)
- **Type**: HuggingFace BPE tokenizer
- **Vocab Size**: 65,536 tokens (configurable)
- **Dependencies**: `transformers`, `sentencepiece`, trained tokenizer models
- **Special Tokens**: BOS, EOS, PAD (varied by model)
- **Limitations**: 
  - Required trained tokenizer files
  - Vocabulary limitations (OOV issues)
  - Language-specific performance
  - Large embedding layers (50k+ parameters)

### New ByteTokenizer
- **Type**: Byte-level UTF-8 tokenizer
- **Vocab Size**: 256 tokens (fixed - one per byte)
- **Dependencies**: None (pure Python + PyTorch)
- **Special Tokens**:
  - BOS (Beginning of Sequence): 254
  - EOS (End of Sequence): 255
  - PAD (Padding): 255 (same as EOS)
- **Benefits**:
  - ✅ No trained tokenizer models needed
  - ✅ Universal - works for ANY text/language
  - ✅ No vocabulary limitations (no OOV)
  - ✅ Smaller embedding layer (256 vs 50k+ tokens)
  - ✅ Better multilingual support
  - ✅ Simpler and more efficient

## API Compatibility

The new `ByteTokenizer` maintains backward compatibility with the existing API:

```python
from recpre.tokenizer import Tokenizer

# Initialize (checkpoint_dir is now optional/ignored)
tokenizer = Tokenizer()

# Properties
tokenizer.vocab_size  # Returns 256
tokenizer.bos_id      # Returns 254
tokenizer.eos_id      # Returns 255
tokenizer.pad_id      # Returns 255

# Encode text to tokens
tokens = tokenizer.encode("Hello, world!", bos=True, eos=True, device="cuda")

# Decode tokens to text
text = tokenizer.decode(tokens, skip_special_tokens=True)
```

## Breaking Changes

### 1. Vocabulary Size
All model configurations must now use `vocab_size=256`. Update your model configs:

```python
# Old
dict(
    name="my-model",
    vocab_size=65536,  # ❌ Old value
    ...
)

# New
dict(
    name="my-model",
    vocab_size=256,     # ✅ New value
    ...
)
```

### 2. Chat Templates Not Supported
The ByteTokenizer does not support HuggingFace chat templates. If you use chat templates:

```python
# In settings
use_chat_template = False  # Must be False
```

If you try to access `tokenizer.processor`, it will raise:
```
NotImplementedError: ByteTokenizer does not support HuggingFace processor features
```

### 3. Pretrained Models
**Important**: Models trained with the old tokenizer are **NOT** compatible with the ByteTokenizer. You must:
- Either retrain your models with the new tokenizer
- Or keep using the old tokenizer for existing pretrained models

### 4. Data Processing
If you have pre-tokenized data (e.g., Parquet files with token IDs), you must re-tokenize with the new ByteTokenizer:

```bash
# Re-run tokenization
python scripts/parquet_to_parquet_tokenizer.py
```

## Migration Steps

1. ✅ **Update Code**: The tokenizer code has been updated automatically
2. ⚠️ **Update Model Configs**: Change `vocab_size` to 256 in `recpre/model_registry.py`
3. ⚠️ **Re-tokenize Data**: Re-run tokenization scripts if you have pre-tokenized data
4. ⚠️ **Retrain Models**: Train new models from scratch with vocab_size=256
5. ⚠️ **Update Configs**: Set `use_chat_template=False` if previously enabled

## Testing

The ByteTokenizer has been tested with:
- English text
- Multilingual text (Korean, Chinese, etc.)
- Special characters
- Empty strings
- Very long sequences

Example test:
```python
tokenizer = Tokenizer()
assert tokenizer.vocab_size == 256
assert tokenizer.bos_id == 254
assert tokenizer.eos_id == 255

# Test encoding/decoding
text = "Hello, world! 안녕하세요"
tokens = tokenizer.encode(text)
decoded = tokenizer.decode(tokens)
assert decoded == text
```

## Performance Considerations

### Pros
- **Smaller Embedding Layer**: 256 vs 50k+ tokens = ~200x smaller
- **No Vocabulary Lookup**: Direct byte encoding is faster
- **Better Cache Efficiency**: Smaller embeddings fit better in cache

### Cons
- **Longer Sequences**: Text encodes to ~1.5-2x more tokens than BPE
  - "Hello" = 5 tokens (vs 1 token with BPE)
  - May need to adjust `block_size` or context length
- **More Computation**: Longer sequences = more transformer layers computation

## References

- H-Net ByteTokenizer: https://github.com/goombalab/hnet
- H-Net Paper: "Dynamic Chunking for End-to-End Hierarchical Sequence Modeling" (arxiv:2507.07955)
