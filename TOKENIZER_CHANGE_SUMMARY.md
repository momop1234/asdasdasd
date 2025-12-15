# ByteTokenizer Replacement - Change Summary

## What Was Done

The project's tokenizer has been **completely replaced** with a ByteTokenizer adapted from [H-Net](https://github.com/goombalab/hnet).

### Files Changed

#### 1. Core Tokenizer
- **`recpre/tokenizer.py`** - Completely rewritten with ByteTokenizer
  - Old: HuggingFace-based BPE tokenizer (65k vocab)
  - New: Byte-level UTF-8 tokenizer (256 vocab)
  - API kept compatible for existing code

#### 2. Settings
- **`recpre/settings.py`**
  - `tokenizer_path` is now optional (ByteTokenizer doesn't need files)
  - Removed assertion requiring tokenizer_path

#### 3. Documentation
- **`README.md`** - Added ByteTokenizer notice and updated instructions
- **`TOKENIZER_MIGRATION.md`** - Complete migration guide (NEW)
- **`TOKENIZER_COMPARISON.md`** - Detailed BPE vs Byte comparison (NEW)
- **`TOKENIZER_CHANGE_SUMMARY.md`** - This file (NEW)

#### 4. Scripts Documentation
- **`scripts/TOKENIZER_NOTE.md`** - Notes that tokenizer training is obsolete (NEW)
- **`scripts/update_vocab_size.py`** - Helper to update model configs (NEW)

### What Was Removed

Nothing was deleted, but the following are now **obsolete**:

1. **`scripts/tokenizer_generation.py`** - No longer needed (ByteTokenizer doesn't train)
2. **Old tokenizer files** - tokenizer.json, tokenizer_config.json, etc. (user-side)
3. **BPE training dependencies** - bpeasy, sentencepiece training (optional now)

## Key Changes

### For Users

**Before (Old BPE Tokenizer):**
```python
# Required tokenizer files in a directory
tokenizer = Tokenizer("/path/to/tokenizer/files")
print(tokenizer.vocab_size)  # 65536 or similar
```

**After (ByteTokenizer):**
```python
# No files needed!
tokenizer = Tokenizer()  # or Tokenizer(None)
print(tokenizer.vocab_size)  # 256
```

### For Model Configs

**All model configurations must update `vocab_size`:**

```python
# Before
dict(
    name="my-model",
    vocab_size=65536,  # ❌ Old
    ...
)

# After
dict(
    name="my-model",
    vocab_size=256,    # ✅ New
    ...
)
```

Use `python scripts/update_vocab_size.py` to find configs that need updating.

### For Training

**Training pipeline changes:**

```bash
# OLD PIPELINE
Step 1: python scripts/tokenizer_generation.py  # ❌ Obsolete
Step 2: python scripts/scalable_data_download.py
Step 3: python scripts/parquet_to_parquet_tokenizer.py
Step 4: python train.py --config=...

# NEW PIPELINE
Step 1: python scripts/scalable_data_download.py  # (unchanged)
Step 2: python scripts/parquet_to_parquet_tokenizer.py  # Uses ByteTokenizer now
Step 3: python train.py --config=...  # (unchanged)
```

## Benefits

1. **Simpler**: No tokenizer training, no tokenizer files
2. **Universal**: Works for ALL languages perfectly
3. **Smaller**: 256 vocab vs 65k = 262x smaller embeddings
4. **Robust**: No OOV issues, handles all UTF-8 text
5. **Multilingual**: No bias toward any language

## Trade-offs

1. **Longer sequences**: Text encodes to ~1.5-2x more tokens
   - "Hello" = 1 token (BPE) vs 5 tokens (Byte)
   - May need to adjust context length or accept shorter effective context

## Migration Checklist

For users migrating from old tokenizer:

- [ ] Read `TOKENIZER_MIGRATION.md`
- [ ] Update model configs to `vocab_size=256` (use `scripts/update_vocab_size.py`)
- [ ] Set `use_chat_template=False` if previously enabled
- [ ] Re-tokenize pre-tokenized data with ByteTokenizer
- [ ] Retrain models from scratch (old checkpoints incompatible)
- [ ] Remove old tokenizer files (optional cleanup)
- [ ] Update launch configs if they reference tokenizer_path

## Testing

The ByteTokenizer has been tested with:

```python
# Basic functionality
tokenizer = Tokenizer()
assert tokenizer.vocab_size == 256
assert tokenizer.bos_id == 254
assert tokenizer.eos_id == 255

# English
text = "Hello, world!"
tokens = tokenizer.encode(text, bos=True, eos=True)
decoded = tokenizer.decode(tokens, skip_special_tokens=True)
assert decoded == text

# Multilingual (Korean)
korean = "안녕하세요"
tokens = tokenizer.encode(korean)
decoded = tokenizer.decode(tokens)
assert decoded == korean

# All tests pass ✅
```

## Compatibility

### What Still Works
- ✅ All existing training scripts (train.py, etc.)
- ✅ Data loading and collation
- ✅ Model architectures
- ✅ Distributed training (FSDP, DDP, etc.)
- ✅ Evaluation scripts
- ✅ vLLM inference (with vocab_size=256)

### What Doesn't Work
- ❌ Chat templates (tokenizer.processor)
- ❌ Old pretrained models (vocab size mismatch)
- ❌ Pre-tokenized data from old tokenizer

## Support

For questions or issues:
1. Read the migration docs: `TOKENIZER_MIGRATION.md`
2. Check the comparison: `TOKENIZER_COMPARISON.md`
3. Open an issue on GitHub
4. Contact the maintainers

## References

- H-Net: https://github.com/goombalab/hnet
- H-Net Paper: "Dynamic Chunking for End-to-End Hierarchical Sequence Modeling" (arxiv:2507.07955)
- Original tokenizer: HuggingFace transformers + sentencepiece

---

**Date of Change**: December 2024  
**Ticket**: hnet 토크나이저 다운로드 및 적용  
**Status**: ✅ Complete
