# Quick Start: ByteTokenizer

## TL;DR

The tokenizer has been replaced with a **ByteTokenizer** (256 vocab). Here's what you need to know:

### ✅ What Works Out of the Box
- Tokenizer automatically works (no setup needed)
- All languages supported perfectly
- Training scripts work as-is
- Data loading works as-is

### ⚠️ What You Need to Change
1. Update model configs: `vocab_size=256` (was 65k)
2. Re-tokenize pre-tokenized data
3. Retrain models from scratch
4. Set `use_chat_template=False` (if you used it)

## Quick Test

Verify the tokenizer works:

```bash
python3 test_byte_tokenizer.py
```

Should output:
```
✅ ALL TESTS PASSED!
```

## Usage

```python
from recpre.tokenizer import Tokenizer

# Initialize (no files needed!)
tokenizer = Tokenizer()

# Basic info
print(tokenizer.vocab_size)  # 256
print(tokenizer.bos_id)      # 254
print(tokenizer.eos_id)      # 255

# Encode text
text = "Hello, world! 안녕하세요"
tokens = tokenizer.encode(text, bos=True, eos=True)

# Decode tokens
decoded = tokenizer.decode(tokens, skip_special_tokens=True)
assert decoded == text
```

## Update Model Configs

Find configs that need updating:

```bash
python scripts/update_vocab_size.py
```

Example change needed:

```python
# In recpre/model_registry.py
dict(
    name="my-model",
    vocab_size=256,  # Change from 65536 to 256
    ...
)
```

## Training Pipeline

**Old pipeline:**
```bash
python scripts/tokenizer_generation.py          # ❌ Skip this!
python scripts/scalable_data_download.py
python scripts/parquet_to_parquet_tokenizer.py
python train.py --config=your_config.yaml
```

**New pipeline:**
```bash
# Skip tokenizer generation!
python scripts/scalable_data_download.py
python scripts/parquet_to_parquet_tokenizer.py  # Uses ByteTokenizer
python train.py --config=your_config.yaml
```

## Key Differences

| Feature | Old (BPE) | New (Byte) |
|---------|-----------|------------|
| Vocab | 65,536 | 256 |
| Setup | Requires training | None |
| Languages | Depends on corpus | All |
| Sequence length | 1x | ~1.5-2x |

## Migration Steps

**For existing projects:**

1. **Read the docs:**
   ```bash
   cat TOKENIZER_MIGRATION.md
   ```

2. **Update configs:**
   ```bash
   python scripts/update_vocab_size.py
   # Edit recpre/model_registry.py as suggested
   ```

3. **Re-tokenize data:**
   ```bash
   python scripts/parquet_to_parquet_tokenizer.py
   ```

4. **Retrain models:**
   ```bash
   python train.py --config=your_config.yaml
   ```

## Common Issues

### Issue: "tokenizer_path not found"
**Solution:** Set `tokenizer_path=None` in config (it's optional now)

### Issue: "vocab_size mismatch"
**Solution:** Update model configs to `vocab_size=256`

### Issue: "chat template not working"
**Solution:** Set `use_chat_template=False` (not supported in ByteTokenizer)

### Issue: "sequences too long"
**Solution:** This is expected (~1.5-2x longer). Adjust `block_size` if needed.

## Documentation

- **Full migration guide:** `TOKENIZER_MIGRATION.md`
- **BPE vs Byte comparison:** `TOKENIZER_COMPARISON.md`
- **Complete change list:** `TOKENIZER_CHANGE_SUMMARY.md`
- **Script notes:** `scripts/TOKENIZER_NOTE.md`

## Benefits

✅ **No training needed** - Works instantly  
✅ **Universal** - All languages/scripts  
✅ **Smaller models** - 256 vs 65k vocab  
✅ **Simpler pipeline** - No tokenizer files  
✅ **More robust** - No OOV issues  

## Questions?

1. Check documentation files listed above
2. Run the test: `python3 test_byte_tokenizer.py`
3. Open a GitHub issue
4. Contact maintainers

---

**Quick links:**
- Test tokenizer: `python3 test_byte_tokenizer.py`
- Update configs: `python scripts/update_vocab_size.py`
- Full migration guide: `cat TOKENIZER_MIGRATION.md`
