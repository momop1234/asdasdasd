# Tokenizer Performance Report

## Integration Status
- Verified loading of `tomg-group-umd/huginn-0125`.
- Fixed `ImportError` in `recpre/utils.py`.
- Updated `recpre/settings.py` to point to correct tokenizer repo.

## Performance Comparison

Reference tokenizer: GPT-2

| Metric | H-Net | Reference | Diff (%) |
|---|---|---|---|
| vocab_size | 65536.00 | 50257.00 | 30.40 |
| tokens | 210901.00 | 214600.00 | -1.72 |
| compression | 3.52 | 3.46 | 1.75 |
| enc_throughput | 331445.60 | 504612.01 | -34.32 |
| dec_throughput | 3456063.50 | 4142608.26 | -16.57 |

## Analysis
- Vocab Size: H-Net has 65536, Reference has 50257.
- Compression: H-Net is 3.52 chars/token, Reference is 3.46 chars/token.
  - H-Net is more efficient in representing text (higher compression).
- Speed: Encoding throughput H-Net 331445.60 vs Reference 504612.01.
