#!/usr/bin/env python3
"""
Helper script to update model configs to use vocab_size=256 for ByteTokenizer.

This script provides guidance on updating model configurations in recpre/model_registry.py
to use the new ByteTokenizer with vocab_size=256.

Usage:
    python scripts/update_vocab_size.py
"""

import re
from pathlib import Path


def main():
    print("=" * 80)
    print("ByteTokenizer Model Configuration Update Helper")
    print("=" * 80)
    print()
    
    # Read the model registry
    registry_path = Path(__file__).parent.parent / "recpre" / "model_registry.py"
    
    if not registry_path.exists():
        print(f"Error: Could not find {registry_path}")
        return
    
    with open(registry_path, 'r') as f:
        content = f.read()
    
    # Find all vocab_size definitions
    vocab_pattern = r'vocab_size\s*[=:]\s*(\d+)'
    matches = list(re.finditer(vocab_pattern, content))
    
    if not matches:
        print("No vocab_size configurations found in model_registry.py")
        return
    
    print(f"Found {len(matches)} vocab_size configurations:")
    print()
    
    non_256_configs = []
    for match in matches:
        vocab_size = int(match.group(1))
        if vocab_size != 256:
            non_256_configs.append((match.start(), vocab_size))
    
    if not non_256_configs:
        print("✅ All model configurations already use vocab_size=256")
        print("   Your models are ready for ByteTokenizer!")
        return
    
    print(f"⚠️  Found {len(non_256_configs)} configurations that need updating:")
    print()
    
    # Show the context around each non-256 vocab_size
    lines = content.split('\n')
    for start_pos, old_vocab_size in non_256_configs:
        # Find the line number
        line_num = content[:start_pos].count('\n') + 1
        
        # Show context
        start_line = max(0, line_num - 3)
        end_line = min(len(lines), line_num + 2)
        
        print(f"   Line {line_num}: vocab_size={old_vocab_size}")
        print("   Context:")
        for i in range(start_line, end_line):
            marker = ">>>  " if i == line_num - 1 else "     "
            print(f"{marker}{lines[i]}")
        print()
    
    print("=" * 80)
    print("ACTION REQUIRED:")
    print("=" * 80)
    print()
    print("To use the ByteTokenizer, you need to:")
    print()
    print("1. Update model_registry.py:")
    print("   - Change all vocab_size values to 256")
    print(f"   - Found {len(non_256_configs)} configurations to update")
    print()
    print("2. Retrain your models:")
    print("   - Models trained with old vocab_size are NOT compatible")
    print("   - You must train new models from scratch with vocab_size=256")
    print()
    print("3. Re-tokenize your data:")
    print("   - If you have pre-tokenized data, re-run tokenization scripts")
    print("   - python scripts/parquet_to_parquet_tokenizer.py")
    print()
    print("See TOKENIZER_MIGRATION.md for full details.")
    print()
    
    # Offer to show a diff
    print("Would you like to see what the changes would look like? (y/n): ", end="")
    try:
        response = input().strip().lower()
        if response == 'y':
            print()
            print("=" * 80)
            print("PROPOSED CHANGES:")
            print("=" * 80)
            print()
            for start_pos, old_vocab_size in non_256_configs:
                line_num = content[:start_pos].count('\n') + 1
                line = lines[line_num - 1]
                new_line = re.sub(r'vocab_size\s*[=:]\s*\d+', 'vocab_size=256', line)
                print(f"Line {line_num}:")
                print(f"  - {line.strip()}")
                print(f"  + {new_line.strip()}")
                print()
    except EOFError:
        pass


if __name__ == "__main__":
    main()
