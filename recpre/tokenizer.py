# Copyright Lightning AI. Licensed under the Apache License 2.0, see LICENSE file.
# H-Net ByteTokenizer - adapted from https://github.com/goombalab/hnet

from pathlib import Path
from typing import Optional, Union

import torch


class Tokenizer:
    """
    A byte-level tokenizer that encodes text as UTF-8 bytes.
    
    This tokenizer has a fixed vocabulary of 256 tokens (one for each possible byte value).
    It provides universal text encoding without vocabulary limitations and works seamlessly
    across all languages without requiring trained tokenizer models.
    
    Special tokens:
    - BOS (Beginning of Sequence): 254
    - EOS (End of Sequence): 255
    - PAD (Padding): 255 (same as EOS)
    """
    
    def __init__(self, checkpoint_dir: Union[Path, str] = None, broken_state_load_fallback=True) -> None:
        """
        Initialize the ByteTokenizer.
        
        Args:
            checkpoint_dir: Ignored for ByteTokenizer (kept for API compatibility)
            broken_state_load_fallback: Ignored for ByteTokenizer (kept for API compatibility)
        """
        # ByteTokenizer doesn't need to load anything from checkpoint_dir
        # but we keep the parameter for API compatibility
        if checkpoint_dir is not None:
            self.checkpoint_dir = Path(checkpoint_dir) if not isinstance(checkpoint_dir, Path) else checkpoint_dir
        else:
            self.checkpoint_dir = None
            
        # Fixed vocabulary size for byte-level encoding
        self._vocab_size = 256
        
        # Special token IDs
        self.bos_id = 254
        self.eos_id = 255
        self.pad_id = 255  # Padding uses the same ID as EOS
        
        # Additional special tokens (for compatibility)
        self.cache_token_id = None  # Not used in ByteTokenizer
        self.eod_token_id = None    # Not used in ByteTokenizer
        
        # Backend identifier
        self.backend = "byte"
        
    @property
    def processor(self):
        """
        Raises an error if accessed (ByteTokenizer doesn't support HuggingFace processor features).
        
        This property is kept for compatibility, but chat templates and other HuggingFace-specific
        features are not supported by the ByteTokenizer.
        """
        raise NotImplementedError(
            "ByteTokenizer does not support HuggingFace processor features like chat templates. "
            "Please set use_chat_template=False in your configuration."
        )
        
    @property
    def vocab_size(self) -> int:
        """Return the vocabulary size (256 for byte-level encoding)."""
        return self._vocab_size
    
    def __len__(self) -> int:
        """Return the vocabulary size."""
        return self._vocab_size
    
    def state_dict(self):
        """Return state dict for serialization."""
        return {"dir": self.checkpoint_dir, "backend": "byte"}
    
    def load_state_dict(self, state_dict):
        """Load state dict (no-op for ByteTokenizer)."""
        return self
    
    def __reduce__(self):
        """Support for pickling."""
        return (self.__class__, (self.checkpoint_dir,))
    
    def encode(
        self,
        string: str,
        device: Optional[torch.device] = None,
        bos: Optional[bool] = None,
        eos: bool = False,
        max_length: int = -1,
    ) -> torch.Tensor:
        """
        Encode a string into a tensor of byte token IDs.
        
        Args:
            string: The text to encode
            device: The device to place the tensor on
            bos: Whether to prepend the BOS token (254)
            eos: Whether to append the EOS token (255)
            max_length: Maximum length of the output (truncate if exceeded, -1 for no limit)
            
        Returns:
            A torch.Tensor of token IDs (dtype=torch.int)
        """
        # Encode string as UTF-8 bytes
        text_bytes = string.encode("utf-8")
        tokens = list(text_bytes)
        
        # Add special tokens
        if bos:
            tokens = [self.bos_id] + tokens
        if eos:
            tokens = tokens + [self.eos_id]
            
        # Truncate if necessary
        if max_length > 0:
            tokens = tokens[:max_length]
            
        return torch.tensor(tokens, dtype=torch.int, device=device)
    
    def decode(self, tensor: torch.Tensor, skip_special_tokens: bool = False) -> str:
        """
        Decode a tensor of token IDs back into a string.
        
        Args:
            tensor: A tensor of token IDs
            skip_special_tokens: Whether to skip BOS/EOS tokens during decoding
            
        Returns:
            The decoded string
        """
        # Convert tensor to list of integers
        if tensor.ndim == 0:
            tokens = [tensor.item()]
        else:
            tokens = tensor.tolist()
        
        # Filter out special tokens if requested
        if skip_special_tokens:
            tokens = [t for t in tokens if t not in (self.bos_id, self.eos_id, self.pad_id)]
        
        # Convert bytes back to string
        try:
            return bytearray(tokens).decode("utf-8", errors="replace")
        except (ValueError, UnicodeDecodeError):
            # Fallback to replace errors if decoding fails
            return bytearray(tokens).decode("utf-8", errors="replace")
