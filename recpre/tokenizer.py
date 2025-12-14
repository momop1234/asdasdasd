# Copyright Lightning AI. Licensed under the Apache License 2.0, see LICENSE file.

import json
from pathlib import Path
from typing import Any, Optional, Union, cast

import torch


_BYTE_TOKENIZER_ALIASES = {"byte", "bytes", "byte-level", "bytelevel"}


class _ByteTokenizer:
    """UTF-8 byte-level tokenizer (ported from https://github.com/goombalab/hnet).

    Notes:
        - UTF-8 never emits bytes 0xF5..0xFF, so we can safely reserve ids 253..255.
        - This tokenizer is intended as a portable fallback and an optional training mode.
          It does not support Hugging Face chat templates.
    """

    vocab_size = 256

    # Reserved ids (never produced by UTF-8 encoding)
    pad_token_id = 253
    bos_token_id = 254
    eos_token_id = 255

    def __len__(self) -> int:
        return self.vocab_size

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        if add_special_tokens:
            raise ValueError("_ByteTokenizer does not support add_special_tokens=True; use the wrapper Tokenizer.")
        return list(text.encode("utf-8"))

    def decode(self, tokens: list[int], skip_special_tokens: bool = False, errors: str = "strict") -> str:
        if skip_special_tokens:
            tokens = [
                t
                for t in tokens
                if t not in (self.pad_token_id, self.bos_token_id, self.eos_token_id)
            ]
        return bytearray(tokens).decode("utf-8", errors=errors)


class Tokenizer:
    def __init__(self, checkpoint_dir: Union[Path, str], broken_state_load_fallback: bool = True) -> None:
        checkpoint_id = str(checkpoint_dir)

        self.checkpoint_dir: Union[Path, str] = checkpoint_dir
        self.bos_id: Optional[int] = None
        self.eos_id: Optional[int] = None
        self.pad_id: Optional[int] = None

        self.cache_token_id = None
        self.eod_token_id = None

        if checkpoint_id.lower() in _BYTE_TOKENIZER_ALIASES:
            self._init_byte_tokenizer()
            return

        checkpoint_path = Path(checkpoint_dir)
        if not checkpoint_path.exists():
            try:  # Try downloading the missing tokenizer
                from huggingface_hub import hf_hub_download

                tokenizer_file = hf_hub_download(repo_id=checkpoint_id, filename="tokenizer.json")
                hf_hub_download(repo_id=checkpoint_id, filename="special_tokens_map.json")
                hf_hub_download(repo_id=checkpoint_id, filename="tokenizer_config.json")
                checkpoint_path = Path(tokenizer_file).parent
                self.checkpoint_dir = checkpoint_path
            except (OSError, AssertionError):
                if broken_state_load_fallback:
                    print(
                        f"Warning: could not load tokenizer from '{checkpoint_id}'. "
                        "Falling back to byte-level tokenizer."
                    )
                    self._init_byte_tokenizer()
                    return
                raise NotADirectoryError(f"Tokenizer checkpoint {checkpoint_id} cannot be loaded.")

        self.checkpoint_dir = checkpoint_path

        try:
            self._init_hf_tokenizer(checkpoint_path)
        except Exception as e:
            if broken_state_load_fallback:
                print(
                    f"Warning: could not initialize Hugging Face tokenizer from '{checkpoint_path}' due to {type(e)}: {e}. "
                    "Falling back to byte-level tokenizer."
                )
                self._init_byte_tokenizer()
            else:
                raise

    def _init_byte_tokenizer(self) -> None:
        self.processor = _ByteTokenizer()
        self.backend = "byte"
        self.bos_id = self.processor.bos_token_id
        self.eos_id = self.processor.eos_token_id
        self.pad_id = self.processor.pad_token_id

    def _init_hf_tokenizer(self, checkpoint_dir: Path) -> None:
        if (checkpoint_dir / "tokenizer.json").is_file():
            from transformers import AutoTokenizer, PreTrainedTokenizerFast

            try:
                self.processor = AutoTokenizer.from_pretrained(
                    str(checkpoint_dir), add_bos_token=False, add_eos_token=False
                )
            except Exception:
                self.processor = PreTrainedTokenizerFast(
                    tokenizer_file=str((checkpoint_dir / "tokenizer.json")),
                    add_bos_token=False,
                    add_eos_token=False,
                )
            self.backend = "huggingface"

            if (special_tokens_path := checkpoint_dir / "tokenizer_config.json").is_file():
                with open(special_tokens_path) as fp:
                    _ = json.load(fp)

                bos_id = cast(Optional[int], getattr(self.processor, "bos_token_id", None))
                eos_id = cast(Optional[int], getattr(self.processor, "eos_token_id", None))
                pad_id = cast(Optional[int], getattr(self.processor, "pad_token_id", None))

                self.bos_id = int(bos_id) if bos_id is not None else None
                self.eos_id = int(eos_id) if eos_id is not None else None
                self.pad_id = int(pad_id) if pad_id is not None else None

            if (special_tokens_path := checkpoint_dir / "generation_config.json").is_file():
                with open(special_tokens_path) as fp:
                    config: dict[str, Any] = json.load(fp)

                bos_id = config.get("bos_token_id")
                eos_id = config.get("eos_token_id")
                pad_id = config.get("pad_token_id")

                if self.bos_id is None and isinstance(bos_id, int):
                    self.bos_id = bos_id
                if self.eos_id is None and isinstance(eos_id, int):
                    self.eos_id = eos_id
                if self.pad_id is None and isinstance(pad_id, int):
                    self.pad_id = pad_id

            return

        if "open_llama" in str(checkpoint_dir):
            from transformers import LlamaTokenizer

            self.processor = LlamaTokenizer.from_pretrained(
                str(checkpoint_dir), add_bos_token=False, add_eos_token=False
            )
            self.backend = "huggingface"

            if (special_tokens_path := checkpoint_dir / "tokenizer_config.json").is_file():
                with open(special_tokens_path) as fp:
                    _ = json.load(fp)

                bos_id = cast(Optional[int], getattr(self.processor, "bos_token_id", None))
                eos_id = cast(Optional[int], getattr(self.processor, "eos_token_id", None))
                pad_id = cast(Optional[int], getattr(self.processor, "pad_token_id", None))

                self.bos_id = int(bos_id) if bos_id is not None else None
                self.eos_id = int(eos_id) if eos_id is not None else None
                self.pad_id = int(pad_id) if pad_id is not None else None

            if (special_tokens_path := checkpoint_dir / "generation_config.json").is_file():
                with open(special_tokens_path) as fp:
                    config: dict[str, Any] = json.load(fp)

                bos_id = config.get("bos_token_id")
                eos_id = config.get("eos_token_id")
                pad_id = config.get("pad_token_id")

                if self.bos_id is None and isinstance(bos_id, int):
                    self.bos_id = bos_id
                if self.eos_id is None and isinstance(eos_id, int):
                    self.eos_id = eos_id
                if self.pad_id is None and isinstance(pad_id, int):
                    self.pad_id = pad_id
            return

        raise NotImplementedError("Couldn't load a tokenizer from the given checkpoint directory.")

    @property
    def vocab_size(self) -> int:
        return int(getattr(self.processor, "vocab_size", len(self.processor)))

    def __len__(self) -> int:
        # https://stackoverflow.com/questions/67412925/what-is-the-difference-between-lentokenizer-and-tokenizer-vocab-size
        return len(self.processor)

    def state_dict(self):
        return {"dir": str(self.checkpoint_dir)}

    def load_state_dict(self, state_dict):
        try:
            return Tokenizer(state_dict["dir"])
        except Exception as e:
            print(f"Warning. Could not reload exact tokenizer due to error {e}. Defaulting to tokenizer from config.")
            return self

    def __reduce__(self):
        return (self.__class__, (self.checkpoint_dir,))

    def encode(
        self,
        string: str,
        device: Optional[torch.device] = None,
        bos: Optional[bool] = None,
        eos: bool = False,
        max_length: int = -1,
    ) -> torch.Tensor:
        tokens = cast(list[int], self.processor.encode(string, add_special_tokens=False))

        if bos:
            if self.bos_id is None:
                raise NotImplementedError("This tokenizer does not have a defined bos token")
            tokens = [self.bos_id] + tokens
        if eos:
            if self.eos_id is None:
                raise NotImplementedError("This tokenizer does not have a defined eos token")
            tokens = tokens + [self.eos_id]
        if max_length > 0:
            tokens = tokens[:max_length]
        return torch.tensor(tokens, dtype=torch.int, device=device)

    def decode(self, tensor: torch.Tensor, skip_special_tokens: bool = False) -> str:
        if tensor.ndim == 0:
            tokens: list[int] = [int(tensor.item())]
        else:
            tokens = [int(x) for x in tensor.tolist()]
        return self.processor.decode(tokens, skip_special_tokens=skip_special_tokens)
