# Copyright (c) 2025 brwa-cartesia
#
# This file includes code adapted from goombalab/hnet (MIT License).
# Original source: https://github.com/goombalab/hnet/blob/main/hnet/utils/tokenizers.py
#
# MIT License
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
# The above copyright notice and this permission notice shall be included in all
# copies or substantial portions of the Software.

from __future__ import annotations

from pathlib import Path
from typing import Any, Optional, Union

import torch


class Tokenizer:
    """Byte-level tokenizer derived from H-Net.

    The tokenizer maps UTF-8 bytes directly to token ids in [0, 255].

    Notes:
    - 0xFE and 0xFF never occur in valid UTF-8 byte streams, so they can be used
      safely as BOS/EOS sentinel ids.
    - Padding uses an out-of-vocabulary id (-100) so it can double as
      CrossEntropyLoss.ignore_index; inputs are later remapped to `eos_id`.
    """

    vocab_size: int = 256

    def __init__(self, checkpoint_dir: Union[Path, str], broken_state_load_fallback: bool = True) -> None:
        self.checkpoint_dir = Path(checkpoint_dir)

        self.bos_id: int = 254
        self.eos_id: int = 255
        self.pad_id: int = -100

        self.cache_token_id: Optional[int] = None
        self.eod_token_id: Optional[int] = None

        self.backend = "hnet-byte"

        # Backwards-compatibility: existing code passes `tokenizer.processor` into
        # config constructors.
        self.processor = self

        # Optional user override for templating.
        self.chat_template: Optional[str] = None

    @property
    def bos_token_id(self) -> int:
        return self.bos_id

    @property
    def eos_token_id(self) -> int:
        return self.eos_id

    @property
    def pad_token_id(self) -> int:
        return self.pad_id

    def __len__(self) -> int:
        return self.vocab_size

    def state_dict(self) -> dict[str, str]:
        return {"dir": str(self.checkpoint_dir)}

    def load_state_dict(self, state_dict: dict[str, Any]):
        try:
            return Tokenizer(state_dict["dir"])
        except Exception as e:
            print(f"Warning. Could not reload exact tokenizer due to error {e}. Defaulting to tokenizer from config.")
            return self

    def __reduce__(self):
        return (self.__class__, (self.checkpoint_dir,))

    def _encode_to_ids(self, text: str, *, bos: Optional[bool], eos: bool, max_length: int) -> list[int]:
        token_bytes = text.encode("utf-8")
        ids = list(token_bytes)

        if bos:
            ids = [self.bos_id] + ids
        if eos:
            ids = ids + [self.eos_id]
        if max_length > 0:
            ids = ids[:max_length]
        return ids

    def encode(
        self,
        string: str,
        device: Optional[torch.device] = None,
        bos: Optional[bool] = None,
        eos: bool = False,
        max_length: int = -1,
    ) -> torch.Tensor:
        ids = self._encode_to_ids(string, bos=bos, eos=eos, max_length=max_length)
        return torch.tensor(ids, dtype=torch.int, device=device)

    def _filter_decode_ids(self, ids: list[int], *, skip_special_tokens: bool) -> list[int]:
        filtered: list[int] = []
        for t in ids:
            if t == self.pad_id:
                continue
            if skip_special_tokens and (t == self.bos_id or t == self.eos_id):
                continue
            if 0 <= t <= 255:
                filtered.append(t)
        return filtered

    def decode(self, tensor: Union[torch.Tensor, list[int]], skip_special_tokens: bool = False, **kwargs: Any) -> str:
        if isinstance(tensor, torch.Tensor):
            ids = [int(tensor.item())] if tensor.ndim == 0 else [int(x) for x in tensor.tolist()]
        else:
            ids = [int(x) for x in tensor]

        ids = self._filter_decode_ids(ids, skip_special_tokens=skip_special_tokens)
        return bytearray(ids).decode("utf-8", errors="replace", **kwargs)

    def apply_chat_template(
        self,
        messages: list[dict[str, str]],
        *,
        tokenize: bool = False,
        add_generation_prompt: bool = False,
        return_assistant_tokens_mask: bool = False,
        return_dict: bool = False,
        return_tensors: Optional[str] = None,
        **_: Any,
    ):
        rendered_parts: list[str] = []
        for message in messages:
            role = message.get("role", "user")
            content = message.get("content", "")
            rendered_parts.append(f"{role}: {content}\n")
        if add_generation_prompt:
            rendered_parts.append("assistant: ")
        rendered = "".join(rendered_parts)

        if not tokenize:
            return rendered

        ids: list[int] = []
        assistant_mask: list[int] = []
        for message in messages:
            role = message.get("role", "user")
            content = message.get("content", "")
            segment = f"{role}: {content}\n"
            segment_ids = self._encode_to_ids(segment, bos=False, eos=False, max_length=-1)
            ids.extend(segment_ids)
            is_assistant = role.lower() in {"assistant", "huginn"}
            assistant_mask.extend([1 if is_assistant else 0] * len(segment_ids))

        if add_generation_prompt:
            prompt_ids = self._encode_to_ids("assistant: ", bos=False, eos=False, max_length=-1)
            ids.extend(prompt_ids)
            assistant_mask.extend([1] * len(prompt_ids))

        if return_tensors == "pt":
            input_ids = torch.tensor([ids], dtype=torch.long)
            mask_out: Any = [assistant_mask]
        else:
            input_ids = ids
            mask_out = assistant_mask

        if return_dict or return_assistant_tokens_mask:
            out: dict[str, Any] = {"input_ids": input_ids}
            if return_assistant_tokens_mask:
                out["assistant_masks"] = mask_out
            return out
        return input_ids
