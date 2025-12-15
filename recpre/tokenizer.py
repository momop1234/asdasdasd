# Copyright Lightning AI. Licensed under the Apache License 2.0, see LICENSE file.

import json
from pathlib import Path
from typing import Optional, Union

import torch


class Tokenizer:
    def __init__(self, checkpoint_dir: Union[Path, str], broken_state_load_fallback=True) -> None:
        checkpoint_dir = Path(checkpoint_dir)

        # HNet ByteTokenizer 모드 감지
        if str(checkpoint_dir).lower() in ['hnet', 'hnet_tokenizer', 'byte'] or \
           (not checkpoint_dir.exists() and broken_state_load_fallback and \
            str(checkpoint_dir) in ['hnet', 'hnet_tokenizer', 'byte']):
            print("Initializing HNet ByteTokenizer...")
            self._init_hnet_tokenizer()
            return

        if not checkpoint_dir.exists() and broken_state_load_fallback:
            print("Tokenizer init skipped")
            return

        if not checkpoint_dir.exists():
            try:  # Try downloading the missing tokeinizer
                from huggingface_hub import hf_hub_download

                tokenizer_file = hf_hub_download(repo_id=str(checkpoint_dir), filename="tokenizer.json")
                hf_hub_download(repo_id=str(checkpoint_dir), filename="special_tokens_map.json")
                hf_hub_download(repo_id=str(checkpoint_dir), filename="tokenizer_config.json")
                checkpoint_dir = Path(tokenizer_file).parent
            except (OSError, AssertionError):
                raise NotADirectoryError(f"Tokenizer checkpoint {str(checkpoint_dir)} cannot be loaded.")

        self.checkpoint_dir = checkpoint_dir
        self.bos_id = None
        self.eos_id = None
        self.pad_id = None

        self.cache_token_id = None
        self.eod_token_id = None

        if (checkpoint_dir / "tokenizer.json").is_file():
            from transformers import AutoTokenizer, PreTrainedTokenizerFast

            try:  # (checkpoint_dir / "config.json").is_file():
                self.processor = AutoTokenizer.from_pretrained(
                    str(checkpoint_dir), add_bos_token=False, add_eos_token=False
                )
            except Exception:
                self.processor = PreTrainedTokenizerFast(
                    tokenizer_file=str((checkpoint_dir / "tokenizer.json")), add_bos_token=False, add_eos_token=False
                )
            self.backend = "huggingface"

            if (special_tokens_path := checkpoint_dir / "tokenizer_config.json").is_file():
                with open(special_tokens_path) as fp:
                    config = json.load(fp)
                self.bos_id = self.processor.bos_token_id
                self.eos_id = self.processor.eos_token_id
                self.pad_id = self.processor.pad_token_id
            if (special_tokens_path := checkpoint_dir / "generation_config.json").is_file():
                with open(special_tokens_path) as fp:
                    config = json.load(fp)
                if self.bos_id is None:
                    self.bos_id = config.get("bos_token_id")
                if self.eos_id is None:
                    self.eos_id = config.get("eos_token_id")
                if self.pad_id is None:
                    self.pad_id = config.get("pad_token_id")  # idk if this will always work
        elif "open_llama" in str(checkpoint_dir):
            from transformers import LlamaTokenizer

            self.processor = LlamaTokenizer.from_pretrained(
                str(checkpoint_dir), add_bos_token=False, add_eos_token=False
            )

            self.backend = "huggingface"

            if (special_tokens_path := checkpoint_dir / "tokenizer_config.json").is_file():
                with open(special_tokens_path) as fp:
                    config = json.load(fp)
                self.bos_id = self.processor.bos_token_id
                self.eos_id = self.processor.eos_token_id
                self.pad_id = self.processor.pad_token_id
            if (special_tokens_path := checkpoint_dir / "generation_config.json").is_file():
                with open(special_tokens_path) as fp:
                    config = json.load(fp)
                if self.bos_id is None:
                    self.bos_id = config.get("bos_token_id")
                if self.eos_id is None:
                    self.eos_id = config.get("eos_token_id")
                if self.pad_id is None:
                    self.pad_id = config.get("pad_token_id")  # idk if this will always work
        else:
            raise NotImplementedError("Couldn't load a tokenizer from the given checkpoint directory.")

    def _init_hnet_tokenizer(self):
        """HNet ByteTokenizer 초기화"""
        self.backend = "hnet_byte"
        self._vocab_size = 256
        self.bos_id = 254
        self.eos_id = 255
        self.pad_id = 0
        self.cache_token_id = None
        self.eod_token_id = None
        self.checkpoint_dir = None

    def _encode_hnet(self, string: str, device: Optional[torch.device] = None, 
                     bos: Optional[bool] = None, eos: bool = False, max_length: int = -1) -> torch.Tensor:
        """HNet ByteTokenizer 인코딩"""
        # UTF-8로 바이트 인코딩
        text_bytes = string.encode('utf-8')
        token_ids = list(text_bytes)

        # BOS 토큰 추가
        if bos:
            token_ids = [self.bos_id] + token_ids

        # EOS 토큰 추가
        if eos:
            token_ids = token_ids + [self.eos_id]

        # 최대 길이 제한
        if max_length > 0:
            token_ids = token_ids[:max_length]

        # 텐서로 변환
        return torch.tensor(token_ids, dtype=torch.int, device=device)

    def _decode_hnet(self, tensor: torch.Tensor, skip_special_tokens: bool = False) -> str:
        """HNet ByteTokenizer 디코딩"""
        # 텐서를 리스트로 변환
        if tensor.ndim == 0:
            token_ids = [int(tensor.item())]
        else:
            token_ids = [int(x) for x in tensor.tolist()]

        # 바이트로 변환하여 UTF-8 디코딩
        try:
            byte_data = bytearray(token_ids)
            return byte_data.decode('utf-8')
        except UnicodeDecodeError:
            # 디코딩 오류 시 일부만 디코딩
            result = []
            for token_id in token_ids:
                try:
                    result.append(chr(token_id))
                except (ValueError, OverflowError):
                    result.append(f'<{token_id}>')
            return ''.join(result)

    @property
    def vocab_size(self) -> int:
        if hasattr(self, '_vocab_size'):
            return self._vocab_size
        return self.processor.vocab_size

    def __len__(self) -> int:
        # https://stackoverflow.com/questions/67412925/what-is-the-difference-between-lentokenizer-and-tokenizer-vocab-size#:~:text=Size%20of%20the%20base%20vocabulary%20(without%20the%20added%20tokens).&text=So%20you%20can%20clearly%20see,plus%20the%20len(added_tokens_encoder)%20.
        if hasattr(self, '_vocab_size'):
            return self._vocab_size
        return len(self.processor)

    def state_dict(self):
        if hasattr(self, 'checkpoint_dir') and self.checkpoint_dir is not None:
            return {"dir": self.checkpoint_dir}
        else:
            return {"dir": None, "backend": "hnet_byte"}

    def load_state_dict(self, state_dict):
        try:
            if state_dict.get("backend") == "hnet_byte":
                self._init_hnet_tokenizer()
            else:
                return Tokenizer(state_dict["dir"])
        except Exception as e:
            print(f"Warning. Could not reload exact tokenizer due to error {e}. Defaulting to tokenizer from config.")
            return self

    def __reduce__(self):
        if hasattr(self, 'checkpoint_dir') and self.checkpoint_dir is not None:
            return (self.__class__, (self.checkpoint_dir,))
        else:
            return (self.__class__, ())

    def encode(
        self,
        string: str,
        device: Optional[torch.device] = None,
        bos: Optional[bool] = None,
        eos: bool = False,
        max_length: int = -1,
    ) -> torch.Tensor:
        # HNet 토크나이저 사용
        if self.backend == "hnet_byte":
            if bos is None:
                bos = False
            return self._encode_hnet(string, device=device, bos=bos, eos=eos, max_length=max_length)

        # Hugging Face 토크나이저 사용
        tokens = self.processor.encode(string)

        if bos:
            bos_id = self.bos_id
            if bos_id is None:
                raise NotImplementedError("This tokenizer does not have a defined a bos token")
            tokens = [bos_id] + tokens
        if eos:
            tokens = tokens + [self.eos_id]
        if max_length > 0:
            tokens = tokens[:max_length]
        return torch.tensor(tokens, dtype=torch.int, device=device)

    def decode(self, tensor: torch.Tensor, skip_special_tokens: bool = False) -> str:
        # HNet 토크나이저 사용
        if self.backend == "hnet_byte":
            return self._decode_hnet(tensor, skip_special_tokens=skip_special_tokens)

        # Hugging Face 토크나이저 사용
        if tensor.ndim == 0:
            tokens = [int(tensor.item())]
        else:
            tokens = [int(x) for x in tensor.tolist()]
        return self.processor.decode(tokens, skip_special_tokens=skip_special_tokens)
