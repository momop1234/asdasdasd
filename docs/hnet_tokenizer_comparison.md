# hnet 토크나이저 분석 및 asdasdasd(=recpre) 토크나이저 비교

이 문서는 https://github.com/goombalab/hnet 의 토크나이저 구현을 분석하고, 본 저장소(`recpre`)의 토크나이저와 비교한 뒤 적용 결정을 정리합니다.

## 1) hnet 토크나이저 분석

hnet에는 `hnet/utils/tokenizers.py`에 **ByteTokenizer**가 있습니다.

- **방식**: UTF-8 인코딩 결과를 그대로 바이트 단위로 토큰화
- **vocab_size**: 256
- **특수 토큰**:
  - `bos_idx = 254`
  - `eos_idx = 255`
- **출력 포맷**: `encode(seqs: list[str]) -> list[{"input_ids": np.ndarray(dtype=np.uint8)}]`

핵심 아이디어는 “텍스트를 UTF-8 바이트 시퀀스로 변환하고(0~255), BOS/EOS를 특정 바이트 값으로 prefix/suffix로 추가”하는 것입니다.

UTF-8 표준상 0xFE(254), 0xFF(255) 바이트는 정상적인 UTF-8 인코딩 결과로는 등장하지 않으므로(유효한 UTF-8 스트림에는 포함되지 않음), BOS/EOS로 예약하기에 안전한 값입니다.

## 2) recpre(asdasdasd) 토크나이저 분석

본 저장소의 토크나이저는 `recpre/tokenizer.py`의 `Tokenizer` 클래스로, 기본적으로 **Hugging Face 토크나이저(Tokenizer JSON / AutoTokenizer)** 를 로드해 사용합니다.

- **방식**: BPE/SentencePiece 등(체크포인트 디렉토리에 있는 `tokenizer.json` 기반)
- **장점**: 짧은 시퀀스 길이(=compute 효율), 챗 템플릿(`apply_chat_template`) 등 HF 생태계와 호환
- **단점**: 토크나이저 파일/체크포인트 경로가 없으면 초기화가 실패할 수 있고(환경 의존), 외부 파일 의존성이 큼

## 3) 비교 요약

| 항목 | hnet ByteTokenizer | recpre HF Tokenizer |
|---|---|---|
| 토큰 단위 | UTF-8 bytes | 서브워드(BPE/SPM 등) |
| vocab 크기 | 256 | 보통 32k~100k |
| OOV | 없음(모든 텍스트 표현 가능) | 보통 없음(대부분의 modern tokenizer는 OOV-free) |
| 시퀀스 길이 | **길어짐**(특히 CJK/이모지/코드) | **짧아짐**(학습/추론 효율 유리) |
| HF 호환(채팅 템플릿 등) | 제한적(직접 구현 필요) | 매우 좋음 |
| 이식성/의존성 | 매우 좋음(파일 불필요) | 토크나이저 파일 필요 |

## 4) 적용 결정 (선택된 토크나이저)

본 저장소의 목적(대규모 LM 학습/평가/서빙)과 기존 코드(특히 HF 생태계 연동)를 고려하면, **기본 선택은 기존 Hugging Face 기반 토크나이저가 더 적합**합니다.

다만, hnet의 ByteTokenizer는 아래와 같은 장점이 있어 “옵션/폴백(fallback)”으로 추가하는 것이 유의미합니다.

- 토크나이저 파일이 없는 환경에서도 동작(로컬 개발/CI/단위 실행 편의)
- 완전한 문자 커버리지(임의의 UTF-8 문자열을 언제나 토큰화 가능)

따라서 본 저장소에는 **기존 HF 토크나이저를 유지하면서, hnet ByteTokenizer를 옵션으로 추가**했습니다.

## 5) 코드 반영 내용

`recpre/tokenizer.py`에 다음 변경이 포함됩니다.

1. hnet의 ByteTokenizer를 기반으로 한 `_ByteTokenizer` 구현 추가
2. `Tokenizer(checkpoint_dir="byte")` (또는 `byte-level`, `bytes`, `bytelevel`)로 byte 토크나이저 선택 가능
3. 토크나이저 경로가 없거나 HF 로딩 실패 시(`broken_state_load_fallback=True`), **byte 토크나이저로 폴백**
4. HF 토크나이저 인코딩 시 `add_special_tokens=False`를 강제하여 wrapper의 `bos/eos` 옵션과 중복되지 않도록 개선

Byte 토크나이저는 본 저장소의 dataloader에서 패딩이 필요할 수 있어, hnet에 없던 PAD 토큰을 추가로 정의했습니다.

- `pad_token_id = 253`
- `bos_token_id = 254`
- `eos_token_id = 255`

(UTF-8 인코딩 결과에 등장하지 않는 값 영역을 활용)

## 6) 사용 방법

```python
from recpre.tokenizer import Tokenizer

# HF tokenizer (기존 방식)
tok = Tokenizer("/path/to/tokenizer_dir")

# Byte tokenizer
byte_tok = Tokenizer("byte")
ids = byte_tok.encode("안녕하세요", bos=True, eos=True)
text = byte_tok.decode(ids, skip_special_tokens=True)
```

주의:
- Byte 토크나이저는 HF chat template 기능(`tokenizer.processor.apply_chat_template`)을 지원하지 않습니다.
  해당 기능이 필요한 데이터 파이프라인에서는 HF 토크나이저를 사용해야 합니다.
