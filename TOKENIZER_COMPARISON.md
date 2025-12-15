# Tokenizer 비교 분석: 기존(asdasdasd) vs H-Net(goombalab/hnet)

## 1) 분석 대상

### A. 기존 토크나이저(현재 저장소: `recpre/tokenizer.py`의 기존 구현)
- **형태**: Hugging Face `AutoTokenizer` / `PreTrainedTokenizerFast` 래퍼
- **로딩 방식**:
  - 로컬 `tokenizer.json` 존재 시 로드
  - 없으면 `huggingface_hub.hf_hub_download()`로 원격에서 다운로드 시도
- **장점**
  - BPE/SentencePiece 계열(실제 파일에 의존)로 **토큰 효율(짧은 시퀀스)**이 좋음
  - Chat template, special token 관리 등 **Transformers 생태계 호환성**이 높음
- **단점**
  - 토크나이저 파일/리포지토리 의존(경로/권한/네트워크 문제 시 실행 불가)
  - 실행 환경에 따라 다운로드/캐시 정책이 달라 **재현성/운영 안정성**이 떨어질 수 있음
  - 토크나이저가 바뀌면 vocab/special token 구성이 바뀌어 **실험 통제가 어려움**

### B. H-Net 토크나이저(`goombalab/hnet`: `hnet/utils/tokenizers.py`)
- **형태**: `ByteTokenizer` (UTF-8 **바이트 단위 토크나이저**)
- **동작**: 텍스트를 UTF-8로 인코딩한 바이트 스트림을 그대로 token id로 사용
- **vocab**: 256 (0~255)
  - H-Net 구현은 254(BOS), 255(EOS)를 사용
  - UTF-8에서 0xFE/0xFF는 등장하지 않기 때문에 sentinel로 안전
- **장점**
  - 외부 파일/다운로드 없이 동작 → **운영 안정성/재현성**이 매우 높음
  - 어떤 언어/문자에도 OOV 없이 표현 가능 → **호환성(멀티링구얼/이모지/특수문자/코드)**이 뛰어남
  - 구현이 단순하여 디버깅/이식/런타임 오버헤드가 낮음
- **단점**
  - 서브워드 토크나이저 대비 토큰 수가 늘어 **시퀀스가 길어질 수 있음**
  - Transformers의 풍부한 tokenizer 기능(chat template, added tokens, normalize 등)은 기본 제공되지 않음

## 2) 비교 결과 (성능/품질/호환성)

### 성능(속도/운영)
- **H-Net(ByteTokenizer)**: 파일/네트워크 의존이 없고, 인코딩이 단순(UTF-8 bytes)하여 **운영 안정성 및 재현성**이 우수
- **기존(HF 기반)**: 토크나이저 파일과 다운로드에 의존하여 환경 문제에 취약

### 품질(토큰 효율/모델링 관점)
- **기존(HF 기반)**: 일반적으로 토큰 효율이 좋아(짧은 시퀀스) 모델 효율/품질에 유리할 가능성이 큼
- **H-Net(ByteTokenizer)**: 토큰 수 증가로 학습/추론 비용이 커질 수 있으나, 텍스트를 손실 없이 표현하고 OOV가 없어서 데이터/언어 범용성이 좋음

### 호환성(코드/데이터 파이프라인)
- **H-Net(ByteTokenizer)**: 어떤 텍스트에도 동일하게 동작하며, tokenizer 파일이 필요 없어 데이터 파이프라인이 단순해짐
- **기존(HF 기반)**: HF 도구들과의 호환성이 좋지만, 토크나이저 리소스 관리가 필요

## 3) 선택 결정

본 티켓의 요구사항(토크나이저 다운로드/분석 후 더 나은 쪽을 선택하여 통합, 기존 토크나이저 완전 제거)에 따라,
**운영 안정성/재현성/범용성(언어·문자 호환성)**을 우선하는 기준으로 **H-Net ByteTokenizer를 채택**했습니다.

> 주의: ByteTokenizer는 토큰 수가 증가할 수 있으므로, 동일 block size에서 실제 텍스트 길이가 줄어드는 트레이드오프가 있습니다.

## 4) 저장소 적용 내용

- 기존 Hugging Face 기반 토크나이저 구현을 제거하고, H-Net 스타일의 **byte-level 토크나이저로 교체**
  - 파일: `recpre/tokenizer.py`
- chat template 관련 로직은 Transformers 의존 대신, 저장소 내부 토크나이저 API를 사용하도록 정리
  - 파일: `recpre/data_loading_utils.py`
- padding id는 학습 손실 무시에 바로 사용 가능하도록 `-100`(PyTorch/Transformers 관례)로 설정
  - 입력 텐서에서 pad는 이후 `eos_id`로 치환되는 기존 파이프라인과 호환

