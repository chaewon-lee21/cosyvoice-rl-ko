# cosyvoice-rl-ko

- 제로샷 TTS 모델 **CosyVoice2-0.5B 를 강화학습으로 파인튜닝**한 프로젝트
- 목표: 한국어 참조 음성으로 한국어 문장을 읽을 때의 발음 명료도와 화자 유사도 개선
- 구성: 학습 코드, 학습된 가중치, 바로 실행 가능한 합성 코드
- **LM**: GRPO 로 학습. 보상은 화자 유사도, 명료도(1 − CER), 길이 벌점
- **flow**: 화자 유사도를 미분 가능 경로로 역전파하는 DiffRO 로 학습
- 두 단계 모두 LoRA(r16)만 학습, 보코더(HiFT)는 고정
- 실험 과정과 수치의 상세 내용: [docs/results.md](docs/results.md)
- 발표 보고서 (슬라이드 22장): [docs/RL기반_한국어_TTS_파인튜닝_보고서.pptx](docs/RL기반_한국어_TTS_파인튜닝_보고서.pptx)

## 결과

- 평가 데이터: 학습에 쓰지 않은 화자의 참조 클립 50개 (CV3-Eval `zero_shot_ko`)
- 시드 4개(42 / 43 / 44 / 1986) 평균. 공개 가중치로 2026-12-08 에 다시 측정한 값
- 발음 파탄: CER 이 0.2 를 넘는 문장 수
- 화자 유사도: 보상에 쓰지 않은 화자 인식 모델(ECAPA)로 측정

| 모델 | 화자 유사도 ↑ | CER ↓ | 발음 파탄 / 50문장 ↓ |
|---|---|---|---|
| CosyVoice2-0.5B 원본 | 0.703 | 0.069 | 1.0 |
| LM GRPO | 0.718 | 0.049 | 0.25 |
| **LM GRPO + flow DiffRO (이 저장소의 `final`)** | **0.738** | **0.049** | **0.5** |

## 공개 가중치

- 위치: GitHub Release `weights-v1`
- 설치 시 자동 다운로드. 따로 받으려면 `scripts/fetch_weights.sh` 실행
- 저장 위치: `weights/`

| 파일 | 내용 | 받은 뒤 위치 |
|---|---|---|
| `lm_ko_grpo3000.tar` | 원본 LM 에 한국어 GRPO 3000 스텝 LoRA 를 병합한 정책 (`Qwen2ForCausalLM` 형식) | `weights/lm_ko_grpo3000/` |
| `flow_lora_diffro.pt` | flow LoRA, DiffRO 2000 스텝 | `weights/flow_lora_diffro.pt` |
| `flow_merged.pt` | 위 LoRA 를 원본 `flow.pt` 에 미리 병합한 것 | `weights/flow_merged.pt` |

- `flow_lora_diffro.pt` 와 `flow_merged.pt` 는 같은 모델의 두 형태
- 합성 스크립트는 `flow_merged.pt` 가 있으면 그것을 사용, 없으면 원본 flow 에 LoRA 를 얹음
- `flow_merged.pt` 는 원본 `flow.pt` 와 키가 같은 state dict. CosyVoice2-0.5B 모델 폴더의 `flow.pt` 자리에 그대로 넣어 사용 가능

### 원본 모델

- 원본 CosyVoice2-0.5B 는 이 저장소에 미포함. 설치 스크립트가 아래 출처에서 다운로드
  - 모델: Hugging Face [`FunAudioLLM/CosyVoice2-0.5B`](https://huggingface.co/FunAudioLLM/CosyVoice2-0.5B) (Apache-2.0)
  - 코드: [`FunAudioLLM/CosyVoice`](https://github.com/FunAudioLLM/CosyVoice) (Apache-2.0), 커밋 `074ca6dc` 에 고정
- 원본 그대로 사용: HiFT 보코더, 음성 토크나이저, CAM++ 화자 임베딩 모델, 텍스트 토크나이저, 설정 파일
- 기준선 비교와 재학습에는 원본 LM 과 flow 도 필요
- `lm_ko_grpo3000` 과 `flow_merged.pt` 는 원본 가중치에 LoRA 를 병합한 파생물

## 실행 방법

- 필요 환경: Linux, NVIDIA GPU, `git`, [`uv`](https://docs.astral.sh/uv/). 테스트 실행에는 `npm` 도 필요
- 확인한 환경: RTX 4090, NVIDIA 드라이버 550.144
- 디스크 여유: 40 GB 정도

### 1. 설치

```bash
git clone https://github.com/chaewon-lee21/cosyvoice-rl-ko.git
cd cosyvoice-rl-ko
scripts/setup_env.sh
```

- Python 환경, CosyVoice 소스, 원본 모델, 학습된 가중치를 한 번에 설치
- `[setup] done.` 이 나오면 완료
- 중간에 끊기면 같은 명령 재실행

### 2. 합성

- 준비물: 따라 할 목소리가 담긴 한국어 녹음 (`wav`, 6~15 초, 한 사람, 조용한 환경)

```bash
scripts/tts.sh --ref my_voice.wav --ref-lang ko --text "안녕하세요, 만나서 반갑습니다." --out out/
```

- 결과: `out/` 폴더에 24 kHz `wav` 로 저장
- 그 밖의 옵션: `scripts/tts.sh --help`

| 옵션 | 뜻 |
|---|---|
| `--ref` | 참조 음성 파일 |
| `--ref-text` | 참조 음성에서 말한 내용. 생략 시 자동 전사. 전사가 틀리면 결과가 나빠지므로 직접 입력 권장 |
| `--text` / `--text-file` | 읽을 문장 (여러 번 줄 수 있음) / 한 줄에 한 문장인 파일 |
| `--model` | `final` (학습된 모델, 기본) 또는 `base` (원본 모델) |
| `--gpu` | 사용할 GPU 번호 |

### 3. 웹 화면

```bash
scripts/webui.sh      # http://<서버주소>:7860
```

- 7860 포트를 이미 쓰고 있으면 `scripts/webui.sh --port 7871` 처럼 다른 포트 지정

- 브라우저에서 참조 음성 업로드 또는 녹음 → 문장 입력 → **합성** 클릭
- `final` 과 `base` 를 함께 고르면 나란히 비교 청취 가능

### 문제가 생겼을 때

| 증상 | 해결 |
|---|---|
| `final LM not found` | `scripts/fetch_weights.sh` 로 가중치 재다운로드 |
| `CUDA out of memory` | `nvidia-smi` 로 여유 있는 GPU 를 찾아 `--gpu <번호>` 로 지정 |
| 결과가 너무 길거나 엉뚱함 | `--ref-text` 에 참조 음성의 정확한 내용 입력 |

## 학습

- 설정은 `.env` 한 파일로 제어. 기본값이 최종 모델을 학습한 설정
- 각 키의 뜻: [.env.example](.env.example)
- 방법과 설정의 근거: [docs/results.md](docs/results.md)

```bash
.venv/bin/python scripts/prepare_cv3_train.py   # 학습 데이터 받기 (참조 클립 440개 + 문장 440개)
scripts/prepare_data.sh                         # 전처리
scripts/train_grpo.sh                           # LM GRPO → outputs/grpo/<이름>/merged
uv sync --extra dev --extra ecapa --extra flow-diffro
scripts/cache_tokens.sh && scripts/flow_diffro.sh   # flow DiffRO → outputs/flow_diffro/base_k0/lora_last.pt
scripts/eval.sh --conditions base,grpo          # 평가 → outputs/eval/<이름>/results.md
```

## 테스트

- 모델 없이 CPU 에서 실행 가능
- 작은 랜덤 Qwen2 정책으로 TRL `GRPOTrainer` 2 스텝을 실제로 돌리는 테스트 포함

```bash
npm test
```

## 저장소 구조

```
.env.example   pyproject.toml   package.json (npm run 래퍼)
docs/              결과 문서 (results.md) · 발표 보고서 (pptx)
src/config.py      .env 로드·검증 — 유일한 설정 진입점
src/backbone/      토큰 어휘 · llm.pt ↔ HF 변환 · flow/hift 런타임 · 정책 로드
src/rewards/       화자 유사도 · ASR CER · MOS · 운율 · 길이 벌점 · 집계 · 미분 가능 CAM++
src/data/          참조 클립 정제·전사·보정 · 데이터셋
src/train/         rollout · GRPO · SFT · flow DiffRO · flow SFT
src/eval/          지표 · 평가 실행 · 청취 페이지
scripts/           설치 · 다운로드 · 학습/평가 실행 · tts · webui · flow 병합
tests/             단위·통합 테스트
```

## 알려진 제약

- 샘플링은 CosyVoice 의 nucleus + RAS 를 수동 루프로 옮긴 것 (`src/train/rollout.py`). HF `generate` 로 바꾸면 한국어에서 절반가량이 최대 길이까지 폭주
- CosyVoice 네이티브 추론(`cosyvoice.inference_zero_shot`)은 이 환경(transformers 5.x)에서 정상 동작하지 않음. 모든 합성은 HF 정책 경로 사용
- Whisper 는 수를 숫자로 전사. 문장에 "열 시" 같은 한글 수사가 있으면 "10시" 로 전사돼 CER 상승. 학습 문장은 숫자 표기로 쓰거나 수사를 피할 것
- 학습 시 GPU 메모리 사용량이 큼. 보상 모델(flow, HiFT, 화자 인식, Whisper)을 올린 GPU 에 16 GB 가 남아 있어도 `REWARD_BATCH_SIZE=8` 에서는 Whisper 가 메모리 부족으로 중단됨
  - GPU 를 다른 작업과 나눠 쓴다면 `REWARD_BATCH_SIZE` 를 낮추고 `DEVICE` 와 `REWARD_DEVICE` 를 서로 다른 GPU 로 지정
- `DEVICE` / `REWARD_DEVICE` 는 물리 GPU 번호. `scripts/*.sh` 가 이 값으로 `CUDA_VISIBLE_DEVICES` 를 내보내므로, 래퍼 없이 `python -m src.train.grpo` 를 직접 실행하면 지정이 무시됨
- CosyVoice3 변환 코드는 있으나 실제 체크포인트로 검증하지 않음
- flow 단계 GRPO(`RL_TARGET_STAGE=flow`)와 멀티 프로세스 학습은 미구현

## 기여자

| 이름 | GitHub |
|---|---|
| Seonyeop Kim | [@molamoly](https://github.com/molamoly) |
| Yoomin Kim | [@yoominkimblue](https://github.com/yoominkimblue) |
| ChaeWon Lee | [@chaewon-lee21](https://github.com/chaewon-lee21) |

## 라이선스와 출처

- 코드와 공개 가중치: **Apache License 2.0** 으로 배포
- 전문은 [LICENSE](LICENSE), 출처 고지는 [NOTICE](NOTICE)
- 이 저장소는 여러 음성 실험을 함께 담고 있던 비공개 저장소에서 한국어 TTS 부분만 분리한 것
- 학습된 LM 과 병합된 flow 는 CosyVoice2-0.5B (FunAudioLLM, Apache-2.0) 의 가중치를 수정한 파생물
- 이 프로젝트가 쓰는 다른 모델과 데이터의 라이선스는 아래 표 참고

| 대상 | 라이선스 |
|---|---|
| CosyVoice 코드·가중치 (FunAudioLLM) | Apache-2.0 |
| TRL, transformers, peft | Apache-2.0 |
| Whisper | Apache-2.0 |
| ECAPA (speechbrain) | Apache-2.0 |
| WavLM-SV (UniSpeech) | CC BY-SA 3.0 |
| UTMOSv2 | MIT |
| CV3-Eval, Zeroth-Korean, FLEURS | 각 데이터셋의 라이선스 (Zeroth-Korean, FLEURS 는 CC BY 4.0) |
