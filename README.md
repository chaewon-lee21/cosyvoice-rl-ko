# cosyvoice-rl-ko

제로샷 TTS 모델 **CosyVoice2-0.5B 를 강화학습으로 미세조정**해, 한국어 참조 음성으로 한국어 문장을 읽을 때의 발음 명료도와 화자 유사도를 개선한 프로젝트다. 학습 코드, 학습된 가중치, 바로 실행해 볼 수 있는 합성 코드를 담았다.

- **LM** 은 GRPO 로 학습한다. 보상은 화자 유사도, 명료도(1 − CER), 길이 벌점이다.
- **flow** 는 화자 유사도를 미분 가능 경로로 역전파하는 DiffRO 로 학습한다.
- 두 단계 모두 LoRA(r16)만 학습하고, 보코더(HiFT)는 고정한다.

실험 과정과 수치의 자세한 내용은 [docs/results.md](docs/results.md) 에 있다.

## 결과

학습에 쓰지 않은 화자의 참조 클립 50개(CV3-Eval `zero_shot_ko`)로 평가했다. 시드 4개 평균이고, 화자 유사도는 보상에 쓰지 않은 화자 인식 모델(ECAPA)로 쟀다.

| 모델 | 화자 유사도 ↑ | CER ↓ | 발음 파탄 / 50문장 ↓ |
|---|---|---|---|
| CosyVoice2-0.5B 원본 | 0.708 | 0.063 | 2.0 |
| LM GRPO | 0.721 | 0.049 | 0.2 |
| **LM GRPO + flow DiffRO (이 저장소의 `final`)** | **0.737** | **0.046** | **0.2** |

## 공개 가중치

GitHub Release `weights-v1` 에 있다. 설치할 때 자동으로 받고, 따로 받으려면 `scripts/fetch_weights.sh` 를 실행한다. `weights/` 아래에 놓인다.

| 파일 | 내용 | 받은 뒤 위치 |
|---|---|---|
| `lm_ko_grpo3000.tar` | 원본 LM 에 한국어 GRPO 3000 스텝 LoRA 를 병합한 정책 (`Qwen2ForCausalLM` 형식) | `weights/lm_ko_grpo3000/` |
| `flow_lora_diffro.pt` | flow LoRA, DiffRO 2000 스텝 | `weights/flow_lora_diffro.pt` |
| `flow_merged.pt` | 위 LoRA 를 원본 `flow.pt` 에 미리 병합한 것 | `weights/flow_merged.pt` |

`flow_lora_diffro.pt` 와 `flow_merged.pt` 는 같은 모델의 두 형태다. 합성 스크립트는 `flow_merged.pt` 가 있으면 그것을 쓰고, 없으면 원본 flow 에 LoRA 를 얹는다. `flow_merged.pt` 는 원본 `flow.pt` 와 키가 같은 state dict 라서, CosyVoice2-0.5B 모델 폴더의 `flow.pt` 자리에 그대로 넣어 쓸 수도 있다.

### 원본 모델

원본 CosyVoice2-0.5B 는 이 저장소에 들어 있지 않다. 설치 스크립트가 아래 출처에서 받는다. HiFT 보코더, 음성 토크나이저, CAM++ 화자 임베딩 모델, 텍스트 토크나이저, 설정 파일은 원본을 그대로 쓰고, 기준선 비교와 재학습에는 원본 LM 과 flow 도 필요하다.

- 모델: Hugging Face [`FunAudioLLM/CosyVoice2-0.5B`](https://huggingface.co/FunAudioLLM/CosyVoice2-0.5B) (Apache-2.0)
- 코드: [`FunAudioLLM/CosyVoice`](https://github.com/FunAudioLLM/CosyVoice) (Apache-2.0), 커밋 `074ca6dc` 에 고정

`lm_ko_grpo3000` 과 `flow_merged.pt` 는 원본 가중치에 LoRA 를 병합한 파생물이다.

## 실행 방법

필요한 것: Linux, NVIDIA GPU (드라이버 570 이상), `git`, [`uv`](https://docs.astral.sh/uv/). 디스크는 40 GB 쯤 여유를 둔다.

### 1. 설치

```bash
git clone https://github.com/chaewon-lee21/cosyvoice-rl-ko.git
cd cosyvoice-rl-ko
scripts/setup_env.sh
```

Python 환경, CosyVoice 소스, 원본 모델, 학습된 가중치를 한 번에 받는다. `[setup] done.` 이 나오면 끝이다. 중간에 끊기면 같은 명령을 다시 실행한다.

### 2. 합성

따라 할 목소리가 담긴 한국어 녹음(`wav`, 6~15 초, 한 사람, 조용한 환경)을 준비해 실행한다.

```bash
scripts/tts.sh --ref my_voice.wav --ref-lang ko --text "안녕하세요, 만나서 반갑습니다." --out out/
```

결과는 `out/` 폴더에 24 kHz `wav` 로 저장된다.

| 옵션 | 뜻 |
|---|---|
| `--ref` | 참조 음성 파일 |
| `--ref-text` | 참조 음성에서 말한 내용. 생략하면 자동으로 받아쓴다. 받아쓰기가 틀리면 결과가 나빠지므로 직접 넣는 편이 안전하다 |
| `--text` / `--text-file` | 읽을 문장 (여러 번 줄 수 있음) / 한 줄에 한 문장인 파일 |
| `--model` | `final` (학습된 모델, 기본) 또는 `base` (원본 모델) |
| `--gpu` | 사용할 GPU 번호 |

그 밖의 옵션은 `scripts/tts.sh --help` 로 본다.

### 3. 웹 화면

```bash
scripts/webui.sh      # http://<서버주소>:7860
```

브라우저에서 참조 음성을 올리거나 녹음하고, 문장을 적고, **합성** 을 누른다. `final` 과 `base` 를 함께 고르면 나란히 비교해 들을 수 있다.

### 문제가 생겼을 때

| 증상 | 해결 |
|---|---|
| `final LM not found` | `scripts/fetch_weights.sh` 로 가중치를 다시 받는다 |
| `CUDA out of memory` | `nvidia-smi` 로 여유 있는 GPU 를 찾아 `--gpu <번호>` 로 지정한다 |
| 결과가 너무 길거나 엉뚱하다 | `--ref-text` 에 참조 음성의 정확한 내용을 넣는다 |

## 학습

설정은 `.env` 한 파일로 제어하고, 기본값이 최종 모델을 학습한 설정이다. 각 키의 뜻은 [.env.example](.env.example), 방법과 설정의 근거는 [docs/results.md](docs/results.md) 에 있다.

```bash
.venv/bin/python scripts/prepare_cv3_train.py   # 학습 데이터 받기 (참조 클립 440개 + 문장 440개)
scripts/prepare_data.sh                         # 전처리
scripts/train_grpo.sh                           # LM GRPO → outputs/grpo/<이름>/merged
uv sync --extra dev --extra ecapa --extra flow-diffro
scripts/cache_tokens.sh && scripts/flow_diffro.sh   # flow DiffRO → outputs/flow_diffro/base_k0/lora_last.pt
scripts/eval.sh --conditions base,grpo          # 평가 → outputs/eval/<이름>/results.md
```

## 테스트

모델을 받지 않아도 CPU 에서 돈다. 작은 랜덤 Qwen2 정책으로 TRL `GRPOTrainer` 2 스텝을 실제로 돌리는 테스트가 포함돼 있다.

```bash
npm test
```

## 저장소 구조

```
.env.example   pyproject.toml   package.json (npm run 래퍼)   docs/results.md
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

- 샘플링은 CosyVoice 의 nucleus + RAS 를 수동 루프로 옮긴 것이다 (`src/train/rollout.py`). HF `generate` 로 바꾸면 한국어에서 절반가량이 최대 길이까지 폭주한다.
- CosyVoice 네이티브 추론(`cosyvoice.inference_zero_shot`)은 이 환경(transformers 5.x)에서 정상 동작하지 않는다. 모든 합성은 HF 정책 경로로 한다.
- Whisper 는 수를 숫자로 적는다. 문장에 "열 시" 같은 한글 수사가 있으면 "10시" 로 전사돼 CER 이 올라간다. 학습 문장은 숫자 표기로 쓰거나 수사를 피한다.
- 학습은 GPU 메모리를 많이 쓴다. 보상 모델(flow, HiFT, 화자 인식, Whisper)을 올린 GPU 에 16 GB 가 남아 있어도 `REWARD_BATCH_SIZE=8` 에서는 Whisper 가 메모리 부족으로 멈췄다. 다른 작업과 GPU 를 나눠 쓴다면 `REWARD_BATCH_SIZE` 를 낮추고 `DEVICE` 와 `REWARD_DEVICE` 를 서로 다른 GPU 로 둔다.
- `DEVICE` / `REWARD_DEVICE` 는 물리 GPU 번호다. `scripts/*.sh` 가 이 값으로 `CUDA_VISIBLE_DEVICES` 를 내보내므로, 래퍼를 거치지 않고 `python -m src.train.grpo` 를 직접 실행하면 지정이 무시된다.
- CosyVoice3 변환 코드는 있지만 실제 체크포인트로 검증하지 않았다. flow 단계에 GRPO 를 거는 것(`RL_TARGET_STAGE=flow`)과 멀티 프로세스 학습은 구현하지 않았다.

## 기여자

| 이름 | GitHub |
|---|---|
| Seonyeop Kim | [@molamoly](https://github.com/molamoly) |
| Yoomin Kim | [@yoominkimblue](https://github.com/yoominkimblue) |
| ChaeWon Lee | [@chaewon-lee21](https://github.com/chaewon-lee21) |

## 라이선스와 출처

이 저장소의 코드와 공개 가중치는 **Apache License 2.0** 으로 배포한다. 저작권자는 Seonyeop Kim 이다. 전문은 [LICENSE](LICENSE), 출처 고지는 [NOTICE](NOTICE) 에 있다.

이 저장소는 여러 음성 실험을 함께 담고 있던 비공개 저장소에서 한국어 TTS 부분만 분리한 것이다.

학습된 LM 과 병합된 flow 는 CosyVoice2-0.5B (FunAudioLLM, Apache-2.0) 의 가중치를 수정한 파생물이다. 이 프로젝트가 쓰는 다른 모델과 데이터의 라이선스는 아래와 같다.

| 대상 | 라이선스 |
|---|---|
| CosyVoice 코드·가중치 (FunAudioLLM) | Apache-2.0 |
| TRL, transformers, peft | Apache-2.0 |
| Whisper | Apache-2.0 |
| ECAPA (speechbrain) | Apache-2.0 |
| WavLM-SV (UniSpeech) | CC BY-SA 3.0 |
| UTMOSv2 | MIT |
| CV3-Eval, Zeroth-Korean, FLEURS | 각 데이터셋의 라이선스 (Zeroth-Korean, FLEURS 는 CC BY 4.0) |
