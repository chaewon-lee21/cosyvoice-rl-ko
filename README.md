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

## 학습 재현

여기부터는 모델을 직접 다시 학습해 보려는 사람을 위한 내용이다. 합성만 해 볼 때는 필요 없다. `npm run <이름>` 은 `scripts/` 의 같은 일을 하는 스크립트를 부른다 (`package.json` 에 대응이 적혀 있다).

모든 설정은 `.env` 한 파일로 제어한다. 키 전체와 설명은 [.env.example](.env.example) 에 있다.

### 1. 데이터

```bash
.venv/bin/python scripts/prepare_cv3_train.py   # CV3-Eval zero_shot_ko 의 50–249, 260–499 행 → 참조 클립 440개 + 문장 440개
npm run data                                    # 정제, 음성 토큰 추출, 화자별 말속도 보정
```

0–49 행은 평가용이라 학습에 쓰지 않는다. 자기 데이터로 학습하려면 `data/reference/` 에 3~30 초 클립(`.wav` + 같은 이름의 `.txt` 전사)을, `data/prompts.txt` 에 학습 문장을 한 줄에 하나씩 넣는다.

### 2. LM GRPO

`.env.example` 의 기본값이 최종 모델을 학습한 설정이다. 원본 CosyVoice 기본값과 다른 주요 항목은 아래와 같다.

| 키 | 값 | 뜻 |
|---|---|---|
| `GRPO_GROUP_SIZE` / `GRPO_BATCH_PROMPTS` | `8` / `2` | 문장당 샘플 수 / 스텝당 문장 수 |
| `GRPO_STEPS` | `3000` | 4000 스텝은 과최적화였다 |
| `GRPO_KL_BETA` | `0.04` | 원본 LM 에 대한 KL 제약 |
| `REWARD_SIM_MODELS` | `campp` | 화자 유사도 보상 모델 |
| `REWARD_CER_WEIGHT` | `2.0` | 명료도 보상 가중 |
| `REWARD_CER_GATE_THRESHOLD` | `0.15` | CER 이 이 값을 넘으면 화자 유사도 보상을 0 으로 |
| `REWARD_MOS_ENABLED` | `false` | 켜려면 `uv sync --extra utmosv2` 가 필요하다 |
| `EVAL_SET` | `cv3:zero_shot_ko` | 평가 세트 (0–49 행) |

```bash
npm run grpo                # → outputs/grpo/<TARGET_SPEAKER_NAME>/{adapter,merged,reward_log.jsonl}
npm run grpo -- --resume    # GRPO_STEPS 를 올린 뒤 마지막 체크포인트에서 이어서 학습
```

RTX 3090 한 장에서 스텝당 약 1 분이었다. 학습 중에는 `EVAL_EVERY_STEPS` 마다 고정 문장을 같은 시드로 합성해 `outputs/grpo/<이름>/progress/` 에 저장하고, 끝나면 문장 × 스텝 표로 들어 볼 수 있는 `index.html` 을 만든다.

### 3. flow DiffRO

```bash
uv sync --extra dev --extra ecapa --extra flow-diffro   # onnx2torch: CAM++ 를 미분 가능하게 변환
npm run cache-tokens      # 원본 LM 으로 토큰을 한 번 샘플링해 캐시
npm run flow-diffro       # → outputs/flow_diffro/base_k0/lora_last.pt
.venv/bin/python scripts/merge_flow_lora.py --lora outputs/flow_diffro/base_k0/lora_last.pt --out outputs/flow_diffro/base_k0/flow_merged.pt
```

### 4. 평가

```bash
npm run eval -- --conditions base,grpo,best_of_n                           # 원본 / LM GRPO / 4개 중 선택
npm run eval -- --conditions flow,combined --flow-lora <lora_last.pt>      # flow 만 / LM + flow
```

결과는 `outputs/eval/<이름>/results.md` 에 표로 나온다. 평가에는 보상에 쓰지 않은 화자 인식 모델(`EVAL_SV_MODEL_HELDOUT`)을 쓰고, 보상용 모델과 겹치면 설정 로드에서 실패한다.

### 스모크 테스트

참조 클립 하나(`data/reference/xxx.wav` + `xxx.txt`)와 모델이 준비되면, GRPO 2 스텝을 끝까지 돌려 본다.

```bash
npm run smoke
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
