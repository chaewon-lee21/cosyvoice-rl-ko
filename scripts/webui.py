"""Browser UI: drop a reference clip, type Korean text, get speech in that voice.

  npm run webui            → http://<host>:7860
  npm run webui -- --port 8080 --share   (--share gives a temporary public gradio link)
  npm run webui -- --gpu 0               (default: GPU 1 on multi-GPU machines, else GPU 0)
  npm run webui -- --idle-unload-min 0   (default 15: free the GPU after 15 idle minutes; models reload on next request)

Same Synthesizer as `npm run tts`, loaded once per server; final and base are both available for A/B.
"""
from __future__ import annotations

import argparse
import re
import sys
import threading
import time
from pathlib import Path

import gradio as gr
import soundfile as sf

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.tts import INFER_GPU, LM_CHOICES, Synthesizer  # noqa: E402
from src.data.clean_ref import describe  # noqa: E402

OUT = Path("outputs/webui")
syn: Synthesizer | None = None
GPU = INFER_GPU
MODELS = ["final", "base", *[k for k in LM_CHOICES if k != "final"]]  # one output player each
IDLE_UNLOAD_MIN = 15  # free the GPU after this many idle minutes; reload on next request
_last_use = time.time()
_lock = threading.Lock()


def _syn() -> Synthesizer:
    global syn, _last_use
    with _lock:
        _last_use = time.time()
        if syn is None:
            syn = Synthesizer(gpu=GPU)
        return syn


def _idle_unloader():
    global syn
    import gc

    import torch

    while True:
        time.sleep(60)
        with _lock:
            if syn is not None and IDLE_UNLOAD_MIN > 0 and time.time() - _last_use > IDLE_UNLOAD_MIN * 60:
                syn = None
                gc.collect()
                torch.cuda.empty_cache()
                print(f"[webui] idle {IDLE_UNLOAD_MIN} min -> models unloaded, GPU freed", flush=True)


def run(ref_audio, ref_text, ref_lang, clean, text, models, n, seed, quant):
    import numpy as np

    if not ref_audio:
        raise gr.Error("참조 음성이 없습니다. 파일을 올리거나, 녹음했다면 정지 버튼을 눌러 파형이 보인 뒤에 합성을 눌러 주세요.")
    texts = [l.strip() for l in (text or "").splitlines() if l.strip()]
    if not texts:
        raise gr.Error("읽을 문장을 입력해 주세요.")
    if not models:
        raise gr.Error("모델을 하나 이상 선택해 주세요.")
    s = _syn()
    s.set_quant(quant)
    t0 = time.time()
    ref, ref_text_used = s.reference(ref_audio, ref_text, ref_lang, clean=bool(clean))
    seed_v = int(seed) if seed not in (None, "", 0) else None
    OUT.mkdir(parents=True, exist_ok=True)
    stamp = time.strftime("%m%d_%H%M%S")
    outputs, lines = {}, []
    for m in MODELS:  # selected models in display order, same reference and seed; each gets its own player
        if m not in models:
            continue
        wavs = []
        for i, (t, (wav, info)) in enumerate(zip(texts, s.synth(ref, ref_text_used, texts, m, int(n), seed_v))):
            slug = re.sub(r"[^\w가-힣]+", "_", t)[:20].strip("_")
            p = OUT / f"{stamp}_{ref.ref_id}_{m}_{i:02d}_{slug}.wav"
            sf.write(str(p), wav, s.sample_rate)
            wavs.append(wav)
            lines.append(f"[{m}] {i+1}. {info['duration']:.1f}s · {info['tokens']} tok (후보 {info['candidates']}, 기대 ~{info['expected']}) → {p}")
        gap = np.zeros(int(0.4 * s.sample_rate), dtype="float32")
        joined = np.concatenate(sum(([w, gap] for w in wavs), [])[:-1]) if len(wavs) > 1 else wavs[0]
        outputs[m] = (s.sample_rate, joined)
    info = (f"LM 정밀도: {s.quant or 'bf16'} · flow: {s.flow_mode}\n{describe(s.last_clean)}\n참조 전사 ({ref_lang}): {ref_text_used}\n"
            + "\n".join(lines) + f"\n{time.time()-t0:.1f}s")
    return [outputs.get(m) for m in MODELS] + [info]


def build():
    with gr.Blocks(title="CosyVoice-RL 한국어 음성 합성") as demo:
        gr.Markdown("## CosyVoice-RL 한국어 음성 합성\n참조 음성(3~30초, 한 사람)을 올리고 문장을 입력하면 그 목소리로 읽어 줍니다. "
                    "**final** = 한국어 GRPO LM(3000 스텝) + DiffRO flow, **base** = 원본 CosyVoice2-0.5B.")
        with gr.Row():
            with gr.Column():
                ref_audio = gr.Audio(label="참조 음성 (업로드 또는 녹음 — 녹음은 정지를 눌러야 등록됨)", type="filepath", sources=["upload", "microphone"])
                with gr.Row():
                    ref_text = gr.Textbox(label="참조 음성의 전사 (비우면 Whisper 자동 전사)", lines=2, scale=3)
                    ref_lang = gr.Dropdown(["ko", "auto"], value="ko", label="참조 음성 언어 (자동 전사용)", scale=1)
                clean = gr.Checkbox(value=True, label="참조 음성 정리 (앞뒤 잡음·무음 제거, 30초 제한, 음량 정규화)")
                text = gr.Textbox(label="읽을 문장 (여러 줄이면 한 줄씩 합성)", lines=4, value="안녕하세요, 만나서 반갑습니다.")
                models = gr.CheckboxGroup(MODELS, value=["final"], label="모델 (고른 것 전부 합성, 같은 참조·시드)")
                with gr.Row():
                    n = gr.Slider(1, 8, value=4, step=1, label="후보 수 (길이 기준 선택)")
                    seed = gr.Number(value=0, label="시드 (0 = 기본)", precision=0)
                    quant = gr.Dropdown(["none", "nf4"], value="none", label="LM 정밀도 (nf4 = 4bit)")
                btn = gr.Button("합성", variant="primary")
            with gr.Column():
                outs = [gr.Audio(label=f"결과: {m}", type="numpy") for m in MODELS]
                info = gr.Textbox(label="정보", lines=10)
        btn.click(run, [ref_audio, ref_text, ref_lang, clean, text, models, n, seed, quant], outs + [info])
    return demo


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="0.0.0.0")
    ap.add_argument("--port", type=int, default=7860)
    ap.add_argument("--share", action="store_true")
    ap.add_argument("--auth", default=None, help="user:password required to open the page")
    ap.add_argument("--preload", action="store_true", help="load models at startup instead of on first request")
    ap.add_argument("--gpu", type=int, default=INFER_GPU, help="physical GPU for inference; -1 = follow .env")
    ap.add_argument("--idle-unload-min", type=int, default=IDLE_UNLOAD_MIN, help="unload models after N idle minutes (0 = never)")
    a = ap.parse_args()
    GPU = a.gpu
    IDLE_UNLOAD_MIN = a.idle_unload_min
    threading.Thread(target=_idle_unloader, daemon=True).start()
    if a.preload:
        _syn()
    build().queue(default_concurrency_limit=1).launch(server_name=a.host, server_port=a.port, share=a.share, auth=tuple(a.auth.split(":", 1)) if a.auth else None)
