"""Phase B/C: DiffRO-style speaker-similarity training of the CosyVoice2 flow (CFM) with LoRA.

Per item (cached tokens + reference + frozen-flow mel `mel_base`):
    frozen encoder  : mu = encoder_proj(encoder(prompt_tokens ++ tokens))          (no grad)
    target          : x1 = [prompt_feat | mel_base]                               (prompt frames are conditioning)
    one-step (k=0)  : t ~ U(T_MIN, T_MAX), y = (1-(1-σ)t) z + t x1, v = est_LoRA(y, t, ...), x1_hat = y + (1-t) v
    k-step   (k>=1) : 10-step Euler with CFG as in inference; grad only through the last k steps
    reward          : cos( CAM++( fbank( HiFT(x1_hat[gen]) ) ), e_ref )            (VocoderSVReward, Phase A route)
    loss            : -cos + λ_anchor * CFM_loss(est_LoRA, x1)  + λ_ref * |x1_hat[gen] - mel_base|_1
CAM++ is the *reward* SV; WavLM-SV is reserved for evaluation (docs/results.md §5).
"""
from __future__ import annotations

import argparse
import json
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from src.backbone.runtime import CosyVoiceRuntime, ReferenceBundle
from src.config import Settings, load_settings
from src.data.loaders import load_references
from src.rewards.mel_to_sv import VocoderSVReward
from src.train.common import set_seed
from src.train.flow_lora import attach_flow_lora, save_flow_lora

T_MIN, T_MAX = 0.3, 0.95  # one-step estimate x1_hat = y + (1-t)v is too noisy near t=0; chosen, not from the paper


def load_cache(cache_dir: Path):
    items = [json.loads(l) for l in (cache_dir / "index.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    listen = [json.loads(l) for l in (cache_dir / "listen.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()] if (cache_dir / "listen.jsonl").exists() else []
    return items, listen


class FlowDiffRO:
    def __init__(self, settings: Settings, runtime: CosyVoiceRuntime, refs: dict[str, ReferenceBundle], cache_dir: Path, out_dir: Path):
        self.s, self.rt, self.refs, self.cache_dir, self.out_dir = settings, runtime, refs, cache_dir, out_dir
        self.dev = runtime.cv.model.device
        self.flow = runtime.cv.model.flow
        self.est = attach_flow_lora(self.flow, settings.FLOW_LORA_RANK)
        if settings.FLOW_INIT_LORA:  # round 2: continue from a trained LoRA
            ck = torch.load(settings.path(settings.FLOW_INIT_LORA), map_location="cpu", weights_only=False)
            missing, unexpected = self.est.load_state_dict(ck["lora"], strict=False)
            assert not unexpected and all("lora_" not in m for m in missing), (unexpected, [m for m in missing if "lora_" in m])
        self.cfm = self.flow.decoder
        self.sigma = float(self.cfm.sigma_min)
        self.cfg_rate = float(self.cfm.inference_cfg_rate)
        self.reward = VocoderSVReward(runtime.cv.model.hift, settings.path(settings.COSYVOICE_MODEL_PATH) / "campplus.onnx", device=str(self.dev),
                                      sv_models=tuple(settings.flow_reward_sv), ecapa_model_id=settings.SV_ECAPA_MODEL_ID,
                                      cache_dir=str(settings.output_dir / "cache"))
        self.opt = torch.optim.AdamW([p for p in self.est.parameters() if p.requires_grad], lr=settings.FLOW_LR, weight_decay=0.0)
        self.log_path = out_dir / "train_log.jsonl"
        out_dir.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------------ frozen conditioning
    @torch.no_grad()
    def conditioning(self, rows: list[int], ref: ReferenceBundle):
        """Mirrors CausalMaskedDiffWithXvec.inference up to the estimator inputs (batch 1)."""
        from cosyvoice.utils.mask import make_pad_mask

        flow, dev = self.flow, self.dev
        xv = ref.flow_embedding.to(dev)
        emb = flow.spk_embed_affine_layer(F.normalize(xv, dim=1))
        pt = ref.flow_prompt_speech_token.to(dev)
        token = torch.cat([pt, torch.tensor([rows], dtype=pt.dtype, device=dev)], dim=1)
        token_len = torch.tensor([token.shape[1]], dtype=torch.int32, device=dev)
        mask = (~make_pad_mask(token_len)).unsqueeze(-1).to(emb)
        x = flow.input_embedding(torch.clamp(token, min=0)) * mask
        h, _ = flow.encoder(x, token_len, streaming=False)
        mu = flow.encoder_proj(h).transpose(1, 2)  # (1, 80, T)
        T = mu.shape[2]
        feat = ref.prompt_speech_feat.to(dev)  # (1, L1, 80)
        L1 = feat.shape[1]
        cond = torch.zeros(1, T, 80, device=dev, dtype=mu.dtype)
        cond[:, :L1] = feat
        cond = cond.transpose(1, 2)
        m = torch.ones(1, 1, T, device=dev, dtype=mu.dtype)
        return mu, m, emb, cond, L1, T

    def estimator(self, x, mask, mu, t, spks, cond):
        return self.est(x, mask, mu, t, spks, cond, streaming=False)

    # ------------------------------------------------------------------ losses
    def _target_emb(self, ref) -> torch.Tensor:
        """Reward target: the prompt clip itself, or the speaker centroid over the clips given in
        ref.extra['sim_target_wavs'] (REWARD_SIM_TARGETS_FILE)."""
        wavs = ref.extra.get("sim_target_wavs")
        if not wavs:
            return self.reward.reference_embedding(ref.ref_id, ref.wav_16k)
        key = f"{ref.ref_id}::centroid"
        if key not in self.reward._ref_cache:
            import librosa

            E = torch.stack([self.reward.reference_embedding(f"{key}::{i}", librosa.load(str(w), sr=16000)[0]) for i, w in enumerate(wavs)])
            self.reward._ref_cache[key] = torch.nn.functional.normalize(torch.nn.functional.normalize(E, dim=-1).mean(0), dim=-1)
        return self.reward._ref_cache[key]

    def item_loss(self, it: dict, k_step: int):
        ref = self.refs[it["ref_id"]]
        mu, mask, spks, cond, L1, T = self.conditioning(it["rows"], ref)
        mel_base = torch.load(self.cache_dir / "mel" / f"{it['i']}.pt", map_location=self.dev).float().T.unsqueeze(0)  # (1,80,L2)
        L2 = min(mel_base.shape[2], T - L1)
        x1 = torch.zeros(1, 80, T, device=self.dev)
        x1[:, :, :L1] = ref.prompt_speech_feat.to(self.dev).transpose(1, 2)
        x1[:, :, L1: L1 + L2] = mel_base[:, :, :L2]
        # anchor: standard CFM loss against the frozen-flow target (keeps LoRA near base behaviour)
        ta = torch.rand(1, device=self.dev)
        z = torch.randn_like(x1)
        y = (1 - (1 - self.sigma) * ta.view(1, 1, 1)) * z + ta.view(1, 1, 1) * x1
        u = x1 - (1 - self.sigma) * z
        v = self.estimator(y, mask, mu, ta, spks, cond)
        anchor = F.mse_loss(v * mask, u * mask, reduction="sum") / (mask.sum() * 80)
        # reward path
        if k_step == 0:
            t = torch.empty(1, device=self.dev).uniform_(T_MIN, T_MAX)
            z2 = torch.randn_like(x1)
            y2 = (1 - (1 - self.sigma) * t.view(1, 1, 1)) * z2 + t.view(1, 1, 1) * x1
            v2 = self.estimator(y2, mask, mu, t, spks, cond)
            x1_hat = y2 + (1 - t.view(1, 1, 1)) * v2
        else:
            x1_hat = self.ode(mu, mask, spks, cond, grad_last_k=k_step)
        gen = x1_hat[:, :, L1: L1 + L2]
        ref_emb = self._target_emb(ref).unsqueeze(0)
        wav = self.reward.mel_to_wav(gen.to(self.reward.device))
        emb = self.reward.wav_to_embedding(wav)
        cos = self.reward.cos(emb, ref_emb.to(self.reward.device))
        ref_dist = (gen - mel_base[:, :, :L2]).abs().mean()
        loss = -cos.mean() + self.s.FLOW_LAMBDA_ANCHOR * anchor + self.s.FLOW_LAMBDA_REF * ref_dist
        return loss, {"cos": float(cos.mean()), "anchor": float(anchor), "ref_dist": float(ref_dist), "n_mel": int(L2)}, wav.detach()

    def ode(self, mu, mask, spks, cond, grad_last_k: int = 0, n_timesteps: int = 10):
        """CosyVoice solve_euler with CFG; gradients only through the last `grad_last_k` Euler steps."""
        z = self.cfm.rand_noise[:, :, : mu.size(2)].to(self.dev).to(mu.dtype)
        t_span = torch.linspace(0, 1, n_timesteps + 1, device=self.dev, dtype=mu.dtype)
        t_span = 1 - torch.cos(t_span * 0.5 * torch.pi)
        x = z
        for step in range(1, len(t_span)):
            t, dt = t_span[step - 1], t_span[step] - t_span[step - 1]
            ctx = torch.enable_grad() if step > n_timesteps - grad_last_k else torch.no_grad()
            with ctx:
                x_in = torch.cat([x, x], 0); mask_in = torch.cat([mask, mask], 0)
                mu_in = torch.cat([mu, torch.zeros_like(mu)], 0); spk_in = torch.cat([spks, torch.zeros_like(spks)], 0)
                cond_in = torch.cat([cond, torch.zeros_like(cond)], 0)
                dphi = self.estimator(x_in, mask_in, mu_in, t.expand(2), spk_in, cond_in)
                d_c, d_u = dphi[:1], dphi[1:]
                x = x + dt * ((1 + self.cfg_rate) * d_c - self.cfg_rate * d_u)
        return x

    # ------------------------------------------------------------------ training
    def train_step(self, batch: list[dict], k_step: int):
        self.est.train()
        self.opt.zero_grad(set_to_none=True)
        agg = {"loss": 0.0, "cos": 0.0, "anchor": 0.0, "ref_dist": 0.0, "pdys": 0.0}
        for it in batch:
            loss, comp, _ = self.item_loss(it, k_step)
            (loss / len(batch)).backward()
            agg["loss"] += float(loss) / len(batch)
            for k in ("cos", "anchor", "ref_dist", "pdys"):
                agg[k] += comp[k] / len(batch)
        gnorm = torch.nn.utils.clip_grad_norm_([p for p in self.est.parameters() if p.requires_grad], 1.0)
        self.opt.step()
        agg["grad_norm"] = float(gnorm)
        return agg

    # ------------------------------------------------------------------ evaluation
    @torch.no_grad()
    def evaluate(self, listen: list[dict], step: int, wavlm, asr, save: bool = True) -> dict:
        import soundfile as sf

        from src.rewards.text_norm import character_error_rate

        self.est.eval()
        rows_out = []
        d = self.out_dir / "progress" / f"step{step:06d}"
        if save:
            d.mkdir(parents=True, exist_ok=True)
        for idx, it in enumerate(listen):
            ref = self.refs[it["ref_id"]]
            mu, mask, spks, cond, L1, T = self.conditioning(it["rows"], ref)
            mel = self.ode(mu, mask, spks, cond, grad_last_k=0)[:, :, L1:]
            wav = self.reward.mel_to_wav(mel)[0].float()
            wav16 = torch.nn.functional.interpolate(wav.view(1, 1, -1), scale_factor=2 / 3, mode="linear", align_corners=False).view(-1)
            emb_rw = self.reward.wav_to_embedding(wav.unsqueeze(0))[0]
            sim_campp = float(self.reward.cos(emb_rw, self._target_emb(ref)))  # reward-SV SIM vs target (centroid when given)
            e_out = wavlm.embed([wav16.cpu().numpy()])[0]
            e_ref = wavlm.embed([ref.wav_16k])[0]
            sim_wavlm = float(F.cosine_similarity(e_out, e_ref, dim=0))
            hyp = asr.transcribe([wav16.cpu().numpy()])[0]
            cer = character_error_rate(it["text"], hyp, self.s.LANGUAGE)
            rec = {"step": step, "idx": idx, "text": it["text"], "ref_id": ref.ref_id, "ref_wav": str(ref.wav_path),
                   "sim": sim_wavlm, "sim_campp": sim_campp, "cer": cer, "duration": wav.shape[0] / 24000,
                   "terminated": True, "transcript": hyp, "wav": f"{d.name}/{idx:02d}.wav"}
            if save:
                sf.write(str(d / f"{idx:02d}.wav"), wav.cpu().numpy(), 24000)
            rows_out.append(rec)
        if save:
            with open(self.out_dir / "progress" / "progress.jsonl", "a", encoding="utf-8") as f:
                for r in rows_out:
                    f.write(json.dumps(r, ensure_ascii=False) + "\n")
        summ = {k: float(np.mean([r[k] for r in rows_out])) for k in ("sim", "sim_campp", "cer", "duration")}
        summ["gap_campp_minus_wavlm"] = summ["sim_campp"] - summ["sim"]
        return summ


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-steps", type=int, default=None)
    ap.add_argument("--k-step", type=int, default=None, help="override FLOW_K_STEP")
    ap.add_argument("--run", default=None, help="run name (default: <FLOW_TOKEN_POLICY>_k<k>)")
    ap.add_argument("--no-eval", action="store_true")
    args = ap.parse_args(argv)
    s = load_settings()
    rt = CosyVoiceRuntime(s, device=s.reward_device)  # flow / hift / CAM++ / eval models all on one GPU
    set_seed(s.SEED)
    refs = load_references(s, rt)
    k_step = s.FLOW_K_STEP if args.k_step is None else args.k_step
    cache_dir = s.output_dir / "flow_diffro" / "cache" / s.FLOW_TOKEN_POLICY
    items, listen = load_cache(cache_dir)
    run = args.run or f"{s.FLOW_TOKEN_POLICY}_k{k_step}"
    out_dir = s.output_dir / "flow_diffro" / run
    trainer = FlowDiffRO(s, rt, refs, cache_dir, out_dir)
    print(f"[flow-diffro] run={run} items={len(items)} listen={len(listen)} k_step={k_step} lora={trainer.est._flow_lora} init={s.FLOW_INIT_LORA or '-'} reward_sv={s.flow_reward_sv}")
    wavlm = asr = None
    if not args.no_eval and listen:
        from src.rewards.asr_cer import get_asr
        from src.rewards.speaker_sim import get_embedder

        wavlm = get_embedder("wavlm_sv", s, rt, device=str(trainer.dev))
        asr = get_asr(s, device=str(trainer.dev))
        e0 = trainer.evaluate(listen, 0, wavlm, asr)
        print("[flow-eval] step=0 " + " ".join(f"{k}={v:.3f}" for k, v in e0.items()), flush=True)
    rng = random.Random(s.SEED)
    max_steps = args.max_steps or s.FLOW_STEPS
    t0 = time.time()
    for step in range(1, max_steps + 1):
        batch = rng.sample(items, s.FLOW_BATCH)
        torch.cuda.reset_peak_memory_stats()
        ts = time.time()
        agg = trainer.train_step(batch, k_step)
        agg.update(step=step, sec=round(time.time() - ts, 2), peak_gb=round(torch.cuda.max_memory_allocated() / 2**30, 2))
        with open(trainer.log_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(agg) + "\n")
        if step % 10 == 0 or step == 1:
            print(f"[flow-diffro] step={step} loss={agg['loss']:+.4f} cos={agg['cos']:.4f} anchor={agg['anchor']:.4f} ref_dist={agg['ref_dist']:.4f} pdys={agg['pdys']:.3f} gnorm={agg['grad_norm']:.3f} {agg['sec']}s peak={agg['peak_gb']}GB", flush=True)
        if step % s.FLOW_SAVE_EVERY == 0 or step == max_steps:
            save_flow_lora(trainer.est, out_dir / f"lora_step{step:06d}.pt")
            save_flow_lora(trainer.est, out_dir / "lora_last.pt")
        if wavlm is not None and (step % s.FLOW_EVAL_EVERY == 0 or step == max_steps):
            e = trainer.evaluate(listen, step, wavlm, asr)
            print(f"[flow-eval] step={step} " + " ".join(f"{k}={v:.3f}" for k, v in e.items()), flush=True)
    print(f"[flow-diffro] done {max_steps} steps in {(time.time() - t0) / 60:.1f} min -> {out_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
