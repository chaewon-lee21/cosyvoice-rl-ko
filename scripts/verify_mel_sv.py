"""Phase A gate: does mel -> adapter -> CAM++ reproduce wav -> fbank -> CAM++ embeddings?

fit  : affine adapter on real clips of CV3 rows 50-249 (data/reference, ids known)
verify: 200 other real clips (rows 260-459): per-clip cosine between path (a) wav->fbank->CAM++ and
        path (b) wav->24k mel->adapter->CAM++; plus EER on same/different-speaker pairs for both paths
        (same-speaker pair = first vs second half of a clip; different = other clips).
Usage: npm run verify-mel-sv  [-- --conv]   (--conv fits the conv refinement on top of the affine map)
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
import torchaudio

from src.backbone.runtime import ensure_cosyvoice_on_path
from src.config import load_settings
from src.rewards.mel_to_sv import DifferentiableCAMPP, MelToFbank, flow_mel, kaldi_fbank


def load(path: Path):
    y, sr = sf.read(str(path), dtype="float32", always_2d=True)
    y = torch.from_numpy(y.mean(axis=1))
    return {r: (y if sr == r else torchaudio.functional.resample(y, sr, r)) for r in (16000, 24000)}


def cv3_ids(lo, hi):
    return [f"zero_shot_uttid_{i + 1}" for i in range(lo, hi)]  # dataset row i has id uttid_{i+1}


def eer(scores_same, scores_diff):
    s = np.concatenate([scores_same, scores_diff]); y = np.concatenate([np.ones(len(scores_same)), np.zeros(len(scores_diff))])
    order = np.argsort(-s); y = y[order]
    tp = np.cumsum(y) / y.sum(); fp = np.cumsum(1 - y) / (1 - y).sum()
    fnr = 1 - tp
    i = np.argmin(np.abs(fnr - fp))
    return float((fnr[i] + fp[i]) / 2)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--conv", action="store_true", help="also train the conv refinement (Phase A fallback option 1)")
    ap.add_argument("--fit-ids", default="50:250")
    ap.add_argument("--verify-ids", default="260:460")
    ap.add_argument("--out", default="outputs/flow_diffro/mel_to_fbank.pt")
    ap.add_argument("--epochs", type=int, default=6)
    ap.add_argument("--route", choices=["adapter", "hift"], default="adapter",
                    help="hift = mel -> HiFT -> fbank -> CAM++ (no adapter); gate compares against wav -> fbank -> CAM++")
    ap.add_argument("--cos-weight", type=float, default=5.0)
    args = ap.parse_args(argv)
    s = load_settings()
    ensure_cosyvoice_on_path(s.cosyvoice_repo)
    torch.manual_seed(s.SEED)
    ref_dir = s.path(s.REFERENCE_CLIPS_DIR)
    lo, hi = map(int, args.fit_ids.split(":")); vlo, vhi = map(int, args.verify_ids.split(":"))
    fit_paths = [ref_dir / f"{i}.wav" for i in cv3_ids(lo, hi) if (ref_dir / f"{i}.wav").exists()]
    ver_paths = [ref_dir / f"{i}.wav" for i in cv3_ids(vlo, vhi) if (ref_dir / f"{i}.wav").exists()]
    print(f"[verify] fit clips {len(fit_paths)} | verify clips {len(ver_paths)}")
    dev = "cuda:0" if torch.cuda.is_available() else "cpu"
    campp = DifferentiableCAMPP(s.path(s.COSYVOICE_MODEL_PATH) / "campplus.onnx").to(dev)

    # ---- fit: aligned frame pairs (mel upsampled x2 vs kaldi fbank, before CMN) ----
    raw_mels, mels, fbs = [], [], []
    for p in fit_paths:
        w = load(p)
        m = flow_mel(w[24000].unsqueeze(0))[0]  # (80, F) 50 fps
        fb = kaldi_fbank(w[16000])  # (2F', 80) 100 fps
        m2 = torch.nn.functional.interpolate(m.unsqueeze(0), scale_factor=2, mode="linear", align_corners=False)[0].T
        n = min(len(m2), len(fb)); raw_mels.append(m); mels.append(m2[:n]); fbs.append(fb[:n])
    adapter = MelToFbank(conv_refine=args.conv)
    rmse = adapter.fit_affine(torch.cat(mels), torch.cat(fbs))
    print(f"[verify] affine ridge fit on {sum(len(m) for m in mels)} frames: RMSE {rmse:.3f} (fbank log units)")
    if args.conv:
        # Phase A fallback option 1: thin conv adapter trained on frame MSE + CAM++ embedding cosine to path (a)
        adapter.to(dev).train()
        targets = []
        with torch.no_grad():
            for fb in fbs:
                targets.append(campp((fb - fb.mean(0, keepdim=True)).unsqueeze(0).to(dev))[0])
        opt = torch.optim.Adam(adapter.parameters(), lr=3e-4)
        for ep in range(args.epochs):
            tot_m = tot_c = 0.0
            for m, fb, tgt in zip(raw_mels, fbs, targets):
                x = adapter(m.unsqueeze(0).to(dev))[:, : len(fb)]  # (1, 2F, 80) CMN'd
                y = (fb - fb.mean(0, keepdim=True)).unsqueeze(0).to(dev)
                mse = torch.nn.functional.mse_loss(x, y)
                cos = torch.nn.functional.cosine_similarity(campp(x), tgt.unsqueeze(0), dim=-1).mean()
                loss = mse + args.cos_weight * (1 - cos)
                opt.zero_grad(); loss.backward(); opt.step(); tot_m += mse.item(); tot_c += cos.item()
            print(f"  epoch {ep}: frame mse {tot_m / len(mels):.3f}  emb cos {tot_c / len(mels):.3f}")
        adapter.eval()
    adapter.to(dev)

    # ---- verify ----
    @torch.no_grad()
    def emb_a(w16): fb = kaldi_fbank(w16); return campp((fb - fb.mean(0, keepdim=True)).unsqueeze(0).to(dev))[0]
    if args.route == "hift":
        from src.backbone.runtime import CosyVoiceRuntime
        from src.rewards.mel_to_sv import VocoderSVReward

        rt = CosyVoiceRuntime(s, device=dev)
        voc = VocoderSVReward(rt.cv.model.hift, s.path(s.COSYVOICE_MODEL_PATH) / "campplus.onnx", device=dev)
        mel_g = flow_mel(torch.randn(1, 24000 * 2)).to(dev).requires_grad_(True)
        cos_g, _ = voc(mel_g, voc.campp(torch.zeros(1, 100, 80, device=dev)))
        cos_g.sum().backward()
        print(f"[verify] hift route grad check: mel grad norm {mel_g.grad.norm():.3e}")

        @torch.no_grad()
        def emb_b(w24): return voc.wav_to_embedding(voc.mel_to_wav(flow_mel(w24.unsqueeze(0)).to(dev)))[0]
    else:
        @torch.no_grad()
        def emb_b(w24): return campp(adapter(flow_mel(w24.unsqueeze(0)).to(dev)))[0]
    cos, A1, A2, B1, B2 = [], [], [], [], []
    for p in ver_paths:
        w = load(p)
        cos.append(float(torch.dot(emb_a(w[16000]), emb_b(w[24000]))))
        h16, h24 = len(w[16000]) // 2, len(w[24000]) // 2
        A1.append(emb_a(w[16000][:h16])); A2.append(emb_a(w[16000][h16:]))
        B1.append(emb_b(w[24000][:h24])); B2.append(emb_b(w[24000][h24:]))
    cos = np.array(cos)
    def pairs(E1, E2):
        E1, E2 = torch.stack(E1), torch.stack(E2); S = (E1 @ E2.T).cpu().numpy()
        same = np.diag(S); diff = S[~np.eye(len(S), dtype=bool)]
        return eer(same, diff), float(same.mean()), float(diff.mean())
    ea, sa, da = pairs(A1, A2); eb, sb, db = pairs(B1, B2)
    res = {"route": args.route, "n_fit": len(fit_paths), "n_verify": len(ver_paths), "affine_rmse": rmse, "conv": args.conv,
           "cos_ab_mean": float(cos.mean()), "cos_ab_p5": float(np.percentile(cos, 5)), "cos_ab_min": float(cos.min()),
           "eer_path_a": ea, "eer_path_b": eb, "same_mean_a": sa, "diff_mean_a": da, "same_mean_b": sb, "diff_mean_b": db,
           "gate_pass": bool(cos.mean() >= 0.9 and np.percentile(cos, 5) >= 0.85)}
    print(json.dumps(res, indent=1))
    out = Path(args.out); out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(adapter.cpu().state_dict(), out)
    (out.parent / f"verify_mel_sv_{args.route}{'_conv' if args.conv else ''}.json").write_text(json.dumps(res, indent=1))
    print(f"[verify] adapter -> {out} | gate {'PASS' if res['gate_pass'] else 'FAIL'}")
    return 0 if res["gate_pass"] else 1


if __name__ == "__main__":
    sys.exit(main())
