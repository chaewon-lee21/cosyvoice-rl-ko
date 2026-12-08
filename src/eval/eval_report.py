"""Static HTML for `npm run eval` results: rows = sentences, columns = reference clip + each condition
(audio player, held-out SIM / CER / MOS / duration, ASR transcript). Built from <eval_dir>/<cond>/per_utt.jsonl."""
from __future__ import annotations

import json
import os
import sys
from html import escape
from pathlib import Path


def _rel(p: Path, base: Path) -> str:
    return os.path.relpath(p, base).replace(os.sep, "/")


def build(eval_dir: Path, ref_dirs: list[Path]) -> Path:
    conds = sorted(d.name for d in eval_dir.iterdir() if (d / "per_utt.jsonl").exists())
    data = {c: [json.loads(l) for l in (eval_dir / c / "per_utt.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()] for c in conds}
    n = max(len(v) for v in data.values())

    def ref_wav(row):
        if row.get("ref_wav"):
            return Path(row["ref_wav"])
        for d in ref_dirs:
            p = d / f"{row['ref_id']}.wav"
            if p.exists():
                return p
        return None

    def mean(c, k):
        v = [r[k] for r in data[c] if r.get(k) is not None]
        return sum(v) / len(v) if v else float("nan")

    head = "".join(f"<th>{escape(c)}<br><small>SIM {mean(c, 'sim_heldout'):.3f} · WavLM {mean(c, 'sim_wavlm'):.3f} · CER {mean(c, 'cer'):.3f} · MOS {mean(c, 'mos'):.2f}</small></th>" for c in conds)
    body = ""
    for i in range(n):
        first = next(data[c][i] for c in conds if i < len(data[c]))
        rw = ref_wav(first)
        ref_cell = f"<audio controls preload='none' src='{_rel(rw, eval_dir)}'></audio><div class='t'>{escape(first['ref_id'])}</div>" if rw else "–"
        cells = ""
        for c in conds:
            if i >= len(data[c]):
                cells += "<td>–</td>"
                continue
            r = data[c][i]
            mos = f"{r['mos']:.2f}" if r.get("mos") is not None else "–"
            cells += (f"<td><audio controls preload='none' src='{escape(c)}/{i:04d}.wav'></audio>"
                      f"<div class='m'>SIM {r['sim_heldout']:.3f} · CER {r['cer']:.2f} · MOS {mos} · {r['duration']:.1f}s</div>"
                      f"<div class='t'>{escape(r.get('transcript', ''))}</div></td>")
        body += f"<tr><th class='s'>{i + 1}. {escape(first['sentence'])}</th><td>{ref_cell}</td>{cells}</tr>"
    html = f"""<!doctype html><meta charset='utf-8'><title>eval results</title>
<style>body{{font-family:sans-serif;margin:16px}}table{{border-collapse:collapse}}th,td{{border:1px solid #ccc;padding:6px;vertical-align:top}}
th.s{{text-align:left;max-width:22em}}audio{{width:230px}}.m{{font-size:12px;color:#333}}.t{{font-size:11px;color:#777;max-width:230px}}</style>
<h2>Evaluation — {escape(eval_dir.name)}</h2>
<p>참조 = 프롬프트 클립(이 목소리를 흉내내야 함). SIM = held-out 화자검증 코사인(↑), CER = ASR 문자 오류율(↓), MOS = UTMOSv2(↑). 회색 = ASR 전사.</p>
<table><tr><th class='s'>문장</th><th>참조 클립</th>{head}</tr>{body}</table>"""
    out = eval_dir / "index.html"
    out.write_text(html, encoding="utf-8")

    md = "| condition | n | SIM (held-out) ↑ | SIM WavLM ↑ | CER ↓ | CER med | CER>0.2 | MOS ↑ | dur (s) |\n|---|---|---|---|---|---|---|---|---|\n"
    for c in conds:
        rs = data[c]
        cers = sorted(r["cer"] for r in rs)
        med = cers[len(cers) // 2] if cers else float("nan")
        md += (f"| {c} | {len(rs)} | {mean(c, 'sim_heldout'):.4f} | {mean(c, 'sim_wavlm'):.4f} | {mean(c, 'cer'):.4f} | {med:.4f} | "
               f"{sum(x > 0.2 for x in cers)}/{len(rs)} | {mean(c, 'mos'):.3f} | {mean(c, 'duration'):.2f} |\n")
    (eval_dir / "results.md").write_text(md, encoding="utf-8")
    return out


def main(argv=None) -> int:
    from src.config import load_settings

    s = load_settings()
    ref_dirs = [s.processed_dir / "reference"] + sorted((s.path("data") / "cv3").glob("*")) if (s.path("data") / "cv3").exists() else [s.processed_dir / "reference"]
    print(f"[report] wrote {build(s.eval_dir, ref_dirs)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
