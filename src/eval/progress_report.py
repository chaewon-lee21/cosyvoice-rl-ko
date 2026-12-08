"""Static HTML: fixed sentences (rows) x training steps (columns), each cell an <audio> player with
held-out SIM / CER, built from <grpo_dir>/progress/progress.jsonl (written by HeldoutEvalCallback).
Open outputs/grpo/<speaker>/progress/index.html in a browser (audio paths are relative)."""
from __future__ import annotations

import json
import os
import sys
from collections import defaultdict
from html import escape
from pathlib import Path


def _fallback_refs(progress_dir: Path) -> list[str]:
    """Rows written before ref_wav was logged: the callback pairs sentence i with sorted(refs)[i % n]."""
    import glob

    speaker = progress_dir.parent.name
    hits = [p for p in [f"data/processed/{speaker}/reference_manifest.jsonl"] if Path(p).exists()]
    hits = hits or sorted(glob.glob("data/processed/*/reference_manifest.jsonl"))
    if not hits:
        return []
    rows = [json.loads(l) for l in Path(hits[-1]).read_text(encoding="utf-8").splitlines() if l.strip()]
    return [r["path"] for r in sorted(rows, key=lambda r: r["id"])]


def build(progress_dir: Path) -> Path:
    rows = [json.loads(l) for l in (progress_dir / "progress.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    steps = sorted({r["step"] for r in rows})
    by_sent: dict[int, dict[int, dict]] = defaultdict(dict)
    for r in rows:
        by_sent[r["idx"]][r["step"]] = r
    means = {s: [r for r in rows if r["step"] == s] for s in steps}
    pool = _fallback_refs(progress_dir)

    def ref_src(row) -> str | None:
        p = row.get("ref_wav") or (pool[row["idx"] % len(pool)] if pool else None)
        if not p:
            return None
        return os.path.relpath(p, progress_dir).replace(os.sep, "/")

    has_campp = any("sim_campp" in r for r in rows)
    def _m(s, k): return sum(r[k] for r in means[s]) / len(means[s])
    head = "".join(f"<th>step {s}<br><small>SIM {_m(s, 'sim'):.3f}" + (f" · CAM++ {_m(s, 'sim_campp'):.3f}" if has_campp else "")
                   + f" · CER {_m(s, 'cer'):.3f}</small></th>" for s in steps)
    body = ""
    for idx in sorted(by_sent):
        first = next(iter(by_sent[idx].values()))
        text = first["text"]
        src = ref_src(first)
        player = f"<audio controls preload='none' src='{src}'></audio>" if src else "–"
        cells = f"<td>{player}<div class='t'>{escape(first.get('ref_id', ''))}</div></td>"
        for s in steps:
            r = by_sent[idx].get(s)
            if r is None:
                cells += "<td>–</td>"
                continue
            cells += (f"<td><audio controls preload='none' src='{escape(r['wav'])}'></audio>"
                      f"<div class='m'>SIM {r['sim']:.3f}" + (f" · CAM++ {r['sim_campp']:.3f}" if 'sim_campp' in r else "") + f" · CER {r['cer']:.2f} · {r['duration']:.1f}s"
                      f"{'' if r.get('terminated', True) else ' · <b>끊김</b>'}</div>"
                      f"<div class='t'>{escape(r.get('transcript', ''))}</div></td>")
        body += f"<tr><th class='s'>{idx + 1}. {escape(text)}</th>{cells}</tr>"
    html = f"""<!doctype html><meta charset='utf-8'><title>GRPO progress</title>
<style>body{{font-family:sans-serif;margin:16px}}table{{border-collapse:collapse}}th,td{{border:1px solid #ccc;padding:6px;vertical-align:top}}
th.s{{text-align:left;max-width:22em}}audio{{width:230px}}.m{{font-size:12px;color:#333}}.t{{font-size:11px;color:#777;max-width:230px}}</style>
<h2>GRPO progress — same sentences, same sampling seed, per evaluation step</h2>
<p>행마다 참조 화자가 다릅니다. 왼쪽 "참조 화자" 를 먼저 듣고 각 스텝 음성과 비교하세요. step 0 = 학습 전 정책. SIM = held-out 화자검증 모델 코사인 유사도(↑), CER = ASR 문자 오류율(↓). 회색 글씨는 ASR 전사.</p>
<table><tr><th class='s'>문장</th><th>참조 화자</th>{head}</tr>{body}</table>"""
    out = progress_dir / "index.html"
    out.write_text(html, encoding="utf-8")
    return out


def main(argv=None) -> int:
    from src.config import load_settings

    s = load_settings()
    d = Path(argv[0]) if argv else s.grpo_dir / "progress"
    if (d / "progress.jsonl").exists():
        print(f"[report] wrote {build(d)}")
    else:
        print(f"[report] {d / 'progress.jsonl'} not found (produced during GRPO training); skipped")
    if s.eval_dir.exists():
        from src.eval.eval_report import main as eval_main

        eval_main()
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
