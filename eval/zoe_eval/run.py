"""跑题库：python -m zoe_eval.run 题库目录 --服务 soniox bailian

每段录音送给每家转写服务，原始结果存到 结果/<服务>/<录音id>.json。
已经有结果的不会重跑（省钱），要重跑加 --重跑。跑完自动出成绩单。
"""
from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from pathlib import Path

from . import providers
from .report import build_report
from .schema import load_bank, read_pcm


def main() -> None:
    ap = argparse.ArgumentParser(description="用真实录音给转写服务打分")
    ap.add_argument("bank", type=Path, help="题库目录（里面有 题库.jsonl）")
    ap.add_argument("--服务", dest="services", nargs="+", default=["soniox"])
    ap.add_argument("--结果", dest="out", type=Path, default=None, help="结果目录，默认 题库目录/../结果")
    ap.add_argument("--速度", dest="pace", type=float, default=1.0, help="1 为真实时间（才能量延迟），0 为尽快")
    ap.add_argument("--重跑", dest="force", action="store_true")
    ap.add_argument("--只要", dest="only", nargs="*", help="只跑这些录音 id")
    a = ap.parse_args()

    out = a.out or a.bank.parent / "结果"
    clips = [c for c in load_bank(a.bank) if not a.only or c.id in a.only]
    if not clips:
        raise SystemExit("题库里没有要跑的录音")
    for name in a.services:
        transcribe = providers.get(name)
        (out / name).mkdir(parents=True, exist_ok=True)
        for clip in clips:
            path = out / name / f"{clip.id}.json"
            if path.exists() and not a.force:
                continue
            pcm, rate = read_pcm(clip.audio)
            print(f"[{name}] {clip.id}（{len(pcm) / 2 / rate:.0f} 秒）…", flush=True)
            try:
                segments = transcribe(pcm, rate, a.pace)
            except Exception as e:  # 一段失败不影响其他段，但失败要留痕，成绩单里会列出
                path.with_suffix(".error").write_text(f"{type(e).__name__}: {e}", "utf-8")
                print(f"  失败：{e}")
                continue
            path.with_suffix(".error").unlink(missing_ok=True)
            path.write_text(json.dumps([asdict(s) for s in segments], ensure_ascii=False, indent=1), "utf-8")

    report = build_report(a.bank, out, a.services)
    (out / "成绩单.md").write_text(report, "utf-8")
    print("\n" + report)


if __name__ == "__main__":
    main()
