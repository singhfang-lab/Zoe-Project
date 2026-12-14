"""出成绩单：python -m zoe_eval.report 题库目录 [--结果 目录] [--服务 ...]"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from .metrics import ClipScore, percentile, score_clip
from .schema import Clip, Segment, load_bank


def _pct(a: int, b: int) -> str:
    return f"{a / b:.1%}（{a}/{b}）" if b else "无数据"


def _row(label: str, s: ClipScore, n: int) -> str:
    rate = "无数据" if s.error_rate is None else f"{s.error_rate:.1%}"
    lag50, lag90 = percentile(s.lags, 0.5), percentile(s.lags, 0.9)
    lag = "未量" if lag50 is None else f"{lag50:.1f} / {lag90:.1f}"
    return (
        f"| {label} | {n} | {s.ref_tokens} | {rate} | {_pct(s.spk_correct, s.spk_matched)} | "
        f"{_pct(s.owner_as_owner, s.owner_tokens)} | {_pct(s.other_as_owner, s.other_tokens)} | {lag} |"
    )


def build_report(bank: Path, out: Path, services: list[str]) -> str:
    clips = load_bank(bank)
    lines = ["# 转写实测成绩单", "", f"题库：{len(clips)} 段录音。错误率 = （错字 + 漏字 + 多字）÷ 参考原话字词数，中文按字、英文和印尼语按词。", ""]
    for name in services:
        scored: list[tuple[Clip, ClipScore]] = []
        failed: list[str] = []
        missing: list[str] = []
        for clip in clips:
            path = out / name / f"{clip.id}.json"
            if path.with_suffix(".error").exists():
                failed.append(f"{clip.id}：{path.with_suffix('.error').read_text('utf-8')}")
            elif not path.exists():
                missing.append(clip.id)
            else:
                hyp = [Segment(**row) for row in json.loads(path.read_text("utf-8"))]
                scored.append((clip, score_clip(clip.ref, hyp)))

        lines += [f"## {name}", ""]
        if failed:
            lines += ["**跑失败的（没有计入下面的数字）：**"] + [f"- {f}" for f in failed] + [""]
        if missing:
            lines += [f"**还没跑的：** {'、'.join(missing)}", ""]
        if not scored:
            lines += ["没有可打分的结果。", ""]
            continue

        groups: dict[str, list[ClipScore]] = {"全部": [s for _, s in scored]}
        for clip, s in scored:
            for key in [f"环境：{clip.noise}" if clip.noise else "", f"场景：{clip.scene}" if clip.scene else ""]:
                if key:
                    groups.setdefault(key, []).append(s)
            lang = "语言：" + "+".join(sorted(clip.langs)) if clip.langs else ""
            if lang:
                groups.setdefault(lang, []).append(s)

        lines += [
            "| 分组 | 段数 | 字词数 | 错误率 | 分人正确 | 我的话归我 | 别人的话误归我 | 定稿延迟 中位/90%（秒） |",
            "|---|---|---|---|---|---|---|---|",
        ]
        total = ClipScore()
        for label, items in groups.items():
            agg = ClipScore()
            for s in items:
                agg.add(s)
            if label == "全部":
                total = agg
            lines.append(_row(label, agg, len(items)))
        lines += [
            "",
            f"**Hey Zoe：** 共 {total.wakes} 次。原样转出 {_pct(total.wake_hit_strict, total.wakes)}；"
            f"算上常见听错写法 {_pct(total.wake_hit_loose, total.wakes)}；多出来的（误唤醒）{total.wake_false} 次。",
        ]
        if total.wake_missed_heard:
            lines += ["", "漏掉时那几秒实际转出的内容（用来看它把名字听成了什么）："]
            lines += [f"- {h or '（什么都没转出来）'}" for h in total.wake_missed_heard]
        lines += ["", "逐段：", "", "| 录音 | 环境 | 语言 | 错误率 |", "|---|---|---|---|"]
        for clip, s in sorted(scored, key=lambda x: -(x[1].error_rate or 0)):
            rate = "无数据" if s.error_rate is None else f"{s.error_rate:.1%}"
            lines.append(f"| {clip.id} | {clip.noise} | {'+'.join(clip.langs)} | {rate} |")
        lines.append("")
    lines += [
        "说明：“分人正确”量的是转写服务能不能把不同人的声音分开（把每个编号对到它说得最多的那个人后再算），",
        "这是认人的上限，不等于已经认出了谁是谁；声纹认人要另外测。",
    ]
    return "\n".join(lines) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("bank", type=Path)
    ap.add_argument("--结果", dest="out", type=Path, default=None)
    ap.add_argument("--服务", dest="services", nargs="+", default=None)
    a = ap.parse_args()
    out = a.out or a.bank.parent / "结果"
    services = a.services or sorted(p.name for p in out.iterdir() if p.is_dir())
    print(build_report(a.bank, out, services))


if __name__ == "__main__":
    main()
