"""声纹认人实测：python -m zoe_eval.voiceprint 题库目录 --转写 soniox-file

量的是：转写服务把声音分成几个人之后，能不能靠声纹认出“这是我”“这是老王”，
认不出时会不会老实说不确定。

做法照 Omi 后台（omi/backend/utils/speakers/policy.py、utils/stt/speaker_match.py、
routers/listen/speakers.py），用的是同一个开源模型：
- 模型：pyannote/wespeaker-voxceleb-resnet34-LM，256 维，比余弦距离。
- 每个声音取最多 3 段、合计至少 5 秒，取平均后和已登记的人比。
- 最近的人距离小于 0.65，且比第二近的人近 0.10 以上，才认；否则“不确定”。
- 主人仲裁：同一段录音里只有离主人声纹明显最近的那个声音才能认成主人。
没有照搬的部分：Omi 在一次会话进行中的延续判断、断线重连后的声音归并，这里没做。

登记的声纹从哪来：测某段录音时，用**其他录音**里这个人的声音登记（优先安静环境），
所以一个人至少要在两段录音里出现才算“认识的人”，否则算陌生人（正确结果是“不确定”）。
"""
from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

import numpy as np

from .metrics import segment_truth
from .schema import OWNER, Clip, Segment, load_bank, read_pcm

# 以下四个数字是 Omi 的现行取值
THRESHOLD = 0.65
MARGIN = 0.10
MIN_EVIDENCE_S = 5.0
MAX_CLIPS = 3

MIN_SEGMENT_S = 1.0  # 太短的句子声纹不可靠，不用
ENROLL_MAX_S = 30.0  # 每个人最多用多少秒登记
ENROLL_MIN_S = 8.0  # 少于这么多就不算认识
PURE = 0.8  # 一句话里至少这么大比例是同一个人说的，才拿来登记

Embed = Callable[[bytes, int], np.ndarray]


def wespeaker_embedder() -> Embed:
    """本机跑开源声纹模型（普通 CPU 即可，首次会下载约 25 MB）。"""
    import torch
    from pyannote.audio import Inference, Model

    model = Model.from_pretrained(
        "pyannote/wespeaker-voxceleb-resnet34-LM", revision="837717ddb9ff5507820346191109dc79c958d614"
    )
    inference = Inference(model, window="whole")

    def embed(pcm: bytes, rate: int) -> np.ndarray:
        x = np.frombuffer(pcm, dtype=np.int16).astype(np.float32) / 32768
        return np.asarray(inference({"waveform": torch.from_numpy(x)[None], "sample_rate": rate})).reshape(-1)

    return embed


def distance(a: np.ndarray, b: np.ndarray) -> float:
    return 1.0 - float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b)))


def decide(distances: dict[str, float]) -> str | None:
    """Omi 的认人规则：最近的够近，且明显比第二名近。"""
    ranked = sorted(distances.items(), key=lambda kv: kv[1])
    if not ranked or not ranked[0][1] < THRESHOLD:
        return None
    if len(ranked) > 1 and ranked[1][1] - ranked[0][1] < MARGIN:
        return None
    return ranked[0][0]


@dataclass
class Span:
    clip: str
    noise: str
    voice: str  # 转写服务给的说话人编号
    seconds: float
    truth: Counter  # 这句话里实际每个人说了多少字词
    vector: np.ndarray | None


@dataclass
class Tally:
    owner: Counter = field(default_factory=Counter)  # 我的话：归我 / 不确定 / 归错人 / 证据不足
    known: Counter = field(default_factory=Counter)  # 熟人的话
    stranger: Counter = field(default_factory=Counter)  # 陌生人的话
    others_total: int = 0
    others_as_owner: int = 0


def collect(clips: list[Clip], results: Path, embed: Embed) -> list[Span]:
    spans: list[Span] = []
    for clip in clips:
        path = results / f"{clip.id}.json"
        if not path.exists():
            continue
        hyp = [Segment(**row) for row in json.loads(path.read_text("utf-8"))]
        pcm, rate = read_pcm(clip.audio)
        for seg, truth in zip(hyp, segment_truth(clip.ref, hyp)):
            seconds = seg.end - seg.start
            vector = None
            if seconds >= MIN_SEGMENT_S:
                a, b = int(seg.start * rate) * 2, int(seg.end * rate) * 2
                vector = embed(pcm[a:b], rate)
            spans.append(Span(clip.id, clip.noise, seg.speaker, seconds, truth, vector))
    return spans


def enroll(spans: list[Span], exclude_clip: str) -> dict[str, np.ndarray]:
    """用其他录音里的声音给每个人登记声纹。"""
    pools: dict[str, list[Span]] = defaultdict(list)
    for s in spans:
        if s.clip == exclude_clip or s.vector is None or not s.truth:
            continue
        person, n = s.truth.most_common(1)[0]
        if n / sum(s.truth.values()) >= PURE:
            pools[person].append(s)
    prints: dict[str, np.ndarray] = {}
    for person, pool in pools.items():
        # 安静环境优先，其次长的优先
        pool.sort(key=lambda s: (s.noise != "安静", -s.seconds))
        chosen, total = [], 0.0
        for s in pool:
            if total >= ENROLL_MAX_S:
                break
            chosen.append(s)
            total += s.seconds
        if total >= ENROLL_MIN_S:
            prints[person] = np.mean([s.vector / np.linalg.norm(s.vector) for s in chosen], axis=0)
    return prints


def mean_embedding(vectors: list[np.ndarray]) -> np.ndarray:
    """几段声音的平均声纹（照 Omi：取平均后重新归一）。"""
    centroid = np.mean(vectors, axis=0)
    norm = float(np.linalg.norm(centroid))
    return centroid / norm if norm > 0 else centroid


def arbitrate_owner(owner_distance: dict[str, float], verdicts: dict[str, str]) -> dict[str, str]:
    """Omi 的主人仲裁：同一段录音里，只有离主人声纹明显最近的那个声音才能是主人。

    只登记了主人一个人时，别人的声音没有第二名可比，容易也落进阈值内；
    所以要求主人这个声音比其他所有声音（已明确认成别人的除外）都近 0.10 以上，打平就谁都不认。
    """
    rivals = {v: d for v, d in owner_distance.items() if verdicts[v] in (OWNER, "不确定")}
    out = dict(verdicts)
    for voice, verdict in verdicts.items():
        if verdict == OWNER and any(d - rivals[voice] < MARGIN for v, d in rivals.items() if v != voice):
            out[voice] = "不确定"
    return out


def evaluate(spans: list[Span]) -> tuple[dict[str, Tally], list[float], list[float]]:
    """返回 (按环境分组的计数, 同一个人的距离们, 不同人的距离们)。"""
    tallies: dict[str, Tally] = defaultdict(Tally)
    same: list[float] = []
    diff: list[float] = []
    by_clip: dict[str, dict[str, list[Span]]] = defaultdict(lambda: defaultdict(list))
    for s in spans:
        by_clip[s.clip][s.voice].append(s)

    for clip, voices in by_clip.items():
        prints = enroll(spans, clip)
        truths: dict[str, Counter] = {}
        verdicts: dict[str, str] = {}
        owner_distance: dict[str, float] = {}
        for voice, group in voices.items():
            truth: Counter = Counter()
            for s in group:
                truth += s.truth
            if not truth:
                continue
            truths[voice] = truth
            usable = sorted((s for s in group if s.vector is not None), key=lambda s: -s.seconds)[:MAX_CLIPS]
            if sum(s.seconds for s in usable) < MIN_EVIDENCE_S or not prints:
                verdicts[voice] = "证据不足"
                continue
            centroid = mean_embedding([s.vector for s in usable])
            distances = {p: distance(centroid, v) for p, v in prints.items()}
            actual = truth.most_common(1)[0][0]
            for p, d in distances.items():
                (same if p == actual else diff).append(d)
            verdicts[voice] = decide(distances) or "不确定"
            if OWNER in distances:
                owner_distance[voice] = distances[OWNER]
        verdicts = arbitrate_owner(owner_distance, verdicts)

        noise = next(iter(voices.values()))[0].noise
        for voice, truth in truths.items():
            verdict = verdicts[voice]
            for label in ("全部", f"环境：{noise}" if noise else ""):
                if not label:
                    continue
                t = tallies[label]
                for person, n in truth.items():
                    if person == OWNER:
                        bucket = t.owner
                    elif person in prints:
                        bucket = t.known
                    else:
                        bucket = t.stranger
                    if verdict in ("证据不足", "不确定"):
                        bucket[verdict] += n
                    elif verdict == person:
                        bucket["认对"] += n
                    else:
                        bucket["认错"] += n
                    if person != OWNER:
                        t.others_total += n
                        t.others_as_owner += n if verdict == OWNER else 0
    return tallies, same, diff


def equal_error(same: list[float], diff: list[float]) -> tuple[float, float] | None:
    """找一个阈值，让“同一人被拒”和“不同人被认”的比例最接近。返回 (阈值, 错误率)。"""
    if not same or not diff:
        return None
    best = None
    for th in sorted(set(same + diff)):
        miss = sum(d >= th for d in same) / len(same)
        false = sum(d < th for d in diff) / len(diff)
        if best is None or abs(miss - false) < abs(best[1] - best[2]):
            best = (th, miss, false)
    return best[0], (best[1] + best[2]) / 2


def _pct(n: int, total: int) -> str:
    return f"{n / total:.1%}（{n}/{total}）" if total else "无数据"


def build_report(tallies: dict[str, Tally], same: list[float], diff: list[float]) -> str:
    lines = [
        "# 声纹认人实测",
        "",
        "按字词数统计。验收标准：我的话标成“我”不低于 98%；别人的话误标成我不超过 1%；熟人认对不低于 95%，没把握就标不确定。",
        "",
        "| 分组 | 我的话认成我 | 别人的话误认成我 | 熟人认对 | 熟人认错成别人 | 陌生人被误认成熟人 | 因为不足 5 秒没判断 |",
        "|---|---|---|---|---|---|---|",
    ]
    for label, t in tallies.items():
        o, k, s = sum(t.owner.values()), sum(t.known.values()), sum(t.stranger.values())
        short = t.owner["证据不足"] + t.known["证据不足"] + t.stranger["证据不足"]
        lines.append(
            f"| {label} | {_pct(t.owner['认对'], o)} | {_pct(t.others_as_owner, t.others_total)} | "
            f"{_pct(t.known['认对'], k)} | {_pct(t.known['认错'], k)} | {_pct(t.stranger["认错"], s)} | {_pct(short, o + k + s)} |"
        )
    lines.append("")
    if same and diff:
        med = lambda v: sorted(v)[len(v) // 2]
        lines.append(f"**距离分布：** 同一个人 中位 {med(same):.2f}（{len(same)} 次比较）；不同的人 中位 {med(diff):.2f}（{len(diff)} 次）。距离越小越像。")
        eer = equal_error(same, diff)
        if eer:
            lines.append(
                f"**模型本身的区分能力：** 阈值取 {eer[0]:.2f} 时两类错误相等，都约为 {eer[1]:.1%}。"
                f"Omi 现用阈值 {THRESHOLD}。这个错误率如果高，调阈值救不了，要换模型或改善收音。"
            )
    else:
        lines.append("距离分布：数据不够（需要同一个人出现在至少两段录音里）。")
    lines += ["", "说明：这里按整段录音事后判断，没有模拟 Omi 在会话进行中逐步积累证据的过程。"]
    return "\n".join(lines) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser(description="声纹认人实测")
    ap.add_argument("bank", type=Path)
    ap.add_argument("--转写", dest="service", default="soniox", help="用哪家转写结果里的分人和时间")
    ap.add_argument("--结果", dest="out", type=Path, default=None)
    a = ap.parse_args()
    out = a.out or a.bank.parent / "结果"
    spans = collect(load_bank(a.bank), out / a.service, wespeaker_embedder())
    if not spans:
        raise SystemExit(f"{out / a.service} 里没有转写结果，先跑 python -m zoe_eval.run")
    report = build_report(*evaluate(spans))
    (out / f"声纹成绩单-{a.service}.md").write_text(report, "utf-8")
    print(report)


if __name__ == "__main__":
    main()
