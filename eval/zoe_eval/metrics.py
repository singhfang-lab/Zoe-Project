"""四项打分：转写错误率、分人、唤醒词、定稿延迟。"""
from __future__ import annotations

import re
from collections import Counter, defaultdict
from dataclasses import dataclass, field

from .schema import OWNER, RefLine, Segment
from .text import align, tokens

# 参考原话里的唤醒词只认标准写法；转写结果里另外统计常见的听错写法。
_L, _R = r"(?<![a-z])", r"(?![a-z])"  # 不用 \b：中文字紧挨着英文时 \b 不成立
WAKE_STRICT = re.compile(rf"{_L}hey[\s,，]*zoe{_R}", re.I)
WAKE_LOOSE = re.compile(
    rf"(?:{_L}(?:hey|hi|hei|hay){_R}|[嘿嗨黑])[\s,，]*(?:{_L}(?:zoe|zoey|zooey|zoie|zo|joey|zoi|soy|zowie){_R}|佐伊|佐依|左伊|柔伊|走一|做一|昨一)",
    re.I,
)
WAKE_WINDOW_S = 10.0


@dataclass
class ClipScore:
    ref_tokens: int = 0
    errors: int = 0  # 替换 + 漏 + 多
    sub: int = 0
    dele: int = 0
    ins: int = 0
    # 分人：只看对齐上的字词
    spk_matched: int = 0
    spk_correct: int = 0
    owner_tokens: int = 0
    owner_as_owner: int = 0
    other_tokens: int = 0
    other_as_owner: int = 0
    # 唤醒词
    wakes: int = 0
    wake_hit_strict: int = 0
    wake_hit_loose: int = 0
    wake_false: int = 0
    wake_missed_heard: list[str] = field(default_factory=list)  # 漏掉时那几秒实际转出了什么
    # 定稿延迟（秒）：一句话说完到它定稿
    lags: list[float] = field(default_factory=list)

    def add(self, o: "ClipScore") -> None:
        for k, v in vars(o).items():
            if isinstance(v, list):
                getattr(self, k).extend(v)
            else:
                setattr(self, k, getattr(self, k) + v)

    @property
    def error_rate(self) -> float | None:
        return self.errors / self.ref_tokens if self.ref_tokens else None


def score_clip(ref: list[RefLine], hyp: list[Segment]) -> ClipScore:
    s = ClipScore()

    ref_tok: list[str] = []
    ref_spk: list[str] = []
    for line in ref:
        t = tokens(line.text)
        ref_tok += t
        ref_spk += [line.speaker] * len(t)
    hyp_tok: list[str] = []
    hyp_spk: list[str] = []
    for seg in hyp:
        t = tokens(seg.text)
        hyp_tok += t
        hyp_spk += [seg.speaker] * len(t)

    # 1. 转写错误率
    ops = align(ref_tok, hyp_tok)
    s.ref_tokens = len(ref_tok)
    for op, _, _ in ops:
        if op == "sub":
            s.sub += 1
        elif op == "del":
            s.dele += 1
        elif op == "ins":
            s.ins += 1
    s.errors = s.sub + s.dele + s.ins

    # 2. 分人。转写服务只给编号，不知道谁是谁：把每个编号对到它说得最多的那个真人，
    #    再看对齐上的字词有多少归对了人。这量的是“声音分得开不开”，是认人的上限。
    pairs = [(hyp_spk[j], ref_spk[i]) for op, i, j in ops if op == "ok"]
    by_label: dict[str, Counter] = defaultdict(Counter)
    for label, person in pairs:
        by_label[label][person] += 1
    mapping = {label: c.most_common(1)[0][0] for label, c in by_label.items()}
    for label, person in pairs:
        guess = mapping[label]
        s.spk_matched += 1
        s.spk_correct += guess == person
        if person == OWNER:
            s.owner_tokens += 1
            s.owner_as_owner += guess == OWNER
        else:
            s.other_tokens += 1
            s.other_as_owner += guess == OWNER

    # 3. 唤醒词：参考里每次“Hey Zoe”，看它附近的转写里有没有；转写里多出来的算误唤醒。
    ref_wakes = [line.start for line in ref for _ in WAKE_STRICT.finditer(line.text)]
    hyp_strict = [seg.start for seg in hyp for _ in WAKE_STRICT.finditer(seg.text)]
    hyp_loose = [seg.start for seg in hyp for _ in WAKE_LOOSE.finditer(seg.text)]
    s.wakes = len(ref_wakes)
    s.wake_hit_strict = _match(ref_wakes, hyp_strict)[0]
    hit_loose, used = _match(ref_wakes, hyp_loose)
    s.wake_hit_loose = hit_loose
    s.wake_false = len(hyp_loose) - len(used)
    for k, t in enumerate(ref_wakes):
        if k not in _matched_refs(ref_wakes, hyp_loose):
            near = " ".join(seg.text for seg in hyp if t - 3 <= seg.start <= t + WAKE_WINDOW_S)
            s.wake_missed_heard.append(near[:80])

    # 4. 定稿延迟
    for seg in hyp:
        if seg.arrived is not None and seg.end > 0:
            s.lags.append(max(0.0, seg.arrived - seg.end))
    return s


def _pairs(ref_times: list[float], hyp_times: list[float]) -> list[tuple[int, int]]:
    out: list[tuple[int, int]] = []
    used: set[int] = set()
    for i, t in enumerate(ref_times):
        best = None
        for j, h in enumerate(hyp_times):
            if j in used or not (-3.0 <= h - t <= WAKE_WINDOW_S):
                continue
            if best is None or abs(h - t) < abs(hyp_times[best] - t):
                best = j
        if best is not None:
            used.add(best)
            out.append((i, best))
    return out


def _match(ref_times: list[float], hyp_times: list[float]) -> tuple[int, set[int]]:
    p = _pairs(ref_times, hyp_times)
    return len(p), {j for _, j in p}


def _matched_refs(ref_times: list[float], hyp_times: list[float]) -> set[int]:
    return {i for i, _ in _pairs(ref_times, hyp_times)}


def percentile(values: list[float], p: float) -> float | None:
    if not values:
        return None
    v = sorted(values)
    return v[min(len(v) - 1, int(round(p * (len(v) - 1))))]


def segment_truth(ref: list[RefLine], hyp: list[Segment]) -> list[Counter]:
    """每句转写结果里，对齐上的字词实际是谁说的（按参考原话）。返回每句一个计数器。"""
    ref_tok: list[str] = []
    ref_spk: list[str] = []
    for line in ref:
        t = tokens(line.text)
        ref_tok += t
        ref_spk += [line.speaker] * len(t)
    hyp_tok: list[str] = []
    hyp_seg: list[int] = []
    for k, seg in enumerate(hyp):
        t = tokens(seg.text)
        hyp_tok += t
        hyp_seg += [k] * len(t)
    out = [Counter() for _ in hyp]
    for op, i, j in align(ref_tok, hyp_tok):
        if op == "ok":
            out[hyp_seg[j]][ref_spk[i]] += 1
    return out
