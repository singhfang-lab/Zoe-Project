"""假的转写服务，只用来验证工具本身能跑通，不代表任何真实效果。"""
from __future__ import annotations

from ..schema import Segment


def transcribe(pcm: bytes, sample_rate: int, pace: float) -> list[Segment]:
    seconds = len(pcm) / 2 / sample_rate
    return [Segment(text="hey zoe 这是假的转写", speaker="S1", start=0.0, end=min(2.0, seconds), arrived=None)]
