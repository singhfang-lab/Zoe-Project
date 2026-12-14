"""转写服务的适配。每家只需要实现 transcribe()。"""
from __future__ import annotations

from typing import Callable

from ..schema import Segment

# transcribe(pcm, sample_rate, pace) -> 定稿的句子列表。
# pace 是送音频的速度：1.0 等于真实时间（量延迟时用），0 表示尽快送完。
Transcribe = Callable[[bytes, int, float], list[Segment]]


def get(name: str) -> Transcribe:
    if name == "soniox":
        from .soniox import transcribe
    elif name == "soniox-file":
        from .soniox_file import transcribe
    elif name == "modulate":
        from .modulate import transcribe
    elif name == "bailian":
        from .bailian import transcribe
    elif name == "fake":
        from .fake import transcribe
    else:
        raise SystemExit(f"不认识的转写服务：{name}（可选 soniox、soniox-file、modulate、bailian、fake）")
    return transcribe
