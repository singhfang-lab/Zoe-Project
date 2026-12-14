"""题库的格式。

题库目录里放 `题库.jsonl`，每行一段录音：
  {"id": "餐厅-01", "audio": "餐厅-01.wav", "ref": "餐厅-01.txt",
   "场景": "餐厅", "环境": "吵", "语言": ["zh", "id"]}

参考原话（ref）是纯文本，每行一句：
  [00:12] 我: Hey Zoe，他们刚才说的什么意思？
  [00:15] 老王: 这个项目叫星河。
时间是这句话开始的大致位置（分:秒），说话人里“我”固定指主人。
"""
from __future__ import annotations

import json
import re
import wave
from dataclasses import dataclass, field
from pathlib import Path

OWNER = "我"
_LINE = re.compile(r"^\[(\d+):(\d{1,2})(?:\.(\d+))?\]\s*([^:：]+)[:：]\s*(.*)$")


@dataclass
class RefLine:
    start: float
    speaker: str
    text: str


@dataclass
class Segment:
    """转写服务给出的一句话。arrived 是这句话定稿时距离开始送音频过了多少秒。"""

    text: str
    speaker: str = ""
    start: float = 0.0
    end: float = 0.0
    lang: str = ""
    arrived: float | None = None


@dataclass
class Clip:
    id: str
    audio: Path
    ref: list[RefLine]
    scene: str = ""
    noise: str = ""
    langs: list[str] = field(default_factory=list)


def parse_ref(text: str) -> list[RefLine]:
    lines: list[RefLine] = []
    for n, raw in enumerate(text.splitlines(), 1):
        raw = raw.strip()
        if not raw or raw.startswith("#"):
            continue
        m = _LINE.match(raw)
        if not m:
            raise ValueError(f"第 {n} 行格式不对，应为 “[分:秒] 说话人: 内容”：{raw!r}")
        mm, ss, frac, speaker, body = m.groups()
        start = int(mm) * 60 + int(ss) + (float("0." + frac) if frac else 0.0)
        lines.append(RefLine(start, speaker.strip(), body.strip()))
    return lines


def load_bank(directory: Path) -> list[Clip]:
    clips: list[Clip] = []
    for n, raw in enumerate((directory / "题库.jsonl").read_text("utf-8").splitlines(), 1):
        if not raw.strip():
            continue
        row = json.loads(raw)
        try:
            clips.append(
                Clip(
                    id=row["id"],
                    audio=directory / row["audio"],
                    ref=parse_ref((directory / row["ref"]).read_text("utf-8")),
                    scene=row.get("场景", ""),
                    noise=row.get("环境", ""),
                    langs=row.get("语言", []),
                )
            )
        except KeyError as e:
            raise ValueError(f"题库.jsonl 第 {n} 行缺少字段 {e}") from e
    return clips


def read_pcm(path: Path) -> tuple[bytes, int]:
    """读 16 位单声道 WAV，返回 (PCM 数据, 采样率)。"""
    with wave.open(str(path), "rb") as w:
        if w.getnchannels() != 1 or w.getsampwidth() != 2:
            raise ValueError(
                f"{path.name} 需要是 16 位单声道 WAV。转换：ffmpeg -i 原文件 -ac 1 -ar 16000 -c:a pcm_s16le {path.name}"
            )
        return w.readframes(w.getnframes()), w.getframerate()
