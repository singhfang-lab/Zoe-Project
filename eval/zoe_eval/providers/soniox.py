"""Soniox 实时转写。

连接参数照 Omi 后台的用法（omi/backend/utils/stt/soniox.py）：
开头发一条配置，然后发 PCM，音频结束发一条空文本；
返回的 tokens 里 is_final 为真的是定稿内容，带说话人编号、语言和起止毫秒。
需要环境变量 SONIOX_API_KEY。
"""
from __future__ import annotations

import asyncio
import json
import os
import time

from ..schema import Segment

URL = os.getenv("SONIOX_WS_URL", "wss://stt-rt.soniox.com/transcribe-websocket")
MODEL = os.getenv("SONIOX_MODEL", "stt-rt-v6")
HINTS = [h for h in os.getenv("ZOE_LANG_HINTS", "zh,en,id").split(",") if h]
CHUNK_S = 0.1


def transcribe(pcm: bytes, sample_rate: int, pace: float) -> list[Segment]:
    key = os.getenv("SONIOX_API_KEY")
    if not key:
        raise SystemExit("没有设置 SONIOX_API_KEY")
    return asyncio.run(_run(key, pcm, sample_rate, pace))


async def _run(key: str, pcm: bytes, sample_rate: int, pace: float) -> list[Segment]:
    import websockets

    config = {
        "api_key": key,
        "model": MODEL,
        "audio_format": "pcm_s16le",
        "sample_rate": sample_rate,
        "num_channels": 1,
        "enable_speaker_diarization": True,
        "enable_language_identification": True,
        "language_hints": HINTS,
    }
    segments: list[Segment] = []
    current: Segment | None = None
    step = int(sample_rate * CHUNK_S) * 2

    async with websockets.connect(URL, max_size=None) as ws:
        await ws.send(json.dumps(config))
        t0 = time.monotonic()

        async def send() -> None:
            for n, i in enumerate(range(0, len(pcm), step)):
                await ws.send(pcm[i : i + step])
                if pace > 0:
                    # 按真实时间送，累计计时，避免误差越积越大
                    await asyncio.sleep(max(0.0, t0 + (n + 1) * CHUNK_S / pace - time.monotonic()))
            await ws.send("")

        sender = asyncio.create_task(send())
        try:
            async for raw in ws:
                msg = json.loads(raw)
                if msg.get("error_code"):
                    raise RuntimeError(f"Soniox 报错 {msg['error_code']}: {msg.get('error_message')}")
                now = time.monotonic() - t0
                for tok in msg.get("tokens") or []:
                    text = tok.get("text") or ""
                    if not tok.get("is_final") or (text.startswith("<") and text.endswith(">")):
                        continue
                    if tok.get("translation_status") == "translation":
                        continue
                    speaker = str(tok.get("speaker") or "")
                    start = (tok.get("start_ms") or 0) / 1000
                    end = (tok.get("end_ms") or 0) / 1000
                    # 换人，或者停顿超过 1 秒，就另起一句
                    if current is None or current.speaker != speaker or start - current.end > 1.0:
                        current = Segment(text="", speaker=speaker, start=start, lang=tok.get("language") or "")
                        segments.append(current)
                    current.text += text
                    current.end = max(current.end, end)
                    current.arrived = now * pace if pace > 0 else None
                if msg.get("finished"):
                    break
        finally:
            sender.cancel()
    return [s for s in segments if s.text.strip()]
