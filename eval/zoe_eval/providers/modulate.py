"""Modulate Velma-2 实时转写。

连接方式照 Omi 后台的用法（omi/backend/utils/stt/streaming.py）：
参数放在地址里，然后发 PCM，音频结束发一条空文本；
返回 utterance（定稿的一句）、partial_utterance（未定稿）、done、error。
密钥用环境变量 MODULATE_API_KEY；在云端环境里由网络代理注入 X-API-Key，变量可以不设。
"""
from __future__ import annotations

import asyncio
import json
import os
import time
import urllib.parse

from ..schema import Segment

URL = os.getenv("MODULATE_WS_URL", "wss://modulate-developer-apis.com/api/velma-2-stt-streaming")
LANGUAGE = os.getenv("MODULATE_LANGUAGE", "")  # 空 = 让它自动判断语言
CHUNK_S = 0.1


def transcribe(pcm: bytes, sample_rate: int, pace: float) -> list[Segment]:
    key = os.getenv("MODULATE_API_KEY", "proxy-injected")
    return asyncio.run(_run(key, pcm, sample_rate, pace))


async def _run(key: str, pcm: bytes, sample_rate: int, pace: float) -> list[Segment]:
    import websockets

    params = {
        "speaker_diarization": "true",
        "partial_results": "false",
        "sample_rate": str(sample_rate),
        "audio_format": "s16le",
        "num_channels": "1",
    }
    headers = {"X-API-Key": key}
    if key != "proxy-injected":
        params["api_key"] = key
    if LANGUAGE:
        params["language"] = LANGUAGE
    segments: list[Segment] = []
    step = int(sample_rate * CHUNK_S) * 2

    async with websockets.connect(
        f"{URL}?{urllib.parse.urlencode(params)}", additional_headers=headers, max_size=None
    ) as ws:
        t0 = time.monotonic()

        async def send() -> None:
            for n, i in enumerate(range(0, len(pcm), step)):
                await ws.send(pcm[i : i + step])
                if pace > 0:
                    await asyncio.sleep(max(0.0, t0 + (n + 1) * CHUNK_S / pace - time.monotonic()))
            await ws.send("")

        sender = asyncio.create_task(send())
        try:
            async for raw in ws:
                msg = json.loads(raw)
                kind = msg.get("type", "")
                if kind == "error":
                    raise RuntimeError(f"Modulate 报错：{msg.get('error') or msg.get('message')}")
                if kind == "done":
                    break
                if kind == "partial_utterance":
                    continue
                utt = msg.get("utterance", msg)
                text = (utt.get("text") or "").strip()
                if not text:
                    continue
                start = (utt.get("start_ms") or 0) / 1000
                now = time.monotonic() - t0
                segments.append(
                    Segment(
                        text=text,
                        speaker=str(utt.get("speaker") or ""),
                        start=start,
                        end=start + (utt.get("duration_ms") or 0) / 1000,
                        lang=utt.get("language") or "",
                        arrived=now * pace if pace > 0 else None,
                    )
                )
        finally:
            sender.cancel()
    return segments
