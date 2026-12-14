"""Soniox 录音文件转写（非实时）。用来出准确率和底稿；量不了延迟。

流程照 Omi 后台（omi/backend/utils/stt/soniox_batch.py）：上传文件、创建转写、轮询、取结果、删除。
密钥用环境变量 SONIOX_API_KEY；在云端环境里由网络代理注入，变量可以不设。
"""
from __future__ import annotations

import io
import os
import time
import wave

from ..schema import Segment

BASE = "https://api.soniox.com/v1"
MODEL = os.getenv("SONIOX_ASYNC_MODEL", "stt-async-v6")
HINTS = [h for h in os.getenv("ZOE_LANG_HINTS", "zh,en,id").split(",") if h]


def transcribe(pcm: bytes, sample_rate: int, pace: float) -> list[Segment]:
    import httpx

    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sample_rate)
        w.writeframes(pcm)
    headers = {"Authorization": f"Bearer {os.getenv('SONIOX_API_KEY', 'proxy-injected')}"}
    file_id = job_id = None
    with httpx.Client(base_url=BASE, headers=headers, timeout=120) as c:
        try:
            r = c.post("/files", files={"file": ("audio.wav", buf.getvalue(), "audio/wav")})
            r.raise_for_status()
            file_id = r.json()["id"]
            r = c.post(
                "/transcriptions",
                json={
                    "model": MODEL,
                    "file_id": file_id,
                    "enable_speaker_diarization": True,
                    "enable_language_identification": True,
                    "language_hints": HINTS,
                },
            )
            r.raise_for_status()
            job_id = r.json()["id"]
            deadline = time.monotonic() + 600
            while True:
                status = c.get(f"/transcriptions/{job_id}").json()
                if status.get("status") == "completed":
                    break
                if status.get("status") == "error" or time.monotonic() > deadline:
                    raise RuntimeError(f"Soniox 转写没有完成：{status.get('error_message') or status.get('status')}")
                time.sleep(2)
            tokens = c.get(f"/transcriptions/{job_id}/transcript").json().get("tokens") or []
        finally:
            # 不删会一直占着账号里的存储名额
            if job_id:
                c.delete(f"/transcriptions/{job_id}")
            if file_id:
                c.delete(f"/files/{file_id}")

    segments: list[Segment] = []
    current: Segment | None = None
    for tok in tokens:
        if tok.get("translation_status") == "translation":
            continue
        speaker = str(tok.get("speaker") or "")
        start = (tok.get("start_ms") or 0) / 1000
        end = (tok.get("end_ms") or 0) / 1000
        if current is None or current.speaker != speaker or start - current.end > 1.0:
            current = Segment(text="", speaker=speaker, start=start, lang=tok.get("language") or "")
            segments.append(current)
        current.text += tok.get("text") or ""
        current.end = max(current.end, end)
    return [s for s in segments if s.text.strip()]
