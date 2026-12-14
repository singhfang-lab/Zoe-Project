"""阿里百炼实时转写（dashscope SDK 的 Recognition）。

注意：这份适配是照 SDK 源码写的，还没有连真实服务跑过（账户欠费、这里没有密钥）。
返回字段里说话人编号叫什么、当前该用哪个模型，第一次真跑时要核对。
需要环境变量 DASHSCOPE_API_KEY；模型用 BAILIAN_ASR_MODEL 指定。
"""
from __future__ import annotations

import os
import threading
import time

from ..schema import Segment

MODEL = os.getenv("BAILIAN_ASR_MODEL", "paraformer-realtime-v2")
HINTS = [h for h in os.getenv("ZOE_LANG_HINTS", "zh,en,id").split(",") if h]
CHUNK_S = 0.1


def transcribe(pcm: bytes, sample_rate: int, pace: float) -> list[Segment]:
    if not os.getenv("DASHSCOPE_API_KEY"):
        raise SystemExit("没有设置 DASHSCOPE_API_KEY")
    try:
        from dashscope.audio.asr import Recognition, RecognitionCallback
    except ImportError:
        from dashscope.legacy_1x.audio.asr import Recognition, RecognitionCallback

    segments: list[Segment] = []
    errors: list[str] = []
    done = threading.Event()
    t0 = time.monotonic()

    class Callback(RecognitionCallback):
        def on_event(self, result) -> None:
            sentence = result.get_sentence()
            if not isinstance(sentence, dict) or not Recognition.is_sentence_end(sentence):
                return
            now = time.monotonic() - t0
            segments.append(
                Segment(
                    text=sentence.get("text") or "",
                    speaker=str(sentence.get("speaker_id") or ""),
                    start=(sentence.get("begin_time") or 0) / 1000,
                    end=(sentence.get("end_time") or 0) / 1000,
                    arrived=now * pace if pace > 0 else None,
                )
            )

        def on_error(self, result) -> None:
            errors.append(str(result))
            done.set()

        def on_complete(self) -> None:
            done.set()

    rec = Recognition(
        model=MODEL,
        callback=Callback(),
        format="pcm",
        sample_rate=sample_rate,
        diarization_enabled=True,
        language_hints=HINTS,
    )
    rec.start()
    t0 = time.monotonic()
    step = int(sample_rate * CHUNK_S) * 2
    for n, i in enumerate(range(0, len(pcm), step)):
        if errors:
            break
        rec.send_audio_frame(pcm[i : i + step])
        if pace > 0:
            time.sleep(max(0.0, t0 + (n + 1) * CHUNK_S / pace - time.monotonic()))
    if not errors:
        rec.stop()
        done.wait(timeout=30)
    if errors:
        raise RuntimeError(f"百炼报错：{errors[0]}")
    return [s for s in segments if s.text.strip()]
