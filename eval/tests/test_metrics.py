import json
import struct
import subprocess
import sys
import wave
from pathlib import Path

from zoe_eval.metrics import WAKE_LOOSE, WAKE_STRICT, score_clip
from zoe_eval.schema import Segment, parse_ref
from zoe_eval.text import align, tokens


def test_tokens_mixed_languages():
    assert tokens("Hey Zoe，他们说 Terima kasih!") == ["hey", "zoe", "他", "们", "说", "terima", "kasih"]


def test_number_spellings_are_not_errors():
    assert tokens("两天") == tokens("2天")
    assert tokens("还有三千台") == tokens("还有3000台")
    assert tokens("forty minutes") == tokens("40 minutes")
    assert tokens("dua ratus juta rupiah") == tokens("200 juta rupiah")
    assert tokens("每台1,200") == tokens("每台一千二")


def test_align_counts():
    ops = [op for op, _, _ in align(list("abcd"), list("axcde"))]
    assert ops == ["ok", "sub", "ok", "ok", "ins"]
    assert [op for op, _, _ in align(list("abc"), list("ac"))] == ["ok", "del", "ok"]
    assert align([], []) == []


def test_error_rate_and_speakers():
    ref = parse_ref("[00:00] 我: 明天九点开会\n[00:03] 老王: 好的 see you")
    perfect = [Segment("明天九点开会", "1", 0, 2), Segment("好的 see you", "2", 3, 5)]
    s = score_clip(ref, perfect)
    assert s.errors == 0 and s.ref_tokens == 10
    assert s.spk_correct == s.spk_matched == 10
    assert s.owner_as_owner == 6 and s.other_as_owner == 0

    # 两个人被合成一个编号：别人的话全部误归主人
    merged = [Segment("明天九点开会好的 see you", "1", 0, 5)]
    s = score_clip(ref, merged)
    assert s.errors == 0
    assert s.other_tokens == 4 and s.other_as_owner == 4

    wrong = [Segment("后天九点开", "1", 0, 2)]
    s = score_clip(ref, wrong)
    assert (s.sub, s.dele, s.ins) == (1, 5, 0)


def test_wake_word():
    assert WAKE_STRICT.search("我说Hey, Zoe 帮我")
    assert not WAKE_STRICT.search("hey zoey")
    assert WAKE_LOOSE.search("嘿佐伊") and WAKE_LOOSE.search("hey zoey")
    assert not WAKE_LOOSE.search("they zone out")

    ref = parse_ref("[00:10] 我: Hey Zoe 现在几点\n[01:00] 我: Hey Zoe 提醒我\n[02:00] 老王: 走吧")
    hyp = [
        Segment("Hey Zoe 现在几点", "1", 10.5, 12),
        Segment("嘿佐伊提醒我", "1", 61, 63),
        Segment("hey zoe 走吧", "2", 120, 121),
    ]
    s = score_clip(ref, hyp)
    assert (s.wakes, s.wake_hit_strict, s.wake_hit_loose, s.wake_false) == (2, 1, 2, 1)

    s = score_clip(ref, [Segment("黑走现在几点", "1", 10.5, 12)])
    assert s.wake_hit_loose == 0 and len(s.wake_missed_heard) == 2
    assert "黑走" in s.wake_missed_heard[0]


def test_lag():
    ref = parse_ref("[00:00] 我: 好")
    s = score_clip(ref, [Segment("好", "1", 0, 1.0, arrived=1.8)])
    assert abs(s.lags[0] - 0.8) < 1e-9


def test_end_to_end_with_fake_service(tmp_path: Path):
    bank = tmp_path / "录音"
    bank.mkdir()
    with wave.open(str(bank / "a.wav"), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(16000)
        w.writeframes(struct.pack("<h", 0) * 16000)
    (bank / "a.txt").write_text("[00:00] 我: Hey Zoe 这是真的转写", "utf-8")
    (bank / "题库.jsonl").write_text(
        json.dumps({"id": "a", "audio": "a.wav", "ref": "a.txt", "环境": "安静", "语言": ["zh", "en"]}, ensure_ascii=False),
        "utf-8",
    )
    r = subprocess.run(
        [sys.executable, "-m", "zoe_eval.run", str(bank), "--服务", "fake", "--速度", "0"],
        capture_output=True, text=True, cwd=Path(__file__).parent.parent,
    )
    assert r.returncode == 0, r.stderr
    report = (tmp_path / "结果" / "成绩单.md").read_text("utf-8")
    assert "12.5%" in report  # 8 个字词错 1 个（真→假）
    assert "原样转出 100.0%（1/1）" in report
