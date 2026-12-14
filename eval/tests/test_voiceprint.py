import json
import struct
import wave
from pathlib import Path

import numpy as np

from zoe_eval.schema import load_bank
from zoe_eval.voiceprint import arbitrate_owner, build_report, collect, decide, equal_error, evaluate


def test_decide_follows_omi_rule():
    assert decide({"我": 0.30, "老王": 0.80}) == "我"
    assert decide({"我": 0.66, "老王": 0.90}) is None  # 不够近
    assert decide({"我": 0.50, "老王": 0.58}) is None  # 和第二名分不开
    assert decide({"我": 0.64}) == "我"
    assert decide({}) is None


def test_equal_error():
    th, err = equal_error([0.1, 0.2, 0.3], [0.7, 0.8, 0.9])
    assert err == 0.0 and 0.3 < th <= 0.7
    assert equal_error([], [0.5]) is None


def _bank(tmp: Path, clips: dict[str, list[tuple[str, int, str]]]) -> Path:
    """每段录音由若干 (说话人, 幅度, 文字) 组成，每句 6 秒；幅度就是假的“声音特征”。"""
    bank = tmp / "录音"
    (tmp / "结果" / "fake").mkdir(parents=True)
    bank.mkdir()
    rows = []
    for cid, parts in clips.items():
        with wave.open(str(bank / f"{cid}.wav"), "wb") as w:
            w.setnchannels(1)
            w.setsampwidth(2)
            w.setframerate(16000)
            for _, amp, _ in parts:
                w.writeframes(struct.pack("<h", amp) * 16000 * 6)
        (bank / f"{cid}.txt").write_text(
            "\n".join(f"[00:{i * 6:02d}] {who}: {text}" for i, (who, _, text) in enumerate(parts)), "utf-8"
        )
        hyp = [
            {"text": text, "speaker": str(amp), "start": i * 6.0, "end": i * 6.0 + 6, "lang": "", "arrived": None}
            for i, (_, amp, text) in enumerate(parts)
        ]
        (tmp / "结果" / "fake" / f"{cid}.json").write_text(json.dumps(hyp, ensure_ascii=False), "utf-8")
        rows.append(json.dumps({"id": cid, "audio": f"{cid}.wav", "ref": f"{cid}.txt", "环境": "安静"}, ensure_ascii=False))
    (bank / "题库.jsonl").write_text("\n".join(rows), "utf-8")
    return bank


def _fake_embed(pcm: bytes, rate: int) -> np.ndarray:
    amp = struct.unpack("<h", pcm[:2])[0]
    v = np.zeros(8)
    v[amp % 8] = 1.0  # 每个幅度一个方向：同幅度距离 0，不同幅度距离 1
    return v


def test_known_people_recognised_and_stranger_left_unknown(tmp_path: Path):
    bank = _bank(
        tmp_path,
        {
            "a": [("我", 1, "春夏秋冬"), ("我", 1, "东南西北"), ("老王", 2, "甲乙丙丁"), ("老王", 2, "戊己庚辛")],
            "b": [("我", 1, "天地玄黄"), ("我", 1, "宇宙洪荒"), ("老王", 2, "日月盈昃"), ("老王", 2, "辰宿列张")],
            "c": [("我", 1, "寒来暑往"), ("我", 1, "秋收冬藏"), ("路人", 3, "闰余成岁"), ("路人", 3, "律吕调阳")],
        },
    )
    spans = collect(load_bank(bank), tmp_path / "结果" / "fake", _fake_embed)
    tallies, same, diff = evaluate(spans)
    t = tallies["全部"]
    assert t.owner["认对"] == 24 and sum(t.owner.values()) == 24
    assert t.known["认对"] == 16 and sum(t.known.values()) == 16
    assert t.stranger["不确定"] == 8 and t.stranger["认错"] == 0  # 路人只出现一次，应当不认
    assert t.others_as_owner == 0 and t.others_total == 24
    assert same and max(same) < 0.01 and min(diff) > 0.99
    assert "100.0%（24/24）" in build_report(tallies, same, diff)


def test_merged_voices_count_against_owner(tmp_path: Path):
    # 录音 b 里转写服务把老王和我并成了同一个编号（幅度都是 1）：老王的话会被认成我
    bank = _bank(
        tmp_path,
        {
            "a": [("我", 1, "春夏秋冬"), ("我", 1, "东南西北"), ("老王", 2, "甲乙丙丁"), ("老王", 2, "戊己庚辛")],
            "b": [("我", 1, "天地玄黄"), ("老王", 1, "日月盈昃")],
        },
    )
    tallies, _, _ = evaluate(collect(load_bank(bank), tmp_path / "结果" / "fake", _fake_embed))
    assert tallies["全部"].others_as_owner == 4


def test_owner_arbitration():
    # 两个声音都落在阈值内、离主人差不多近：谁都不认
    assert arbitrate_owner({"1": 0.60, "2": 0.63}, {"1": "我", "2": "我"}) == {"1": "不确定", "2": "不确定"}
    # 一个明显更近：只认它；另一个即使刚好超出阈值也参与比较
    assert arbitrate_owner({"1": 0.10, "2": 0.63}, {"1": "我", "2": "我"}) == {"1": "我", "2": "不确定"}
    assert arbitrate_owner({"1": 0.60, "2": 0.66}, {"1": "我", "2": "不确定"}) == {"1": "不确定", "2": "不确定"}
    # 已经明确认成别人的声音不和主人竞争
    assert arbitrate_owner({"1": 0.60, "2": 0.62}, {"1": "我", "2": "老王"}) == {"1": "我", "2": "老王"}
