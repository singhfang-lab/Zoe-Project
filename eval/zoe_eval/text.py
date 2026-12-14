"""文字比对：把中、英、印尼语混合的文本切成可比较的单位，并做对齐。

中文按字，英文和印尼语按词（小写），标点和空白不计。
"""
from __future__ import annotations

import re
import unicodedata

_CJK = r"㐀-䶿一-鿿豈-﫿"
_TOKEN = re.compile(rf"[{_CJK}]|[a-z0-9]+(?:'[a-z]+)?")


# 数字有很多种写法（“两天”“2天”、“三千”“3000”、“forty”“40”、“dua ratus”“200”），
# 写法不同不算转写错。所以把连续的数字词并成一个记号：只比“这里有个数”，不比数值。
# 代价：数值本身听错（一千二听成一千三）这里看不出来，要靠回忆题另外查。
NUMBER = "〈数〉"
_NUMBER_WORDS = set(
    "零 〇 一 二 两 三 四 五 六 七 八 九 十 百 千 万 亿 "
    "zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen "
    "seventeen eighteen nineteen twenty thirty forty fifty sixty seventy eighty ninety hundred thousand million billion "
    "nol satu dua tiga empat lima enam tujuh delapan sembilan sepuluh sebelas belas puluh "
    "seratus ratus seribu ribu sejuta juta miliar".split()
)


def tokens(text: str) -> list[str]:
    text = unicodedata.normalize("NFKC", text).lower()
    text = re.sub(r"(?<=\d)[,.](?=\d)", "", text)  # 1,200 和 1.200 都当成 1200
    out: list[str] = []
    for tok in _TOKEN.findall(text):
        if tok.isdigit() or tok in _NUMBER_WORDS:
            if not out or out[-1] != NUMBER:
                out.append(NUMBER)
        else:
            out.append(tok)
    return out


def align(ref: list[str], hyp: list[str]) -> list[tuple[str, int | None, int | None]]:
    """最小编辑距离对齐。返回 (操作, ref下标, hyp下标)，操作为 ok/sub/del/ins。"""
    n, m = len(ref), len(hyp)
    # dist[i][j]：ref 前 i 个与 hyp 前 j 个的距离
    dist = [[0] * (m + 1) for _ in range(n + 1)]
    for i in range(1, n + 1):
        dist[i][0] = i
    for j in range(1, m + 1):
        dist[0][j] = j
    for i in range(1, n + 1):
        ri, row, prev = ref[i - 1], dist[i], dist[i - 1]
        for j in range(1, m + 1):
            cost = 0 if ri == hyp[j - 1] else 1
            row[j] = min(prev[j] + 1, row[j - 1] + 1, prev[j - 1] + cost)
    ops: list[tuple[str, int | None, int | None]] = []
    i, j = n, m
    while i > 0 or j > 0:
        if i > 0 and j > 0 and dist[i][j] == dist[i - 1][j - 1] + (ref[i - 1] != hyp[j - 1]):
            ops.append(("ok" if ref[i - 1] == hyp[j - 1] else "sub", i - 1, j - 1))
            i, j = i - 1, j - 1
        elif i > 0 and dist[i][j] == dist[i - 1][j] + 1:
            ops.append(("del", i - 1, None))
            i -= 1
        else:
            ops.append(("ins", None, j - 1))
            j -= 1
    ops.reverse()
    return ops
