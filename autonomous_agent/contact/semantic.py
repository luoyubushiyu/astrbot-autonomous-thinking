"""主动消息语义去重（任务书 4.3）。

纯 bigram 只能识别字面重复，识别不了"主人在干什么 / 主人现在忙吗 /
主人今天在做什么"这类同义改写。这里做两层：

1. 归一化精确匹配：去掉标点、空白后字符串相等，零误判地抓"只有标点差异"的重复；
2. 语义相似度启发式：字符集合 + bigram 两个维度的 Jaccard，作为离线兜底。

真正的同义改写判断需要 LLM / embedding，``SemanticDeduper`` 留好了注入
``is_similar`` 回调的接口；离线（mock）时退化为启发式。
"""

from __future__ import annotations

import re
from typing import Any, Awaitable, Callable, Sequence

from ..thought.similarity import jaccard

_PUNCT = re.compile(r"[\W_]+", re.UNICODE)


def normalize_text(text: str) -> str:
    """去标点、空白并统一小写。"""
    return _PUNCT.sub("", (text or "").lower())


def normalized_equal(a: str, b: str) -> bool:
    """归一化后完全相等：抓标点/空白差异，不误判。"""
    na, nb = normalize_text(a), normalize_text(b)
    return bool(na) and na == nb


def _char_set(text: str) -> set[str]:
    return set(normalize_text(text))


def semantic_similarity(a: str, b: str) -> float:
    """启发式语义相似度：字符集合 Jaccard 与 bigram Jaccard 取较大者。

    字符集合维度对"用词高度重叠、仅词序不同"的改写更敏感，但无法识别
    同义词替换（如"做"→"干"）；后者需要 LLM embedding。
    """
    na, nb = normalize_text(a), normalize_text(b)
    if not na or not nb:
        return 0.0
    bigram_score = jaccard(na, nb)
    chars_a, chars_b = _char_set(na), _char_set(nb)
    union = chars_a | chars_b
    char_score = len(chars_a & chars_b) / len(union) if union else 0.0
    return max(bigram_score, char_score)


class SemanticDeduper:
    """语义去重器：先归一化精确匹配 + 启发式高阈值预筛；有 LLM 回调时对
    每条最近消息做二次确认，识别同义改写（如"在干什么/忙吗/在做什么"）。
    """

    def __init__(
        self,
        *,
        is_similar: Callable[[str, str], Awaitable[bool]] | None = None,
        high_threshold: float = 0.9,
    ) -> None:
        self._is_similar = is_similar
        self._high = high_threshold

    async def is_duplicate(
        self, recent_messages: Sequence[str], new_message: str
    ) -> bool:
        """返回新消息是否与最近消息语义重复。"""
        for old in recent_messages:
            if normalized_equal(old, new_message):
                return True
            if semantic_similarity(old, new_message) >= self._high:
                return True
            if self._is_similar is not None and await self._is_similar(
                old, new_message
            ):
                return True
        return False


__all__ = [
    "SemanticDeduper",
    "normalize_text",
    "normalized_equal",
    "semantic_similarity",
]