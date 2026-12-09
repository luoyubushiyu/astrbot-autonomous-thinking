"""记忆冲突判定。

纯函数、无 IO，供 MemoryValidator 与 MemoryStore 共用，避免两边各自实现
一套否定/抵触判断导致行为不一致。
"""

from __future__ import annotations

from ..thought.similarity import similarity

_NEGATIONS = ("不", "没", "别", "非", "未必", "并不", "不太", "不是", "不再", "没有")


def _has_negation(text: str) -> bool:
    return any(marker in (text or "") for marker in _NEGATIONS)


def looks_conflicting(a: str, b: str, threshold: float = 0.3) -> bool:
    """主题相似但肯定/否定倾向相反，算冲突而不是重复。

    例如 "用户喜欢喝咖啡" 与 "用户不喜欢喝咖啡" 主题相同（相似度高），
    但肯定/否定相反，应当判为冲突、不能合并。
    """
    if similarity(a, b) < threshold:
        return False
    return _has_negation(a) != _has_negation(b)


__all__ = ["looks_conflicting"]