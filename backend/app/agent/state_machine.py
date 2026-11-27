"""Bounded workflow states for a sales-engineer conversation."""
from __future__ import annotations

from enum import StrEnum


class SalesStage(StrEnum):
    START = "START"
    UNDERSTAND = "UNDERSTAND"
    CLARIFY = "CLARIFY"
    RETRIEVE = "RETRIEVE"
    ANALYZE = "ANALYZE"
    RECOMMEND = "RECOMMEND"
    EXPLAIN = "EXPLAIN"
    FOLLOW_UP = "FOLLOW_UP"
    INTRO = "INTRO"


MAX_CLARIFY_ROUNDS = 3
