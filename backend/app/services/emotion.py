"""Digital-human emotion controller.

Three expressions — 专业 / 自信 / 友好 — chosen from the conversation state and
translated into TTS prosody (Edge TTS rate/pitch/volume and Windows SAPI rate).
The controller changes delivery only; it never changes facts, evidence or the
recommendation decision.
"""
from __future__ import annotations

from dataclasses import dataclass

EMOTIONS = ("专业", "自信", "友好")


@dataclass(frozen=True)
class EmotionProfile:
    name: str
    rate: str
    pitch: str
    volume: str
    sapi_rate: int

    def to_dict(self) -> dict[str, object]:
        return {
            "name": self.name,
            "rate": self.rate,
            "pitch": self.pitch,
            "volume": self.volume,
            "sapi_rate": self.sapi_rate,
        }

    def edge_args(self) -> list[str]:
        return [f"--rate={self.rate}", f"--pitch={self.pitch}", f"--volume={self.volume}"]


PROFILES = {
    "专业": EmotionProfile("专业", "+0%", "+0Hz", "+0%", 0),
    "自信": EmotionProfile("自信", "+8%", "+2Hz", "+0%", 1),
    "友好": EmotionProfile("友好", "-5%", "+0Hz", "+0%", -1),
}


class EmotionController:
    def select(
        self,
        *,
        stage: str | None = None,
        decision: str | None = None,
        role: str = "未识别",
        grounded: bool = False,
    ) -> EmotionProfile:
        stage = str(stage or "").upper()
        decision = str(decision or "").upper()
        if decision == "RECOMMEND" or (grounded and stage in {"FOLLOW_UP", "RECOMMEND"}):
            name = "自信"
        elif stage in {"CLARIFY", "INTRO"} or decision in {"CLARIFY", "INTRO"}:
            name = "友好"
        else:
            name = "专业"
        # 采购负责人 prefers neutral, factual delivery; 厂长 prefers confident conclusions.
        if role == "采购负责人":
            name = "专业"
        elif role == "厂长" and decision == "RECOMMEND":
            name = "自信"
        return PROFILES.get(name, PROFILES["专业"])

    @staticmethod
    def from_name(name: str | None) -> EmotionProfile:
        return PROFILES.get(str(name or "").strip(), PROFILES["专业"])


EMOTION_CONTROLLER = EmotionController()
