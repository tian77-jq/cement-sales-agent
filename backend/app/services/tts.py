"""Small vendor-neutral TTS adapter backed by Windows SAPI."""
from __future__ import annotations

import asyncio
import hashlib
import json
import os
import re
import subprocess
import sys
from pathlib import Path

from app.services.emotion import EMOTION_CONTROLLER, EmotionProfile


class TTSSanitizer:
    """Remove internal fields and obvious PII before external synthesis."""

    _url = re.compile(r"https?://\S+|www\.\S+", re.I)
    _path = re.compile(r"(?:[A-Za-z]:\\|/)[^\s，。；！？]+")
    _phone = re.compile(r"(?<!\d)1[3-9]\d{9}(?!\d)")
    _email = re.compile(r"[\w.+-]+@[\w.-]+\.[A-Za-z]{2,}")
    _internal_line = re.compile(r"(?im)^\s*(?:evidence|source_file|score|metadata|chunk_id|source_url)\s*[:：].*$")

    @classmethod
    def sanitize(cls, text: str) -> str:
        value = str(text or "")
        value = cls._internal_line.sub("", value)
        value = cls._url.sub("相关链接", value)
        value = cls._path.sub("相关文件", value)
        value = cls._phone.sub("您的联系电话", value)
        value = cls._email.sub("您的邮箱", value)
        value = re.sub(r"```[\s\S]*?```", "", value)
        value = re.sub(r"[*_`#>{}\[\]]", "", value)
        return " ".join(value.split())[:4000]


class WindowsSpeechTTSService:
    """Synthesize Mandarin WAV through the installed Windows speech voice."""

    def __init__(self, cache_dir: str | Path | None = None, voice: str = "Microsoft Huihui Desktop") -> None:
        self.cache_dir = Path(cache_dir or Path(__file__).resolve().parents[3] / "tts_cache")
        self.voice = voice
        self.cache_dir.mkdir(parents=True, exist_ok=True)

    @staticmethod
    def clean_text(text: str) -> str:
        return TTSSanitizer.sanitize(text)

    def synthesize(self, text: str, emotion: str | EmotionProfile | None = None) -> Path:
        cleaned = self.clean_text(text)
        if not cleaned:
            raise ValueError("TTS text cannot be empty")
        profile = emotion if isinstance(emotion, EmotionProfile) else EMOTION_CONTROLLER.from_name(emotion)
        self.last_emotion = profile.name
        output = self.cache_dir / f"{hashlib.sha256((cleaned + profile.name).encode('utf-8')).hexdigest()}.wav"
        if output.is_file() and output.stat().st_size > 44:
            return output
        env = os.environ.copy()
        env["CEMENT_TTS_TEXT"] = cleaned
        env["CEMENT_TTS_OUT"] = str(output)
        env["CEMENT_TTS_VOICE"] = self.voice
        env["CEMENT_TTS_RATE"] = str(profile.sapi_rate)
        command = (
            "Add-Type -AssemblyName System.Speech; "
            "$s=New-Object System.Speech.Synthesis.SpeechSynthesizer; "
            "$s.SelectVoice($env:CEMENT_TTS_VOICE); "
            "$s.Rate = [int]$env:CEMENT_TTS_RATE; "
            "$s.SetOutputToWaveFile($env:CEMENT_TTS_OUT); "
            "$s.Speak($env:CEMENT_TTS_TEXT); $s.Dispose()"
        )
        result = subprocess.run(
            ["powershell.exe", "-NoProfile", "-NonInteractive", "-Command", command],
            env=env,
            capture_output=True,
            timeout=30,
            check=False,
        )
        if result.returncode != 0 or not output.is_file() or output.stat().st_size <= 44:
            output.unlink(missing_ok=True)
            detail = result.stderr.decode(errors="replace").strip() or "Windows Speech synthesis failed"
            raise RuntimeError(detail)
        return output


class EdgeTTSService:
    """External Edge TTS adapter using the approved male Mandarin voice."""

    def __init__(self, cache_dir: str | Path | None = None, voice: str = "zh-CN-YunyangNeural") -> None:
        self.cache_dir = Path(cache_dir or Path(__file__).resolve().parents[3] / "tts_cache")
        self.voice = voice
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.last_timing: list[dict[str, object]] = []

    def synthesize(self, text: str, emotion: str | EmotionProfile | None = None) -> Path:
        cleaned = TTSSanitizer.sanitize(text)
        if not cleaned:
            raise ValueError("TTS text cannot be empty")
        profile = emotion if isinstance(emotion, EmotionProfile) else EMOTION_CONTROLLER.from_name(emotion)
        self.last_emotion = profile.name
        self.last_timing = []
        output = self.cache_dir / f"{hashlib.sha256((self.voice + profile.name + cleaned).encode('utf-8')).hexdigest()}.mp3"
        if output.is_file() and output.stat().st_size > 128:
            timing_file = output.with_suffix(".visemes.json")
            if timing_file.is_file():
                try:
                    self.last_timing = json.loads(timing_file.read_text(encoding="utf-8"))
                except (OSError, json.JSONDecodeError):
                    self.last_timing = []
            return output
        try:
            from edge_tts import Communicate

            communicator = Communicate(
                cleaned, voice=self.voice, boundary="WordBoundary",
                rate=profile.rate, volume=profile.volume, pitch=profile.pitch,
                connect_timeout=8, receive_timeout=45,
            )
            audio_chunks: list[bytes] = []
            boundaries: list[dict[str, object]] = []

            async def collect_stream() -> None:
                async for chunk in communicator.stream():
                    if chunk.get("type") == "audio":
                        audio_chunks.append(chunk.get("data", b""))
                    elif chunk.get("type") == "WordBoundary":
                        boundaries.append({
                            "offset": float(chunk.get("offset") or 0) / 10_000_000,
                            "duration": float(chunk.get("duration") or 0) / 10_000_000,
                            "text": str(chunk.get("text") or ""),
                        })

            asyncio.run(collect_stream())
            if audio_chunks:
                output.write_bytes(b"".join(audio_chunks))
                self.last_timing = word_boundaries_to_visemes(boundaries)
                if self.last_timing:
                    output.with_suffix(".visemes.json").write_text(
                        json.dumps(self.last_timing, separators=(",", ":")), encoding="utf-8",
                    )
        except Exception as exc:
            output.unlink(missing_ok=True)
            raise RuntimeError("Edge TTS synthesis failed") from exc
        if not output.is_file() or output.stat().st_size <= 128:
            output.unlink(missing_ok=True)
            raise RuntimeError("Edge TTS synthesis returned no audio")
        return output


class FallbackTTSService:
    """Preferred male voice, then local SAPI; caller can fall back to text."""

    def __init__(self, preferred: EdgeTTSService, fallback: WindowsSpeechTTSService) -> None:
        self.preferred = preferred
        self.fallback = fallback
        self.last_mode = "text"
        self.last_emotion = "专业"
        self.last_timing: list[dict[str, object]] = []

    @staticmethod
    def _call(service, text: str, emotion) -> Path:
        try:
            return service.synthesize(text, emotion)
        except TypeError:
            # Test doubles and older adapters accept only the text argument.
            return service.synthesize(text)

    def synthesize(self, text: str, emotion: str | EmotionProfile | None = None) -> Path:
        profile = emotion if isinstance(emotion, EmotionProfile) else EMOTION_CONTROLLER.from_name(emotion)
        self.last_emotion = profile.name
        try:
            path = self._call(self.preferred, text, profile)
            self.last_mode = "edge_male"
            self.last_timing = list(getattr(self.preferred, "last_timing", []) or [])
            return path
        except Exception:
            try:
                path = self._call(self.fallback, text, profile)
                self.last_mode = "local_sapi"
                self.last_timing = []
                return path
            except Exception:
                self.last_mode = "text"
                self.last_timing = []
                raise


def text_to_pseudo_visemes(text: str) -> list[str]:
    """Map Mandarin syllable finals to a small, intentionally approximate viseme set."""
    try:
        from pypinyin import Style, pinyin
    except ImportError:
        return ["OPEN_A" if char in "啊呀哈" else "REST" if char in "，。！？；：、" else "MID_E" for char in text if not char.isspace()]

    result: list[str] = []
    for char in text:
        if char.isspace():
            continue
        if char in "，。！？；：、,.!?;:":
            result.append("REST")
            continue
        syllable = pinyin(char, style=Style.NORMAL, strict=False, errors=lambda value: list(value))[0][0].lower()
        if not syllable or not any(vowel in syllable for vowel in "aeiouü"):
            result.append("CLOSED")
            continue
        final = pinyin(char, style=Style.FINALS, strict=False, errors=lambda value: list(value))[0][0].lower()
        if final.startswith(("a", "ai", "an", "ang", "ao")):
            viseme = "OPEN_A"
        elif final.startswith(("i", "ia", "ie", "iao", "iu", "in", "ing", "ian", "iang")):
            viseme = "WIDE_I"
        elif final.startswith(("u", "ua", "uo", "uan", "uang", "un", "ong")) or "ü" in final:
            viseme = "ROUND_UO"
        elif final.startswith(("o", "ou")):
            viseme = "SMALL_O"
        else:
            viseme = "MID_E"
        if syllable.startswith(("b", "p", "m")):
            result.append("CLOSED")
        result.append(viseme)
    return result[:1600]


def word_boundaries_to_visemes(boundaries: list[dict[str, object]]) -> list[dict[str, object]]:
    """Expand genuine Edge word boundaries into syllable-level pseudo-visemes."""
    timeline: list[dict[str, object]] = []
    for boundary in boundaries:
        word = str(boundary.get("text") or "")
        states = text_to_pseudo_visemes(word)
        if not states:
            continue
        start = max(0.0, float(boundary.get("offset") or 0))
        duration = max(0.04, float(boundary.get("duration") or 0.08))
        interval = duration / len(states)
        for index, state in enumerate(states):
            at = round(start + interval * index, 4)
            if timeline and timeline[-1]["viseme"] == state and at - float(timeline[-1]["time"]) < 0.075:
                continue
            timeline.append({"time": at, "viseme": state})
            if len(timeline) >= 1200:
                return timeline
    return timeline
