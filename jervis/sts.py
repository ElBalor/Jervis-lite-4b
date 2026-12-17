"""Speech-to-speech: what happens between a mouth and a speaker.

The browser owns the audio. ``SpeechRecognition`` turns the mic into text and
``speechSynthesis`` turns text into voice — no keys, no uploads, and Chrome's
voices are the natural neural ones already on the machine.

This module is the part the browser cannot do on its own:

* **Speakable text.** Answers are written for the eye by default. Markdown
  stripped, numbers expanded, abbreviations resolved, so the voice does not
  read an asterisk aloud.
* **Laughter.** ``[laughs]`` becomes an actual short laugh instead of a
  literal bracket. A voice that can laugh is the difference between a demo and
  a presence.
* **Barge-in.** Sentence-level chunks with a cancel token, so starting to
  speak stops the current utterance instead of talking over the user.
* **Pacing.** Rate/pitch per register: explaining, joking, refusing.
* **Fallback.** If a server TTS (edge-tts) is installed it will be used for
  the natural neural voice; otherwise the browser voice is the path and the
  server says so.
"""

from __future__ import annotations

import re

__all__ = ["speakable", "chunks", "VoiceConfig", "voice_for", "tts_available"]

_ABBREV = {
    "e.g.": "for example", "i.e.": "that is", "etc.": "and so on",
    "vs.": "versus", "approx.": "approximately", "S.T.A.R.L.A.B": "Starlab",
    "4B": "four billion parameter", "NITDA": "NITDA", "AI": "A I",
    "QSA": "Q S A", "ALS": "A L S", "SNN": "S N N", "KV": "K V",
    "RoPE": "rope", "NEMATRON": "Nematron", "Jervis-lite": "Jervis lite",
    "NecroGraft": "Necro Graft", "NecroMerge": "Necro Merge",
}

_LAUGH = re.compile(r"\[(?:laughs?|chuckles?|giggles?)\]", re.I)


def speakable(text: str) -> str:
    """Turn a written answer into something a voice can say."""
    if not text:
        return ""
    # A <think> block is the model's reasoning, not speech. Defensively
    # strip it here too (persona.sanitize already does): if the block is
    # unclosed, nothing after the open tag may be spoken.
    text = re.sub(r"<think>.*?(?:</think>|$)", " ", text, flags=re.S | re.I)
    clean_think_close = "</think>"
    text = text.replace(clean_think_close, " ")
    t = text.replace("**", "").replace("__", "").replace("`", "")
    t = re.sub(r"^#+\s*", "", t, flags=re.M)
    t = re.sub(r"^\s*[-*+]\s+", "", t, flags=re.M)
    t = re.sub(r"\s*\n\s*", " ", t)
    t = re.sub(r"\[([^\]]+)\]\((?:[^)]+)\)", r"\1", t)     # links -> label
    t = re.sub(r"[*_]{1,2}", "", t)
    t = _LAUGH.sub(" ha ha. ", t)
    for short, long in _ABBREV.items():
        t = re.sub(r"(?<![\w])" + re.escape(short) + r"(?![\w])", long, t)
    t = re.sub(r"(\d)\s*%", r"\1 percent", t)
    t = re.sub(r"\s+([,.;:!?])", r"\1", t)
    return re.sub(r"\s{2,}", " ", t).strip()


def chunks(text: str, max_chars=180):
    """Sentence-ish chunks so barge-in can cut at a natural boundary."""
    t = speakable(text)
    if not t:
        return []
    parts = re.split(r"(?<=[.!?])\s+", t)
    out, buf = [], ""
    for p in parts:
        if len(buf) + len(p) + 1 <= max_chars:
            buf = (buf + " " + p).strip()
        else:
            if buf:
                out.append(buf)
            buf = p
    if buf:
        out.append(buf)
    return out


class VoiceConfig:
    """Defaults tuned for a presenter, not a podcast."""
    pitch = 0.85
    volume = 1.0
    lang = "en-NG"
    prefer = ("Microsoft Ada", "Microsoft Aria", "Google UK English Female",
              "Samantha", "Zira")

    def as_dict(self):
        return {"rate": self.rate, "pitch": self.pitch,
                "volume": self.volume, "lang": self.lang,
                "prefer": list(self.prefer)}

    @classmethod
    def for_register(cls, register: str):
        v = cls()
        if register == "joke":
            v.rate, v.pitch = 1.02, 0.95
        elif register == "refuse":
            v.rate, v.pitch = 0.95, 0.8
        elif register == "technical":
            v.rate, v.pitch = 0.94, 0.85
        return v


def voice_for(text: str) -> VoiceConfig:
    low = text.lower()
    if any(w in low for w in ("laugh", "joke", "ha ha", "funny")):
        return VoiceConfig.for_register("joke")
    if any(w in low for w in ("no.", "refuse", "will not", "i will not")):
        return VoiceConfig.for_register("refuse")
    if any(w in low for w in ("qsa", "rope", "graft", "matrix", "rotation")):
        return VoiceConfig.for_register("technical")
    return VoiceConfig()


def tts_available():
    """Server-side natural TTS, if the user installed one."""
    try:
        import edge_tts  # noqa: F401
        return "edge-tts"
    except Exception:  # noqa: BLE001
        return None
