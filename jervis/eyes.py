"""Jervis's eyes: continuous sight, not a screenshot per question.

NEMATRON looks at a stream; Jervis does too, and this is the Jervis-owned
version. Two sources feed one encoder:

* **browser camera** — the voice page posts a frame every few hundred
  milliseconds (works anywhere Chrome runs);
* **local camera** — ``cv2.VideoCapture(0)`` on a background thread, when the
  machine has one.

Frames go through the frame-delta SNN from the vendored frame-delta SNN: a frame becomes a
*temporal event* (its difference from the last one), not a still image. That
is the same sensory contract the game agent uses, which is why the two share a
memory core later.

Honesty rule, enforced in :meth:`scene`: the eyes report **what they measure**
— brightness, motion energy, change rate, how long they have been open. They
do not name objects. A 4B model with an event encoder can tell you the room
went quiet and darkened; it cannot tell you who walked in, and saying so is
better than inventing a face.
"""

from __future__ import annotations

import threading
import time
from collections import deque

import numpy as np

from .snn import WhisperSNN

__all__ = ["JervisEyes"]


class JervisEyes:
    """Continuous event vision with a rolling descriptor window."""

    def __init__(self, grid=8, fps=2.0, history=256, use_local_camera=False,
                 persist=None, encoder=None):
        # ``encoder`` is the TRAINED PersistentSensoryEncoder shipped inside
        # merged/sensory.pt (same model, same run). When given, the eyes see
        # through the trained encoder instead of a fresh untrained WhisperSNN.
        self.encoder = encoder
        if encoder is not None:
            self.snn = encoder
        else:
            self.snn = WhisperSNN(grid=grid, channels=3)
            self.snn.eval()
        self.fps = fps
        self.period = 1.0 / fps
        self.history = deque(maxlen=history)
        self.prev = None
        self.frames = 0
        self.opened_at = time.time()
        self.last_frame_at = None
        self.source = "none"
        self.persist = persist
        self._log = None
        if persist:
            path = __import__("pathlib").Path(persist)
            path.parent.mkdir(parents=True, exist_ok=True)
            self._log = path.open("a", encoding="utf-8")
            # Continue the tag sequence across restarts.
            if path.exists():
                with path.open("r", encoding="utf-8") as fh:
                    self.frames = sum(1 for line in fh if line.strip())
        self._thread = None
        self._running = False
        self._lock = threading.Lock()
        self._use_local = use_local_camera

    # -- ingest ---------------------------------------------------------
    def look(self, frame, source="browser"):
        """frame: HxWx3 uint8 (BGR or RGB, either is fine here)."""
        import torch

        arr = np.asarray(frame)
        if arr.ndim == 2:
            arr = np.stack([arr] * 3, axis=-1)
        arr = arr[..., :3]

        # 64x64 is enough: the encoder pools to 8x8 per channel anyway.
        small = self._resize(arr, 64)
        x = torch.from_numpy(small.astype(np.float32) / 255.0)
        x = x.permute(2, 0, 1).unsqueeze(0).unsqueeze(0)   # (1,1,3,64,64)

        with torch.no_grad():
            if hasattr(self.snn, "ingest"):
                # Trained PersistentSensoryEncoder: ingest persists the
                # descriptor into its EternalMemory diary as a side effect.
                info = self.snn.ingest(x)
                desc = info["descriptor"][0].detach().cpu().numpy()
            else:
                desc = self.snn(x)[:, -1].squeeze(0).numpy()

        stats = self._measure(small)
        with self._lock:
            self.frames += 1
            self.source = source
            self.last_frame_at = time.time()
            row = {"t": self.last_frame_at, "tag": self.frames,
                   "desc": desc, "brightness": stats["brightness"],
                   "motion": stats["motion"]}
            self.history.append(row)
            if self._log is not None:
                try:
                    import json as _json
                    self._log.write(_json.dumps(
                        {"t": row["t"], "tag": row["tag"],
                         "brightness": row["brightness"],
                         "motion": row["motion"],
                         "desc": desc.round(5).tolist()}) + "\n")
                    self._log.flush()
                except Exception:  # noqa: BLE001 - a full disk must not stop sight
                    pass
        return {"tag": self.frames, "descriptor": desc.tolist(), **stats}

    @staticmethod
    def _resize(arr, size):
        try:
            import cv2
            return cv2.resize(arr, (size, size), interpolation=cv2.INTER_AREA)
        except Exception:  # noqa: BLE001 - numpy fallback
            h, w = arr.shape[:2]
            ys = (np.linspace(0, h - 1, size)).astype(int)
            xs = (np.linspace(0, w - 1, size)).astype(int)
            return arr[np.ix_(ys, xs)]

    def _measure(self, frame):
        g = frame.mean(axis=2)
        brightness = float(g.mean() / 255.0)
        if self.prev is None:
            motion = 0.0
        else:
            motion = float(np.abs(g - self.prev).mean() / 255.0)
        self.prev = g
        return {"brightness": round(brightness, 4), "motion": round(motion, 4)}

    # -- report ---------------------------------------------------------
    def scene(self):
        """What the eyes can honestly say right now."""
        with self._lock:
            frames = self.frames
            src = self.source
            hist = list(self.history)
            last = self.last_frame_at

        if not frames:
            return ("My eyes are not open yet. Give the page camera permission, "
                    "or start the local camera, and I will see continuously.")

        recent = hist[-12:]
        motion = float(np.mean([r["motion"] for r in recent]))
        bright = float(np.mean([r["brightness"] for r in recent]))
        quiet = motion < 0.01
        dim = bright < 0.25

        if dim and quiet:
            room = "The room is dim and very still."
        elif dim:
            room = "The room is dim, and something is moving in it."
        elif quiet:
            room = "The room is bright and still."
        else:
            room = "The room is bright and there is movement."

        minutes = (time.time() - self.opened_at) / 60.0
        age = "just now" if last is None else f"{time.time() - last:.1f}s ago"
        return (f"{room} Motion is about {motion * 100:.0f} percent, brightness "
                f"about {bright * 100:.0f} percent. I have taken {frames} frames "
                f"over {minutes:.0f} minutes, last one {age} — continuous, not a "
                f"screenshot. I can tell you movement and light; I will not "
                f"pretend to know faces.")

    def stats(self):
        try:
            dim = getattr(self.snn, "feature_dim", None)
            if dim is None:
                dim = self.snn.encoder.feature_dim
        except Exception:  # noqa: BLE001
            dim = 0
        with self._lock:
            return {"frames": self.frames, "source": self.source,
                    "fps_target": self.fps,
                    "open_seconds": round(time.time() - self.opened_at, 1),
                    "last_frame_age": None if self.last_frame_at is None
                    else round(time.time() - self.last_frame_at, 2),
                    "descriptor_dim": dim,
                    "trained_encoder": hasattr(self.snn, "ingest")}

    def timeline(self, seconds=600):
        """What the eyes saw earlier in this session — recall, not a guess."""
        with self._lock:
            rows = list(self.history)
        if not rows:
            return "I have not seen anything yet, so there is nothing to recall."

        cutoff = time.time() - seconds
        recent = [r for r in rows if r["t"] >= cutoff] or rows[-20:]
        motion = [r["motion"] for r in recent]
        bright = [r["brightness"] for r in recent]
        peak = max(recent, key=lambda r: r["motion"])
        span = (recent[-1]["t"] - recent[0]["t"]) / 60.0

        return (f"In the last {max(span, 0.1):.1f} minutes I took {len(recent)} "
                f"frames. Motion averaged {sum(motion)/len(motion)*100:.0f} percent "
                f"and peaked at {peak['motion']*100:.0f} percent around frame "
                f"{peak['tag']}, when the brightness was "
                f"{peak['brightness']*100:.0f} percent. Average brightness was "
                f"{sum(bright)/len(bright)*100:.0f} percent. I can recall the "
                f"measurements, not the faces.")

    def recall(self, tag):
        """Nearest stored descriptor at or before a tag — the eye's own memory."""
        with self._lock:
            for row in reversed(self.history):
                if row["tag"] <= tag:
                    return {"tag": row["tag"], "descriptor": row["desc"].tolist(),
                            "brightness": row["brightness"],
                            "motion": row["motion"]}
        return None

    # -- local camera ---------------------------------------------------
    def start(self):
        if self._running:
            return True
        if not self._use_local:
            return False
        try:
            import cv2
        except Exception:  # noqa: BLE001
            return False
        cap = cv2.VideoCapture(0)
        if not cap.isOpened():
            return False
        self._running = True

        def loop():
            while self._running:
                ok, frame = cap.read()
                if not ok:
                    time.sleep(self.period)
                    continue
                self.look(frame, source="local")
                time.sleep(self.period)
            cap.release()

        self._thread = threading.Thread(target=loop, daemon=True)
        self._thread.start()
        return True

    def stop(self):
        self._running = False
