"""Jervis's voice loop server — the thing judges open.

    python -m jervis.server --port 7860

Endpoints:
    GET  /                the speech-to-speech page
    GET  /api/health      backend, identity, tts situation
    POST /api/chat        {"text": "...", "history": [...]} -> {"reply": ..., "thinking": ...}
    POST /api/say         {"text": "..."} -> per-sentence speech chunks
    GET  /api/voice       current voice defaults
    POST /api/tts         (optional) natural neural voice when edge-tts exists

The server is stdlib-only on purpose: the demo must start on a machine that has
Python and Chrome, not a machine that has been carefully provisioned.
"""

from __future__ import annotations

import argparse
import json
import pathlib
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from .brain import build_brain, BACKBONE_ID
from .eyes import JervisEyes
from .persona import IDENTITY
from .sts import chunks, voice_for, tts_available

WEB = pathlib.Path(__file__).resolve().parent / "web"
_STATE = {"brain": None, "desc": "", "history": [], "eyes": None,
          "agent": None}
_LOCK = threading.Lock()


class Handler(BaseHTTPRequestHandler):
    server_version = "JervisVoice/1.0"

    # -- helpers ------------------------------------------------------
    def _send(self, code, body, ctype="application/json; charset=utf-8"):
        data = body if isinstance(body, bytes) else json.dumps(body,
                                                              ensure_ascii=False).encode()
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(data)

    def _body(self):
        n = int(self.headers.get("Content-Length") or 0)
        if not n:
            return {}
        try:
            return json.loads(self.rfile.read(n).decode("utf-8"))
        except json.JSONDecodeError:
            return {}

    def log_message(self, fmt, *args):
        if "--quiet" not in getattr(self.server, "flags", []):
            print("[jervis] " + fmt % args)

    # -- routes -------------------------------------------------------
    def do_GET(self):
        if self.path in ("/", "/index.html"):
            page = (WEB / "index.html").read_text(encoding="utf-8")
            return self._send(200, page, "text/html; charset=utf-8")
        if self.path == "/api/health":
            return self._send(200, {
                "ok": True,
                "identity": IDENTITY,
                "backend": _STATE["desc"],
                "backbone": BACKBONE_ID,
                "tts": tts_available() or "browser speechSynthesis",
                "pairs": 100,
                "eyes": _STATE["eyes"] is not None,
            })
        if self.path == "/api/voice":
            return self._send(200, voice_for("").as_dict())
        if self.path == "/api/eyes":
            eyes = _STATE["eyes"]
            if eyes is None:
                return self._send(200, {"eyes": False, "scene": "eyes are closed"})
            return self._send(200, {"eyes": True, "scene": eyes.scene(),
                                    **eyes.stats()})
        return self._send(404, {"error": "not found"})

    def do_POST(self):
        if self.path == "/api/chat":
            payload = self._body()
            text = (payload.get("text") or "").strip()
            if not text:
                return self._send(400, {"error": "empty text"})
            with _LOCK:
                brain = _STATE["brain"]
                history = list(_STATE["history"])
                eyes = _STATE["eyes"]
            if brain is None:
                return self._send(503, {"error": "brain not loaded"})

            # Sight-related questions are answered from the live sensor, not
            # from the identity set — that keeps the claim honest.
            # Thinking is returned apart from the reply. The page may show
            # it on screen. The voice must never speak it.
            thinking = ""
            low = text.lower()
            if eyes is not None and any(k in low for k in
                                        ("earlier", "before", "previously",
                                         "a moment ago", "while ago",
                                         "what did you see")):
                reply = eyes.timeline()
            elif eyes is not None and any(k in low for k in
                                          ("what do you see", "can you see",
                                           "do you see", "look at",
                                           "what's in front")):
                reply = eyes.scene()
            elif _STATE["agent"] is not None:
                # 4B only: route -> tool/think/reply, with the trace exposed.
                result = _STATE["agent"].run(text, history=history)
                reply = result["reply"]
                with _LOCK:
                    _STATE["last_trace"] = result["trace"]
            elif hasattr(brain, "answer_detailed"):
                reply, thinking = brain.answer_detailed(text, history=history)
            else:
                reply = brain.answer(text, history=history)
            with _LOCK:
                _STATE["history"].append({"role": "user", "content": text})
                _STATE["history"].append({"role": "assistant",
                                          "content": reply})
                del _STATE["history"][:-24]
            # Eternal KV: the generate() above already committed this
            # turn's KV into the diaries (layer wrappers, RAM). Flush them
            # to the model folder now, so the memory survives the server
            # process too -- write on every turn, not just on shutdown.
            save_eternal = getattr(brain, "save_eternal", None)
            if save_eternal is not None:
                save_eternal()
            return self._send(200, {"reply": reply, "thinking": thinking,
                                    "backend": _STATE["desc"],
                                    "trace": _STATE.get("last_trace", [])})

        if self.path == "/api/see":
            payload = self._body()
            eyes = _STATE["eyes"]
            data = payload.get("image") or ""
            if eyes is None:
                # Use the model's own trained sensory encoder when the brain
                # loaded one from merged/sensory.pt -- one model, one set of
                # eyes. Falls back to a fresh WhisperSNN otherwise.
                enc = getattr(_STATE.get("brain"), "sensory", None)
                eyes = _STATE["eyes"] = JervisEyes(persist="runs/eyes.jsonl",
                                                    encoder=enc)
            if not data:
                return self._send(400, {"error": "no image"})
            try:
                import base64
                import io
                from PIL import Image
                raw = data.split(",", 1)[-1]
                img = Image.open(io.BytesIO(base64.b64decode(raw))).convert("RGB")
                out = eyes.look(img)
                out.pop("descriptor", None)
                return self._send(200, {"ok": True, **out})
            except Exception as exc:  # noqa: BLE001
                return self._send(400, {"error": f"{type(exc).__name__}: {exc}"})

        if self.path == "/api/say":
            payload = self._body()
            text = (payload.get("text") or "").strip()
            return self._send(200, {"chunks": chunks(text),
                                    "voice": voice_for(text).as_dict()})

        if self.path == "/api/tts":
            payload = self._body()
            text = (payload.get("text") or "").strip()
            if not tts_available():
                return self._send(501, {"error": "edge-tts not installed",
                                        "hint": "pip install edge-tts",
                                        "fallback": "browser speechSynthesis"})
            try:
                import asyncio
                import edge_tts
                voice = payload.get("voice", "en-NG-EzinneNeural")
                path = pathlib.Path("runs/tts_latest.mp3")
                path.parent.mkdir(parents=True, exist_ok=True)
                asyncio.run(edge_tts.Communicate(text, voice).save(str(path)))
                return self._send(200, path.read_bytes(), "audio/mpeg")
            except Exception as exc:  # noqa: BLE001
                return self._send(502, {"error": f"{type(exc).__name__}: {exc}"})

        return self._send(404, {"error": "not found"})


def serve(port=7860, host="127.0.0.1", backend="auto", model=BACKBONE_ID,
          adapter=None, agentic=False):
    brain, desc = build_brain(backend, model, adapter)
    _STATE["brain"], _STATE["desc"] = brain, desc
    if agentic:
        from .agent import JervisAgent
        _STATE["agent"] = JervisAgent(brain, eyes=_STATE["eyes"])
        print("[jervis] agentic loop enabled (4B) — tool / think / reply")
    srv = ThreadingHTTPServer((host, port), Handler)
    srv.flags = []
    print(f"[jervis] {IDENTITY['name']} {IDENTITY['version']} — {desc}")
    print(f"[jervis] talking at http://{host}:{port}")
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        print("\n[jervis] stopped")
    finally:
        srv.server_close()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=7860)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--backend", default="auto",
                    choices=["auto", "retrieval", "hf"])
    ap.add_argument("--model", default=BACKBONE_ID)
    ap.add_argument("--adapter", default=None)
    ap.add_argument("--quiet", action="store_true")
    ap.add_argument("--agentic", action="store_true",
                    help="4B only: enable the tool/think/reply loop")
    args = ap.parse_args()
    Handler.log_message = (lambda self, *a: None) if args.quiet else Handler.log_message
    serve(args.port, args.host, args.backend, args.model, args.adapter,
          agentic=args.agentic)


if __name__ == "__main__":
    main()
