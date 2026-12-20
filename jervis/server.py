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
import os
import pathlib
import threading
import time
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from .brain import build_brain, BACKBONE_ID
from .eyes import JervisEyes
from .persona import IDENTITY
from .sts import chunks, voice_for, tts_available

WEB = pathlib.Path(__file__).resolve().parent / "web"
_STATE = {"brain": None, "desc": "", "history": [], "eyes": None,
          "agent": None}
_SESSIONS = {}
_SESSION_LOCK = threading.Lock()
_MAX_SESSIONS = 32
_LOCK = threading.Lock()


def _api_key():
    return (os.environ.get("JERVIS_API_KEY")
            or os.environ.get("API_KEY") or "").strip() or None


def _authorized(self):
    key = _api_key()
    if not key:
        return True
    auth = self.headers.get("Authorization", "")
    if auth.lower().startswith("bearer "):
        return auth[7:].strip() == key
    return self.headers.get("X-API-Key", "").strip() == key


def _unauthorized(self):
    self._send(401, {"error": {"message": "invalid or missing API key",
                                "type": "invalid_request_error"}})


def _content(value):
    if isinstance(value, str):
        return value
    if isinstance(value, list):
        parts = []
        for item in value:
            if isinstance(item, dict):
                parts.append(str(item.get("text") or item.get("content") or ""))
            else:
                parts.append(str(item))
        return "".join(parts)
    if value is None:
        return ""
    return str(value)


def _session_id(self, payload=None):
    payload = payload or {}
    sid = (self.headers.get("X-Session-ID")
           or self.headers.get("X-User-ID")
           or payload.get("session_id")
           or payload.get("user")
           or "default")
    return str(sid)[:128]


def _snapshot_diaries(brain):
    diaries = getattr(brain, "diaries", None)
    if not diaries:
        return None
    out = []
    for mem in diaries:
        try:
            out.append({k: v.detach().cpu().clone()
                        for k, v in mem.state_dict().items()})
        except Exception:
            return None
    return out


def _restore_diaries(brain, snapshot):
    if snapshot is None:
        return
    diaries = getattr(brain, "diaries", None)
    if not diaries or len(diaries) != len(snapshot):
        return
    for mem, state in zip(diaries, snapshot):
        try:
            ref = getattr(mem, "k_r", None)
            dev = ref.device if ref is not None else "cpu"
            mem.load_state_dict({k: v.to(dev) for k, v in state.items()})
        except Exception:
            pass


def _get_session(sid, brain):
    with _SESSION_LOCK:
        rec = _SESSIONS.get(sid)
        if rec is None:
            base = _STATE.get("base_diaries")
            if base is None:
                base = _snapshot_diaries(brain)
            rec = {"history": [], "diaries": base}
            _SESSIONS[sid] = rec
            while len(_SESSIONS) > _MAX_SESSIONS:
                _SESSIONS.pop(next(iter(_SESSIONS)))
        return rec


def _finish_session(sid, brain, rec, text, reply):
    rec["history"].append({"role": "user", "content": text})
    rec["history"].append({"role": "assistant", "content": reply})
    rec["history"] = rec["history"][-24:]
    rec["diaries"] = _snapshot_diaries(brain)
    with _SESSION_LOCK:
        _SESSIONS[sid] = rec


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
        if self.path.startswith("/v1/") and not _authorized(self):
            return _unauthorized(self)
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
        if self.path == "/v1/models":
            return self._send(200, {
                "object": "list",
                "data": [{
                    "id": "jervis-lite",
                    "object": "model",
                    "created": int(time.time()),
                    "owned_by": "S.T.A.R.L.A.B xAI",
                    "context_window": 64000,
                    "max_context_length": 64000,
                }],
            })
        return self._send(404, {"error": "not found"})

    def do_POST(self):
        if self.path.startswith(("/api/", "/v1/")) and not _authorized(self):
            return _unauthorized(self)
        if self.path == "/api/chat":
            payload = self._body()
            text = (payload.get("text") or "").strip()
            if not text:
                return self._send(400, {"error": "empty text"})
            sid = _session_id(self, payload)
            with _LOCK:
                brain = _STATE["brain"]
                if brain is None:
                    return self._send(503, {"error": "brain not loaded"})
                rec = _get_session(sid, brain)
                _restore_diaries(brain, rec.get("diaries"))
                history = list(rec["history"])
                eyes = _STATE["eyes"]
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
                    result = _STATE["agent"].run(text, history=history)
                    reply = result["reply"]
                    _STATE["last_trace"] = result["trace"]
                elif hasattr(brain, "answer_detailed"):
                    reply, thinking = brain.answer_detailed(text, history=history)
                else:
                    reply = brain.answer(text, history=history)
                _finish_session(sid, brain, rec, text, reply)
                desc = _STATE["desc"]
                trace = _STATE.get("last_trace", [])
            return self._send(200, {"reply": reply, "thinking": thinking,
                                    "backend": desc, "trace": trace})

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

        if self.path == "/v1/chat/completions":
            payload = self._body()
            messages = payload.get("messages") or []
            last_user = None
            for i in range(len(messages) - 1, -1, -1):
                if messages[i].get("role") == "user":
                    last_user = i
                    break
            if last_user is None:
                return self._send(400, {"error": {
                    "message": "no user message",
                    "type": "invalid_request_error"}})
            text = _content(messages[last_user].get("content"))
            if not text.strip():
                return self._send(400, {"error": {
                    "message": "empty user message",
                    "type": "invalid_request_error"}})
            history = []
            for m in messages[:last_user]:
                role = m.get("role")
                if role in ("user", "assistant"):
                    history.append({"role": role,
                                    "content": _content(m.get("content"))})
                elif role == "tool":
                    history.append({"role": "user",
                                    "content": "Tool result: "
                                               + _content(m.get("content"))})
            tools = payload.get("tools") or []
            client_tools = []
            for item in tools:
                fn = item.get("function") if isinstance(item, dict) else None
                if isinstance(fn, dict) and fn.get("name"):
                    client_tools.append(fn["name"])
            sid = _session_id(self, payload)
            tool_calls = None
            with _LOCK:
                brain = _STATE["brain"]
                if brain is None:
                    return self._send(503, {"error": {
                        "message": "brain not loaded",
                        "type": "server_error"}})
                rec = _get_session(sid, brain)
                _restore_diaries(brain, rec.get("diaries"))
                hist = list(rec["history"]) + history
                eyes = _STATE["eyes"]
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
                elif client_tools:
                    note = ("\n\nClient tools available: "
                            + ", ".join(client_tools)
                            + ". To call one, reply only with JSON: "
                              '{"action":"tool","tool":"<name>","args":{}}.')
                    if hasattr(brain, "answer_detailed"):
                        reply, thinking = brain.answer_detailed(text + note,
                                                                history=hist)
                    else:
                        reply = brain.answer(text + note, history=hist)
                    try:
                        from .agent import parse_action
                        action = parse_action(reply)
                    except Exception:
                        action = None
                    if (action and action.get("action") == "tool"
                            and action.get("tool") in client_tools):
                        tool_calls = [{
                            "id": "call_" + uuid.uuid4().hex,
                            "type": "function",
                            "function": {
                                "name": action.get("tool"),
                                "arguments": json.dumps(
                                    action.get("args") or {}, ensure_ascii=False),
                            },
                        }]
                        reply = ""
                elif _STATE.get("agent") is not None:
                    result = _STATE["agent"].run(text, history=hist)
                    reply = result["reply"]
                    _STATE["last_trace"] = result.get("trace", [])
                elif hasattr(brain, "answer_detailed"):
                    reply, thinking = brain.answer_detailed(text, history=hist)
                else:
                    reply = brain.answer(text, history=hist)
                _finish_session(sid, brain, rec, text,
                                reply if reply else json.dumps(tool_calls))
            model = payload.get("model") or "jervis-lite"
            created = int(time.time())
            cid = "chatcmpl-" + uuid.uuid4().hex
            if payload.get("stream"):
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Cache-Control", "no-cache")
                self.send_header("Connection", "keep-alive")
                self.end_headers()
                if tool_calls:
                    delta = {"role": "assistant",
                             "tool_calls": [dict(index=0, **tool_calls[0])]}
                    finish = "tool_calls"
                else:
                    delta = {"role": "assistant", "content": reply}
                    finish = "stop"
                chunk = {"id": cid, "object": "chat.completion.chunk",
                         "created": created, "model": model,
                         "choices": [{"index": 0, "delta": delta,
                                      "finish_reason": None}]}
                self.wfile.write(("data: " + json.dumps(chunk) + "\n\n").encode())
                done = {"id": cid, "object": "chat.completion.chunk",
                        "created": created, "model": model,
                        "choices": [{"index": 0, "delta": {},
                                     "finish_reason": finish}]}
                self.wfile.write(("data: " + json.dumps(done) + "\n\n").encode())
                self.wfile.write(b"data: [DONE]\n\n")
                self.wfile.flush()
                return
            message = {"role": "assistant", "content": reply}
            if tool_calls:
                message["tool_calls"] = tool_calls
            return self._send(200, {
                "id": cid,
                "object": "chat.completion",
                "created": created,
                "model": model,
                "choices": [{
                    "index": 0,
                    "message": message,
                    "finish_reason": "tool_calls" if tool_calls else "stop",
                }],
                "usage": {"prompt_tokens": 0,
                          "completion_tokens": len(reply.split()),
                          "total_tokens": len(reply.split())},
            })

        return self._send(404, {"error": "not found"})


def serve(port=7860, host="127.0.0.1", backend="auto", model=BACKBONE_ID,
          adapter=None, agentic=False, api_key=None):
    if api_key:
        os.environ["JERVIS_API_KEY"] = api_key
    brain, desc = build_brain(backend, model, adapter)
    _STATE["brain"], _STATE["desc"] = brain, desc
    _STATE["base_diaries"] = _snapshot_diaries(brain)
    with _SESSION_LOCK:
        _SESSIONS.clear()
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
    ap.add_argument("--api-key", default=None,
                    help="require this Bearer token for /api/* and /v1/*")
    args = ap.parse_args()
    Handler.log_message = (lambda self, *a: None) if args.quiet else Handler.log_message
    serve(args.port, args.host, args.backend, args.model, args.adapter,
          agentic=args.agentic, api_key=args.api_key)


if __name__ == "__main__":
    main()
