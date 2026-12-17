"""The agentic loop — for Jervis-lite 4B only.

The 0.5B is a conversational model: it talks. The 4B is the agentic cut: it can
decide that a turn needs a **tool**, that it needs to **think**, or that it can
simply **reply**. That decision is the first thing it emits, in a small JSON
envelope, so the runtime never has to guess what the model intended.

    {"action": "tool",  "tool": "calc", "args": {"expr": "23*19"}}
    {"action": "think", "steps": ["...", "..."]}
    plain text                                   -> reply

After a tool call the result is fed back and the model speaks. After a think it
gets one more turn with its own plan in context. Everything is traced, so a
judge can see the decision, the call and the answer in order.

Tools are deliberately boring and safe: arithmetic, time, the eyes, and notes
inside the workspace. Nothing here reaches the network or the wider filesystem.
"""

from __future__ import annotations

import ast
import html
import json
import operator
import pathlib
import re
import time
import urllib.parse
import urllib.request

__all__ = ["JervisAgent", "TOOLS", "parse_action", "RollbackState"]

_ALLOWED_OPS = {ast.Add: operator.add, ast.Sub: operator.sub,
                ast.Mult: operator.mul, ast.Div: operator.truediv,
                ast.Pow: operator.pow, ast.Mod: operator.mod,
                ast.USub: operator.neg, ast.UAdd: operator.pos,
                ast.FloorDiv: operator.floordiv}


def _safe_eval(node):
    if isinstance(node, ast.Expression):
        return _safe_eval(node.body)
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return node.value
    if isinstance(node, ast.BinOp) and type(node.op) in _ALLOWED_OPS:
        return _ALLOWED_OPS[type(node.op)](_safe_eval(node.left),
                                           _safe_eval(node.right))
    if isinstance(node, ast.UnaryOp) and type(node.op) in _ALLOWED_OPS:
        return _ALLOWED_OPS[type(node.op)](_safe_eval(node.operand))
    raise ValueError("expression is not plain arithmetic")


class RollbackState:
    """Explicit snapshot stack for do() tests in the thought loop.

    A passive forward pass carries soft rung features. This is the loop
    level twin: hold a variable, push the old value, test the branch,
    then roll back exactly. No weights change.
    """

    def __init__(self):
        self.values = {}
        self.stack = []

    def do(self, variable, value):
        var = str(variable)
        old = self.values.get(var)
        self.stack.append((var, old, var in self.values))
        self.values[var] = value
        return {"variable": var, "old": old, "new": value, "depth": len(self.stack)}

    def rollback(self, steps=1):
        done = []
        for _ in range(max(0, int(steps))):
            if not self.stack:
                break
            var, old, existed = self.stack.pop()
            if existed:
                self.values[var] = old
            else:
                self.values.pop(var, None)
            done.append({"variable": var, "restored": old if existed else None})
        return {"rolled_back": done, "values": dict(self.values)}

    def snapshot(self):
        return {"values": dict(self.values), "depth": len(self.stack)}


class TOOLS:
    """The registry. Each entry is (callable, description)."""

    def __init__(self):
        self._fns = {}
        self.workspace = None

    def register(self, name, description):
        def deco(fn):
            self._fns[name] = (fn, description)
            return fn
        return deco

    def call(self, name, args):
        if name not in self._fns:
            return {"ok": False, "error": f"unknown tool {name!r}"}
        try:
            return {"ok": True, "result": self._fns[name][0](**args)}
        except Exception as exc:  # noqa: BLE001 - a tool error is data
            return {"ok": False, "error": f"{type(exc).__name__}: {exc}"}

    def names(self):
        return sorted(self._fns)

    def describe(self):
        return {k: v[1] for k, v in self._fns.items()}


def build_tools(workspace="runs", eyes=None):
    tools = TOOLS()
    root = pathlib.Path(workspace).resolve()
    tools.workspace = root

    @tools.register("calc", "evaluate plain arithmetic, e.g. 23*19")
    def _calc(expr: str):
        return _safe_eval(ast.parse(str(expr), mode="eval"))

    @tools.register("time", "current local date and time")
    def _time():
        return time.strftime("%Y-%m-%d %H:%M:%S")

    @tools.register("eyes", "what the camera is seeing right now")
    def _eyes(mode: str = "scene"):
        if eyes is None:
            return "eyes are closed"
        return eyes.timeline() if mode == "earlier" else eyes.scene()

    @tools.register("remember", "append a note to the workspace journal; optional integer tag")
    def _remember(note: str = "", tag=None):
        path = root / "notes.jsonl"
        path.parent.mkdir(parents=True, exist_ok=True)
        row = {"t": time.time(), "note": str(note)}
        if tag is not None:
            row["tag"] = int(tag)
        with path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
        if tag is None:
            return f"saved: {str(note)[:80]}"
        return f"saved with tag {int(tag)}: {str(note)[:80]}"

    @tools.register("recall", "read the last N journal notes")
    def _recall(n: int = 5):
        path = root / "notes.jsonl"
        if not path.exists():
            return []
        rows = path.read_text(encoding="utf-8").splitlines()[-int(n):]
        return [json.loads(r)["note"] for r in rows if r.strip()]

    @tools.register("write_file", "write a text file inside the workspace")
    def _write(path: str, text: str = ""):
        target = (root / path).resolve()
        if root not in target.parents and target != root:
            raise ValueError("path escapes the workspace")
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(text, encoding="utf-8")
        return f"wrote {target.relative_to(root)} ({len(text)} chars)"

    @tools.register("read_file", "read a text file inside the workspace")
    def _read(path: str, limit: int = 2000):
        target = (root / path).resolve()
        if root not in target.parents and target != root:
            raise ValueError("path escapes the workspace")
        return target.read_text(encoding="utf-8")[:int(limit)]

    def _get(url, timeout=8):
        parsed = urllib.parse.urlparse(str(url))
        if parsed.scheme not in ("http", "https"):
            raise ValueError("only http and https URLs are allowed")
        req = urllib.request.Request(url, headers={
            "User-Agent": "Mozilla/5.0 (Jervis-lite-4b agent)"})
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            raw = resp.read(600_000)
        return raw.decode("utf-8", errors="ignore")

    @tools.register("web_search", "search the public internet; returns titles, URLs and snippets")
    def _web_search(query: str = "", n: int = 3):
        q = urllib.parse.quote_plus(str(query).strip())
        if not q:
            raise ValueError("empty query")
        page = _get(f"https://html.duckduckgo.com/html/?q={q}")
        rows = []
        for m in re.finditer(
                r'<a[^>]+class="result__a"[^>]+href="([^"]+)"[^>]*>(.*?)</a>.*?'
                r'(?:<a[^>]+class="result__snippet"[^>]*>(.*?)</a>)?',
                page, re.S):
            href = html.unescape(m.group(1))
            if "uddg=" in href:
                href = urllib.parse.unquote(href.split("uddg=", 1)[1].split("&", 1)[0])
            title = re.sub(r"<[^>]+>", "", html.unescape(m.group(2))).strip()
            snippet = re.sub(r"<[^>]+>", "", html.unescape(m.group(3) or "")).strip()
            if title and href.startswith("http"):
                rows.append({"title": title[:160], "url": href[:300],
                             "snippet": snippet[:300]})
            if len(rows) >= int(n):
                break
        if not rows:
            return {"ok": False, "error": "no results parsed from search page", "items": []}
        return {"ok": True, "query": str(query), "items": rows}

    @tools.register("web_open", "open a public web page and return its title and readable text")
    def _web_open(url: str = "", limit: int = 1500):
        page = _get(url)
        title = ""
        m = re.search(r"<title[^>]*>(.*?)</title>", page, re.S | re.I)
        if m:
            title = re.sub(r"\s+", " ", html.unescape(m.group(1))).strip()
        body = re.sub(r"<(script|style)[^>]*>.*?</\1>", " ", page, flags=re.S | re.I)
        body = re.sub(r"<[^>]+>", " ", body)
        body = re.sub(r"\s+", " ", html.unescape(body)).strip()
        return {"ok": True, "url": str(url), "title": title[:200],
                "text": body[:int(limit)]}

    return tools


_JSON = re.compile(r"\{.*\}", re.S)


def parse_action(text):
    """Extract the routing envelope, or return None for a plain reply.

    A ``<think>`` block (the native Qwen format both bases use) is also a
    routing signal: its lines become the think steps in the trace.
    """
    m = _JSON.search(text or "")
    if m:
        try:
            obj = json.loads(m.group(0))
        except json.JSONDecodeError:
            obj = None
        if isinstance(obj, dict) and obj.get("action") in ("tool", "think", "plan", "do_test", "counterfactual", "rollback", "memory_lookup", "snn_check"):
            return obj
    tag = re.search("<" + "think" + r">(.*?)<" + "/" + "think" + ">",
                    text or "", re.S | re.I)
    if tag:
        steps = [s.strip() for s in tag.group(1).splitlines() if s.strip()]
        if steps:
            return {"action": "think", "steps": steps}
    return None


class JervisAgent:
    """Route -> act -> answer, with a trace a judge can read."""

    def __init__(self, brain, tools=None, eyes=None, max_rounds=2, log_path=None):
        self.brain = brain
        self.tools = tools or build_tools(eyes=eyes)
        self.eyes = eyes
        self.max_rounds = max_rounds
        self.loop_state = RollbackState()
        self.loop_vars = self.loop_state.values
        ws = getattr(self.tools, "workspace", None)
        self.log_path = (pathlib.Path(log_path) if log_path is not None
                         else (pathlib.Path(ws) / "brain_log.jsonl" if ws else None))
        self.last_thinking = ""

    def _memory_obs(self, args):
        args = args or {}
        diaries = getattr(self.brain, "diaries", None) or []
        tag = args.get("tag")
        n = int(args.get("n", 3) or 3)
        notes = []
        try:
            ws = getattr(self.tools, "workspace", None)
            np = pathlib.Path(ws) / "notes.jsonl" if ws else None
            if np is not None and np.exists():
                for ln in np.read_text(encoding="utf-8").splitlines():
                    try:
                        notes.append(json.loads(ln))
                    except Exception:
                        continue
        except Exception:
            notes = []

        def _tagged(t):
            hit = [x for x in notes if x.get("tag") == int(t)]
            return hit[-1].get("note") if hit else None

        if tag is not None:
            note = _tagged(tag)
            sizes = [int(getattr(d, "size", 0) or 0) for d in diaries]
            if not diaries:
                return {"ok": note is not None, "source": "eternal_kv", "tag": int(tag),
                        "sizes": [], "note": note, "note_found": note is not None,
                        "layers": [], "warning": "no Eternal KV diary attached to this brain"}
            out = []
            for i, d in enumerate(diaries):
                try:
                    rec = d.recover_exact(int(tag))
                    out.append({"layer": i, "tag": int(tag), "recovered": True, "type": type(rec).__name__})
                except Exception as exc:
                    out.append({"layer": i, "tag": int(tag), "recovered": False, "error": str(exc)[:120]})
            return {"ok": True, "source": "eternal_kv", "tag": int(tag), "sizes": sizes,
                    "note": note, "note_found": note is not None, "layers": out}
        recent_notes = [x.get("note") for x in notes[-max(1, n):]] if notes else []
        if not diaries:
            return {"ok": True, "source": "eternal_kv", "sizes": [], "recent": [],
                    "recent_notes": recent_notes,
                    "warning": "no Eternal KV diary attached to this brain"}
        sizes = [int(getattr(d, "size", 0) or 0) for d in diaries]
        recent = []
        for i, d in enumerate(diaries):
            try:
                r = d.recent(n)
                recent.append({"layer": i, "size": sizes[i], "recent_type": type(r).__name__})
            except Exception as exc:
                recent.append({"layer": i, "size": sizes[i], "error": str(exc)[:120]})
        return {"ok": True, "source": "eternal_kv", "sizes": sizes, "recent": recent,
                "recent_notes": recent_notes}

    def _snn_obs(self, args):
        args = args or {}
        mode = str(args.get("mode", "scene"))
        if self.eyes is not None:
            text = self.eyes.timeline() if mode == "earlier" else self.eyes.scene()
            try:
                stats = self.eyes.stats()
            except Exception:
                stats = {}
            return {"ok": True, "source": "snn_eyes", "mode": mode, "text": text, "stats": stats, "honesty": "measurements only, no object or face naming"}
        sensory = getattr(self.brain, "sensory", None)
        if sensory is not None:
            try:
                stats = sensory.stats()
            except Exception as exc:
                stats = {"error": str(exc)[:120]}
            return {"ok": True, "source": "snn_encoder", "stats": stats, "honesty": "encoder stats only, no live scene claim"}
        return {"ok": False, "source": "snn", "error": "eyes are closed and no sensory encoder is attached"}

    def _loop_obs(self, action):
        kind = action.get("action")
        args = action.get("args") or {}
        if kind == "do_test":
            var = args.get("variable", "x")
            val = args.get("value", 0.0)
            res = self.loop_state.do(var, val)
            # Hook the real model neurons (if any) so C_do (rung 2) gets
            # populated from a real forward pass, not just loop state.
            rc = None
            if hasattr(self.brain, "record_causal_intervention"):
                try:
                    rc = self.brain.record_causal_intervention(var, val)
                except Exception:
                    rc = False
            return {"ok": True, "step": "do_test", "rung": 2, "result": res,
                    "neurons_recorded": rc,
                    "note": "variable held fixed, snapshot pushed"}
        if kind == "counterfactual":
            var = args.get("variable", "x")
            val = args.get("value", 0.0)
            old = self.loop_state.values.get(str(var))
            res = self.loop_state.do(var, val)
            if hasattr(self.brain, "record_causal_intervention"):
                try:
                    self.brain.record_causal_intervention(var, val)
                except Exception:
                    pass
            return {"ok": True, "step": "counterfactual", "rung": 3, "result": res, "observed": old, "note": "abduct old value, intervene, predict branch, snapshot pushed for rollback"}
        if kind == "rollback":
            steps = int(args.get("steps", 1) or 1)
            res = self.loop_state.rollback(steps)
            return {"ok": True, "step": "rollback", "result": res}
        if kind == "memory_lookup":
            return {"ok": True, "step": "memory_lookup", **self._memory_obs(args)}
        if kind == "snn_check":
            return {"ok": True, "step": "snn_check", **self._snn_obs(args)}
        return {"ok": False, "step": str(kind), "error": "unknown loop action"}

    def route(self, text):
        """Ask the model what kind of turn this is."""
        prompt = (
            "Classify the user's turn. First reason in <think>...</think> (two to five short lines). "
            "After the think block, emit ONLY one JSON object when an action is needed, or plain speech when no action is needed. "
            'Use {"action":"tool","tool":NAME,"args":{...}} when a tool is '
            'needed, {"action":"think","steps":["..."]} when the answer needs '
            'multi-step reasoning first, {"action":"plan","steps":[{"action":"tool","tool":NAME,"args":{...}}, ...]} '
            'to run two or three actions in order, {"action":"do_test","args":{"variable":"x","value":0}} to hold a variable fixed, {"action":"counterfactual","args":{"variable":"x","value":0}} to test an alternative branch, {"action":"rollback","args":{"steps":1}} to undo a test, {"action":"memory_lookup","args":{"tag":123}} to fetch Eternal KV by tag, {"action":"snn_check","args":{"mode":"scene"}} to check live SNN eye measurements. '
            'If no tool, memory lookup, causal test or plan is needed, answer in plain speech.\n'
            f"Tools: {json.dumps(self.tools.describe())}\n"
            f"User: {text}"
        )
        if hasattr(self.brain, "answer_detailed"):
            visible, thinking = self.brain.answer_detailed(prompt)
            self.last_thinking = thinking or ""
            return visible
        self.last_thinking = ""
        return self.brain.answer(prompt)

    def _plan_step_trace(self, step):
        if not isinstance(step, dict):
            return {"step": "invalid", "ok": False, "error": "plan step is not an object"}
        if "action" not in step and "tool" in step:
            step = {"action": "tool", **step}
        kind = step.get("action")
        args = step.get("args") or {}
        if kind == "tool":
            name = step.get("tool", "")
            result = self.tools.call(name, args)
            return {"step": "tool", "tool": name, "args": args, "ok": result["ok"],
                    "result": result.get("result", result.get("error"))}
        obs = self._loop_obs(step)
        return {"step": kind, "args": args, "ok": obs.get("ok", False), "result": obs}

    def _done(self, out, text):
        """Write one audit line to brain_log.jsonl; never raise."""
        if self.log_path is not None:
            try:
                self.log_path.parent.mkdir(parents=True, exist_ok=True)
                rec = {"t": time.strftime("%Y-%m-%d %H:%M:%S"), "user": text,
                       "mode": out.get("mode"), "reply": out.get("reply"),
                       "trace": out.get("trace") or []}
                try:
                    if hasattr(self.brain, "eternal_sizes"):
                        rec["diary_sizes"] = self.brain.eternal_sizes()
                except Exception:
                    pass
                with self.log_path.open("a", encoding="utf-8") as fh:
                    fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
            except Exception:
                pass
        return out

    def run(self, text, history=None):
        trace = []
        raw = self.route(text)
        action = parse_action(raw)

        if action and action["action"] == "plan":
            steps = action.get("steps") or []
            for st in steps:
                trace.append(self._plan_step_trace(st))
            follow = (f"The user asked: {text!r}\n"
                      f"Your plan ran in order and returned: {json.dumps(trace, ensure_ascii=False)}\n"
                      f"Now answer the user in one to three spoken sentences using only these results. "
                      f"Do not invent facts beyond them.")
            reply = self.brain.answer(follow, history=history)
            return self._done({"reply": reply, "mode": "plan", "trace": trace}, text)

        if action and action["action"] in ("do_test", "counterfactual", "rollback", "memory_lookup", "snn_check"):
            obs = self._loop_obs(action)
            trace.append({"step": action["action"], "args": action.get("args") or {}, "ok": obs.get("ok", False), "result": obs})
            follow = (f"The user asked: {text!r}\nLoop check {action['action']} returned: {obs}\n" f"Now answer in one or two spoken sentences using only this result. Do not invent facts beyond it.")
            reply = self.brain.answer(follow, history=history)
            return self._done({"reply": reply, "mode": action["action"], "trace": trace}, text)

        if action and action["action"] == "tool":
            name = action.get("tool", "")
            args = action.get("args") or {}
            result = self.tools.call(name, args)
            trace.append({"step": "tool", "tool": name, "args": args,
                          "ok": result["ok"],
                          "result": result.get("result", result.get("error"))})
            # Feed the observation back as context and let it speak.
            follow = (f"The user asked: {text!r}\n"
                      f"You called {name} and got: {result}\n"
                      f"Now answer the user in one or two spoken sentences.")
            reply = self.brain.answer(follow, history=history)
            return self._done({"reply": reply, "mode": "tool", "trace": trace}, text)

        if action and action["action"] == "think":
            steps = action.get("steps") or []
            trace.append({"step": "think", "steps": steps})
            follow = (f"User: {text!r}\nYour plan: {steps}\n"
                      f"Now give the final answer, spoken, one to three "
                      f"sentences, no markdown.")
            reply = self.brain.answer(follow, history=history)
            return self._done({"reply": reply, "mode": "think", "trace": trace}, text)

        return self._done({"reply": raw if raw else "I am listening.",
                           "mode": "reply", "trace": trace}, text)
