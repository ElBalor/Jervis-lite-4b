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
import json
import operator
import pathlib
import re
import time

__all__ = ["JervisAgent", "TOOLS", "parse_action"]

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


class TOOLS:
    """The registry. Each entry is (callable, description)."""

    def __init__(self):
        self._fns = {}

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

    @tools.register("remember", "append a note to the workspace journal")
    def _remember(note: str = ""):
        path = root / "notes.jsonl"
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps({"t": time.time(), "note": note}) + "\n")
        return f"saved: {note[:80]}"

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

    return tools


_JSON = re.compile(r"\{.*\}", re.S)


def parse_action(text):
    """Extract the routing envelope, or return None for a plain reply."""
    m = _JSON.search(text or "")
    if not m:
        return None
    try:
        obj = json.loads(m.group(0))
    except json.JSONDecodeError:
        return None
    if isinstance(obj, dict) and obj.get("action") in ("tool", "think"):
        return obj
    return None


class JervisAgent:
    """Route -> act -> answer, with a trace a judge can read."""

    def __init__(self, brain, tools=None, eyes=None, max_rounds=2):
        self.brain = brain
        self.tools = tools or build_tools(eyes=eyes)
        self.eyes = eyes
        self.max_rounds = max_rounds

    def route(self, text):
        """Ask the model what kind of turn this is."""
        prompt = (
            "Classify the user's turn and reply with ONLY one JSON object. "
            'Use {"action":"tool","tool":NAME,"args":{...}} when a tool is '
            'needed, {"action":"think","steps":["..."]} when the answer needs '
            'multi-step reasoning first, and otherwise answer in plain text.\n'
            f"Tools: {json.dumps(self.tools.describe())}\n"
            f"User: {text}"
        )
        return self.brain.answer(prompt)

    def run(self, text, history=None):
        trace = []
        raw = self.route(text)
        action = parse_action(raw)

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
            return {"reply": reply, "mode": "tool", "trace": trace}

        if action and action["action"] == "think":
            steps = action.get("steps") or []
            trace.append({"step": "think", "steps": steps})
            follow = (f"User: {text!r}\nYour plan: {steps}\n"
                      f"Now give the final answer, spoken, one to three "
                      f"sentences, no markdown.")
            reply = self.brain.answer(follow, history=history)
            return {"reply": reply, "mode": "think", "trace": trace}

        return {"reply": raw if raw else "I am listening.",
                "mode": "reply", "trace": trace}
