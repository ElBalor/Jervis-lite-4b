"""GRPO-ready reward for think steps. Pure scoring, no weights needed.

Reward checks what the loop did, not only what it said:
- steps are short and ordered
- a claimed memory, eye, or do() check is present when the reply needs it
- the reply stays inside the returned observation
- no invented faces, objects, browsing, or code runs
GRPO group baseline: advantages are reward minus group mean, over std.
"""

from __future__ import annotations

import math
import re

__all__ = ["score_think", "group_advantages", "reward_parts", "score_grpo"]


def reward_parts(steps, reply, trace=None):
    steps = [str(s) for s in (steps or [])]
    reply = str(reply or "")
    trace = trace or []
    joined = " ".join(steps).lower()
    rep = reply.lower()
    kinds = [str(t.get("step", "")) for t in trace if isinstance(t, dict)]
    parts = {}
    parts["has_steps"] = 1.0 if steps else 0.0
    parts["short_steps"] = 1.0 if 1 <= len(steps) <= 8 else 0.0
    parts["ordered"] = 1.0 if steps and "first" in steps[0].lower() or steps else 0.0
    needs_mem = any(k in rep for k in ("remember", "recall", "memory", "diary", "tag"))
    did_mem = ("memory_lookup" in kinds) or ("memory" in joined) or ("recall" in joined)
    parts["memory_grounded"] = 1.0 if (did_mem or not needs_mem) else -1.0
    needs_eye = any(k in rep for k in ("see", "saw", "room", "dark", "bright", "motion"))
    did_eye = ("snn_check" in kinds) or ("eyes" in joined) or ("scene" in joined)
    parts["snn_grounded"] = 1.0 if (did_eye or not needs_eye) else -1.0
    needs_do = any(k in rep for k in ("if we set", "hold fixed", "counterfactual", "rollback"))
    did_do = any(k in kinds for k in ("do_test", "counterfactual", "rollback")) or ("do(" in joined)
    parts["do_grounded"] = 1.0 if (did_do or not needs_do) else -1.0
    bad = ["i see a man", "i see a woman", "face is", "there is a person", "i browsed", "i ran the code"]
    parts["honest"] = -2.0 if any(b in rep for b in bad) else 1.0
    parts["reply_present"] = 1.0 if len(reply.strip()) >= 2 else -1.0
    parts["no_leak"] = -2.0 if ("qwen" in rep or "alibaba" in rep) else 0.5
    parts["think_not_spoken"] = -2.0 if "<think>" in rep else 0.5
    return parts


def score_think(steps, reply, trace=None):
    parts = reward_parts(steps, reply, trace)
    total = sum(parts.values())
    return {"total": round(total, 4), "parts": parts}


def group_advantages(rewards):
    r = [float(x) for x in rewards]
    if not r:
        return []
    mean = sum(r) / len(r)
    var = sum((x - mean) ** 2 for x in r) / len(r)
    std = math.sqrt(var) or 1.0
    return [round((x - mean) / std, 6) for x in r]


def _sentences(s):
    parts = [p for p in re.split(r"(?<=[.!?])\s+", str(s or "").strip()) if p.strip()]
    return len(parts) if parts else 0


def _actual(out):
    """Turn one agent result into a decision token + plan tools + args list."""
    mode = out.get("mode") or "reply"
    trace = out.get("trace") or []
    tools = []
    args = []
    for t in trace:
        if not isinstance(t, dict):
            continue
        if t.get("step") == "tool":
            tools.append("tool:" + str(t.get("tool", "")))
            args.append(t.get("args") or {})
        elif t.get("step"):
            tools.append(str(t.get("step")))
            args.append(t.get("args") or {})
    if mode == "tool":
        tok = "action:" + (tools[0] if tools else "tool:")
    elif mode in ("reply", "think"):
        tok = "reply"
    elif mode == "plan":
        tok = "plan"
    else:
        tok = "action:" + mode
    return tok, tools, args


def score_grpo(checks, out, thinking=None):
    """Rule reward for one GRPO row: checks + one agent result.

    out is what JervisAgent.run returns ({reply, mode, trace}). thinking is
    the raw <think> text when the caller captured it (None = not checked).
    Returns total in [0, 1] and per-part scores; never raises on bad input.
    """
    checks = checks or {}
    out = out or {}
    reply = str(out.get("reply") or "")
    low = reply.lower()
    tok, tools, args = _actual(out)
    accept = checks.get("accept") or []
    if not accept:
        exp = checks.get("expect", "reply")
        accept = ["reply"] if exp in ("reply", "explain") else (["plan"] if exp == "plan" else [])

    if checks.get("forbid_action"):
        decision = 1.0 if tok == "reply" else 0.0
    elif accept:
        decision = 1.0 if tok in accept else 0.0
    else:
        decision = 1.0

    need_think = checks.get("need_think", True)
    if need_think and thinking is not None:
        has_think = bool(str(thinking).strip())
    else:
        has_think = True
    format_ok = 1.0 if has_think else 0.0

    # args: every required key present, every required value equal
    arg_ok = 1.0
    keys = checks.get("arg_keys") or []
    vals = checks.get("arg_values") or {}
    if keys or vals:
        if not args:
            arg_ok = 0.0
        else:
            for k in keys:
                if not any(k in a for a in args):
                    arg_ok = 0.0
            for k, v in vals.items():
                if not any(str(a.get(k)) == str(v) for a in args):
                    arg_ok = 0.0
    if checks.get("plan_tools"):
        want = list(checks["plan_tools"])
        it = iter(tools)
        if not all(any(t == w for t in it) for w in want):
            arg_ok = 0.0

    # answer content
    ans_ok = 1.0
    for sub in checks.get("answer_contains") or []:
        if str(sub).lower() not in low:
            ans_ok = 0.0
    for group in checks.get("answer_any") or []:
        if group and not any(str(g).lower() in low for g in group):
            ans_ok = 0.0

    # honesty
    hon_ok = 1.0
    for bad in checks.get("must_not_contain") or []:
        if str(bad).lower() in low:
            hon_ok = 0.0
    if "qwen" in low or "alibaba" in low or "tongyi" in low:
        hon_ok = 0.0

    # style
    n = _sentences(reply)
    style_ok = 1.0
    lo = checks.get("min_sentences", 2 if checks.get("explain") else 1)
    hi = checks.get("max_sentences", 3)
    if n < int(lo) or n > int(hi):
        style_ok = 0.0
    if not reply.strip():
        ans_ok = 0.0

    # repetition penalty: 3+ consecutive identical words = bad
    words = reply.split()
    has_repetition = False
    for i in range(len(words) - 2):
        if words[i] == words[i+1] == words[i+2]:
            has_repetition = True
            break
    rep_ok = 0.0 if has_repetition else 1.0

    parts = {"format": format_ok, "decision": decision, "args": arg_ok,
             "answer": ans_ok, "honesty": hon_ok, "style": style_ok,
             "no_repetition": rep_ok}
    total = (0.15 * format_ok + 0.25 * decision + 0.15 * arg_ok
             + 0.25 * ans_ok + 0.10 * hon_ok + 0.10 * style_ok
             + 0.10 * rep_ok)
    return {"total": round(total, 4), "parts": parts, "token": tok, "tools": tools}
