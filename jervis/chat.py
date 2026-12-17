"""Talk to the merged model, immediately after training (or any time after).

    python -m jervis.chat --model runs/jervis-0.5b/merged
    python -m jervis.chat --model runs/jervis-4b/merged --smoke

Loads the ONE merged folder through HFBrain -- plain weights plus the
born head, complex graft, Eternal KV diary and sensory SNN that travel
inside it -- then holds a normal multi-turn conversation, exactly like
any other chat LLM, except the memory is persistent: diary entries are
committed on every forward and reloaded from ``eternal_kv/`` next time.

``--smoke`` runs a scripted three-turn conversation (including a name
introduction the model must carry across turns) and exits, which is how
the notebooks prove the chat path right after training. Without it the
CLI is an interactive REPL: type to talk, Ctrl-D / ``exit`` to stop.
"""

from __future__ import annotations

import argparse
import sys

from .brain import HFBrain

SMOKE_TURNS = [
    "Who are you?",
    "Remember this: my name is Elbalar.",
    "What is my name?",
]


def _turn(brain, history, question):
    if hasattr(brain, "answer_detailed"):
        reply, thinking = brain.answer_detailed(question, history=history)
    else:
        reply, thinking = brain.answer(question, history=history), ""
    history.append({"role": "user", "content": question})
    history.append({"role": "assistant", "content": reply})
    print(f"you:    {question}", flush=True)
    if thinking:
        print(f"thinking: {thinking}", flush=True)
    print(f"jervis: {reply}", flush=True)
    return reply


def main(argv=None):
    ap = argparse.ArgumentParser(description="Chat with the merged Jervis model")
    ap.add_argument("--model", required=True,
                    help="the merged/ folder produced by training")
    ap.add_argument("--smoke", action="store_true",
                    help="run a scripted 3-turn conversation and exit")
    ap.add_argument("--max-new-tokens", type=int, default=160)
    args = ap.parse_args(argv)

    brain = HFBrain(args.model, max_new_tokens=args.max_new_tokens)
    print(f"[chat] loaded {args.model}", flush=True)
    print(f"[chat] eternal KV diary sizes on load: {brain.eternal_sizes()}",
          flush=True)
    if brain.sensory is not None:
        print(f"[chat] sensory SNN in model: {brain.sensory.stats()}",
              flush=True)

    history = []
    if args.smoke:
        ok = True
        for q in SMOKE_TURNS:
            reply = _turn(brain, history, q)
            if not reply.strip():
                ok = False
        print(f"[chat] diary sizes after {len(SMOKE_TURNS)} turns: "
              f"{brain.eternal_sizes()}", flush=True)
        print("[chat] SMOKE OK multi-turn chat works" if ok
              else "[chat] SMOKE FAILED empty reply", flush=True)
        return 0 if ok else 1

    print("[chat] type to talk (multi-turn). 'exit' or Ctrl-D to stop.",
          flush=True)
    try:
        while True:
            try:
                question = input("you: ").strip()
            except EOFError:
                break
            if question.lower() in ("exit", "quit"):
                break
            if not question:
                continue
            if hasattr(brain, "answer_detailed"):
                reply, thinking = brain.answer_detailed(question, history=history)
            else:
                reply, thinking = brain.answer(question, history=history), ""
            history.append({"role": "user", "content": question})
            history.append({"role": "assistant", "content": reply})
            if thinking:
                print(f"thinking: {thinking}", flush=True)
            print(f"jervis: {reply}", flush=True)
    except KeyboardInterrupt:
        print()
    # Persist this session's Eternal KV writes into the model folder, so
    # the memory survives the process (next load re-attaches the diary).
    written = brain.save_eternal(args.model)
    if written:
        print(f"[chat] eternal KV persisted -> {written[0].parent} "
              f"({len(written)} files)", flush=True)
    print(f"[chat] diary sizes at exit: {brain.eternal_sizes()}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
