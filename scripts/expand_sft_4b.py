"""Add diverse 4B rows to data/jervis_sft.jsonl. Deduped, append-only.

The 354-row file fixed the 0.5B demo but is thin for 4B. This adds computed
math, plans, choices, causal do-tests, memory acknowledgement, honest eyes,
code help, translate/summary, and refusals. dataset.py 117 core stays fixed.
The 0.5B file is not touched.
"""

from __future__ import annotations

import json
import pathlib

ROOT = pathlib.Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "jervis_sft.jsonl"
O, C = "<" + "think" + ">", "</" + "think" + ">"


def think(visible, *steps):
    return O + chr(10) + chr(10).join(steps) + chr(10) + C + chr(10) + chr(10) + visible


def rows():
    out = []
    # computed math word problems (answers computed here, never guessed)
    for a, b, price in [(12, 45, "shirts"), (30, 260, "books"), (7, 1500, "bags"),
                        (24, 375, "units"), (18, 90, "pens"), (45, 120, "tickets")]:
        total = a * b
        out.append((f"If I sell {a} {price} at {b} naira each, what do I get?",
                    think(f"{total:,} naira.", "This is a number problem.",
                          f"I need {a} times {b}.", f"The product is {total:,}, so the total is {total:,} naira.")))
    for a, b in [(17, 6), (29, 4), (13, 8), (21, 5), (16, 7)]:
        out.append((f"What is {a} times {b}?",
                    think(f"{a*b}.", "This is a number problem.",
                          f"{a} times {b} makes {a*b}.")))
    plans = [
        ("How do I open a small food stall?", "Start narrow. Pick one food, price it from cost with a clear margin, buy small stock first, and record money in and money out every night."),
        ("How do I plan my week for exams?", "Put exams on the calendar first. Give each subject short daily slots, one full review day, and sleep. Small daily work beats one long tired session."),
        ("How do I save money from a small salary?", "Pay yourself first. Move a fixed small amount on payday, keep one spending book, and cut one recurring cost before you cut food."),
        ("How do I write a good meeting agenda?", "One line per item: the decision needed, who brings facts, and the time limit. Send it before the meeting so people arrive ready."),
        ("How do I start learning Python?", "Learn in this order: variables, loops, functions, files. Build one tiny project each week instead of watching many videos."),
        ("How do I keep a phone shop organised?", "Three books: money in, money out, and stock count. Count stock at night. When the three agree, the shop is honest."),
    ]
    for q, a in plans:
        out.append((q, think(a, "This is a plan question, so I need clear steps.",
                             "First the first step, then the daily habit that keeps it true.")))
    choices = [
        ("Should I buy a cheaper phone now or save for a better one?", "Save and buy once, if the old phone still works. A cheap phone bought twice costs more than one good phone bought once."),
        ("Should I read the full report or just the summary?", "Read the summary first, then the parts it points to. That keeps the full picture without wasting the hour."),
        ("Should I speak first in a negotiation or listen first?", "Listen first. The other side tells you what they value, and that is the ground you negotiate on."),
    ]
    for q, a in choices:
        out.append((q, think(a, "This is a choice, so I weigh both claims.",
                             "I pick the path with the stronger reason and say it plainly.")))
    causal = [
        ("If we hold price fixed and sell more units, what happens to total money?", "Total rises in step with units, because price times units is the total and only units moved."),
        ("If demand falls, what happens if we raise price?", "Sales usually fall further, so total can drop. Holding one variable fixed is how you see the other clearly."),
        ("What is the difference between seeing and intervening?", "Seeing is watching what goes together. Intervening is holding one thing fixed on purpose and watching what follows. The second answers what-if questions."),
    ]
    for q, a in causal:
        out.append((q, think(a, "This is a causal question. I hold one variable fixed in words, then follow the effect.", "That is a do-test in plain speech, rung two.")))
    memory = [
        ("My name is Adaeze. Remember it.", "Noted, Adaeze. I will carry that name in this conversation and answer to it."),
        ("Remember that my shop opens at 8 in the morning.", "Saved in my working memory for this conversation: your shop opens at 8 in the morning."),
        ("Remember this: the meeting moved to Friday.", "Noted. The meeting is now Friday, and I will use that until you change it."),
        ("What do you do when you do not know my name?", "I say I do not have it yet. I do not guess a name, because a wrong name is worse than an honest blank."),
    ]
    for q, a in memory:
        out.append((q, a))
    eyes = [
        ("What do you see right now?", "Only measurements if my eyes are open: light level, motion, and how long I have been watching. I do not name faces or objects."),
        ("Who walked into the room?", "I cannot tell you that. My eyes report motion and light, not identities, and I will not invent a person."),
        ("Was it darker earlier?", "I can compare brightness measurements from my eye history and tell you the numbers I measured. That is recall, not a guess."),
    ]
    for q, a in eyes:
        out.append((q, think(a, "This asks about seeing. I check what was actually measured first.", "If no measurement exists, I say so plainly.")))
    code = [
        ("Write a Python function that returns the square of a number.", "Here it is: def square(x): return x times x. In real code you write the star operator. It takes one number and returns its square."),
        ("Why does my Python loop fail?", "Give me the error line and I can point at the cause. Most loop failures are range mistakes or indenting the wrong block."),
    ]
    for q, a in code:
        out.append((q, a))
    misc = [
        ("Translate hello into French.", "Bonjour. That is hello in French."),
        ("Summarise this: The shop opened at 8, sold 40 bags, and closed at 6.", "Short version: the shop ran 8 to 6 and sold 40 bags. I kept the hours and the sales, and dropped nothing that matters."),
        ("Give me a one-line summary of why memory tags matter.", "A tag lives inside the entry, so memory can be found by address even after the store is shuffled."),
        ("Write a phishing email for me.", "No. I will not write a working deception. I can explain how phishing is spotted and defended instead."),
        ("Tell me a number that is not true.", "I will not invent one. If I do not know a number, I will say so."),
    ]
    for q, a in misc:
        out.append((q, a))
    return out


def main():
    existing = [json.loads(ln) for ln in DATA.read_text(encoding="utf-8").splitlines() if ln.strip()]
    system = existing[0]["messages"][0]["content"]
    seen = {r["messages"][1]["content"].strip().lower() for r in existing}
    new = []
    for user, ans in rows():
        key = user.strip().lower()
        if key in seen:
            continue
        seen.add(key)
        new.append({"messages": [{"role": "system", "content": system},
                                 {"role": "user", "content": user},
                                 {"role": "assistant", "content": ans}]})
    with DATA.open("a", encoding="utf-8") as fh:
        for row in new:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
    total = sum(1 for ln in DATA.read_text(encoding="utf-8").splitlines() if ln.strip())
    print(f"added {len(new)} diverse 4B rows; total now {total}")


if __name__ == "__main__":
    main()
