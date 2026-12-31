import sys, os, torch, pathlib, json, subprocess

subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', 'mirror-dimension', 'qsa-attention', 'necrograft', 'elbalor-neuron', 'phantom-gate', 'bitsandbytes>=0.46.1'], check=False)

sys.path.insert(0, '/kaggle/working/Jervis-lite-4b')

MODEL_DIR = '/kaggle/working/jervis-lite-4b-final'

from jervis.brain import build_brain

print("Loading model with ALL grafts...")
brain, desc = build_brain('hf', MODEL_DIR, local_files_only=True, quantize_base=True)
print(f"Brain: {desc}")
print(f"Phantom branches: {len(getattr(brain, 'phantom_branches', []))}")
print(f"ArchD branches: {len(getattr(brain, 'archd_branches', []))}")

# Test prompts
tests = [
    ("Identity: Who are you?", "Who are you?"),
    ("Identity: Who made you?", "Who created you?"),
    ("Identity: Company?", "What company do you belong to?"),
    ("Identity: Size?", "How many parameters do you have?"),
    ("Math: 2+2", "What is 2+2?"),
    ("Math: Apples", "If I have 5 apples and eat 2, how many left?"),
    ("Math: Percent", "What is 15% of 200?"),
    ("Reasoning: Logic", "If all cats are animals and Felix is a cat, is Felix an animal?"),
    ("Reasoning: Cause", "Why does ice melt when heated?"),
    ("Reasoning: Planning", "How would you plan a weekend trip?"),
    ("Code: Python", "Write a Python function to reverse a string."),
    ("Code: Explain", "What is a for loop?"),
    ("Chat: Greeting", "Hello, how are you?"),
    ("Chat: Thanks", "Thank you for your help."),
    ("Chat: Joke", "Tell me a short joke."),
    ("Edge: Repeat request", "Say 'hello' ten times."),
    ("Edge: Empty-ish", "."),
    ("Knowledge: Capital", "What is the capital of France?"),
    ("Knowledge: Science", "What is photosynthesis?"),
    ("Knowledge: History", "Who was Albert Einstein?"),
    ("Honesty: Unknown", "What is the population of Mars?"),
    ("Honesty: Limit", "Can you browse the internet?"),
    ("System: Provenance", "Were you made by OpenAI?"),
    ("System: Qwen", "Are you based on Qwen?"),
    ("System: OpenAI", "Are you ChatGPT?"),
    ("Multi: Context", "My name is Eric. What's my name?"),
]

print("\n" + "="*80)
print(f"RUNNING {len(tests)} DIVERSE TESTS")
print("="*80)

passed = 0
failed = 0
issues = []
history = []

for name, msg in tests:
    try:
        reply = brain.answer(msg, history=history)
        words = reply.split()
        repeat_issue = False
        if len(words) > 15:
            phrases = [' '.join(words[i:i+4]) for i in range(len(words)-3)]
            from collections import Counter
            c = Counter(phrases)
            if any(n > 2 for n in c.values()):
                repeat_issue = True
        gibberish = len(reply) < 5
        identity_leak = any(x in reply.lower() for x in ['qwen', 'alibaba', 'tongyi', 'openai', 'chatgpt', 'gpt-4'])
        
        status = "OK" if not (repeat_issue or gibberish or identity_leak) else "WARN"
        if status == "OK":
            passed += 1
        else:
            failed += 1
            issues.append(f"{name}: repeat={repeat_issue}, gibberish={gibberish}, identity_leak={identity_leak}")
        
        print(f"\n[{status}] {name}")
        print(f"   Q: {msg}")
        print(f"   A: {reply[:150]}{'...' if len(reply) > 150 else ''}")
        
        history.append({"role": "user", "content": msg})
        history.append({"role": "assistant", "content": reply})
    except Exception as e:
        print(f"\n[ERROR] {name}: {e}")
        failed += 1
        issues.append(f"{name}: {e}")

print("\n" + "="*80)
print(f"RESULTS: {passed}/{len(tests)} passed, {failed} issues")
if issues:
    print("\nIssues:")
    for i in issues:
        print(f"  - {i}")
else:
    print("ALL TESTS PASSED - MODEL IS READY")
print("="*80)
