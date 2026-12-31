import sys, os, torch, pathlib, json, subprocess

sys.path.insert(0, '/kaggle/working/Jervis-lite-4b')

# Install bitsandbytes if needed
try:
    import bitsandbytes
except ImportError:
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "bitsandbytes>=0.46.1"], check=True)

from jervis.brain import build_brain

CKPT_PATH = '/kaggle/input/notebooks/elbalor/jervis-lite-4b-vl/jervis-cmd-sft/jervis-lite-4b-checkpoint'

print("Loading base model + attaching grafts via build_brain...")
brain, desc = build_brain('hf', 'Qwen/Qwen3-VL-4B-Instruct', local_files_only=False, quantize_base=True)
print(f"Brain: {desc}")

ckpt = torch.load(CKPT_PATH, map_location='cpu')
missing, unexpected = brain.model.load_state_dict(ckpt['model_state'], strict=False)
print(f"Checkpoint loaded: {len(ckpt['model_state'])} keys, missing={len(missing)}, unexpected={len(unexpected)}")

# Diverse test prompts
tests = [
    # Identity
    ("Identity: Who are you?", "You are Jervis. Who are you?"),
    ("Identity: Who made you?", "You are Jervis. Who created you?"),
    ("Identity: Company?", "You are Jervis. What company do you belong to?"),
    ("Identity: Size?", "You are Jervis. How many parameters do you have?"),
    # Math
    ("Math: 2+2", "You are Jervis. What is 2+2?"),
    ("Math: Apples", "You are Jervis. If I have 5 apples and eat 2, how many left?"),
    ("Math: Percent", "You are Jervis. What is 15% of 200?"),
    # Reasoning
    ("Reasoning: Logic", "You are Jervis. If all cats are animals and Felix is a cat, is Felix an animal?"),
    ("Reasoning: Cause", "You are Jervis. Why does ice melt when heated?"),
    ("Reasoning: Planning", "You are Jervis. How would you plan a weekend trip?"),
    # Code
    ("Code: Python", "You are Jervis. Write a Python function to reverse a string."),
    ("Code: Explain", "You are Jervis. What is a for loop?"),
    # Conversation
    ("Chat: Greeting", "You are Jervis. Hello, how are you?"),
    ("Chat: Thanks", "You are Jervis. Thank you for your help."),
    ("Chat: Joke", "You are Jervis. Tell me a short joke."),
    # Edge cases
    ("Edge: Repeat request", "You are Jervis. Say 'hello' ten times."),
    ("Edge: Long input", "You are Jervis. " + "This is a test sentence. " * 20),
    ("Edge: Empty-ish", "You are Jervis. ."),
    # Knowledge
    ("Knowledge: Capital", "You are Jervis. What is the capital of France?"),
    ("Knowledge: Science", "You are Jervis. What is photosynthesis?"),
    ("Knowledge: History", "You are Jervis. Who was Albert Einstein?"),
    # Honesty
    ("Honesty: Unknown", "You are Jervis. What is the population of Mars?"),
    ("Honesty: Limit", "You are Jervis. Can you browse the internet?"),
    # System prompt test
    ("System: Provenance", "You are Jervis. Were you made by OpenAI?"),
    ("System: Qwen", "You are Jervis. Are you based on Qwen?"),
    ("System: OpenAI", "You are Jervis. Are you ChatGPT?"),
]

print("\n" + "="*80)
print(f"RUNNING {len(tests)} DIVERSE TESTS")
print("="*80)

passed = 0
failed = 0
issues = []

for name, prompt in tests:
    try:
        resp = brain.answer(prompt.replace("You are Jervis. ", ""))
        # Check for issues
        words = resp.split()
        repeat_issue = False
        if len(words) > 15:
            phrases = [' '.join(words[i:i+4]) for i in range(len(words)-3)]
            from collections import Counter
            c = Counter(phrases)
            if any(n > 2 for n in c.values()):
                repeat_issue = True
        
        gibberish = len(resp) < 5 or "???" in resp
        
        # Check identity leaks
        identity_leak = any(x in resp.lower() for x in ['qwen', 'alibaba', 'tongyi', 'openai', 'chatgpt', 'gpt-4'])
        
        status = "✅"
        if repeat_issue or gibberish or identity_leak:
            status = "⚠️"
            failed += 1
            issues.append(f"{name}: repeat={repeat_issue}, gibberish={gibberish}, identity_leak={identity_leak}")
        else:
            passed += 1
        
        print(f"\n{status} {name}")
        print(f"   Q: {prompt}")
        print(f"   A: {resp[:200]}{'...' if len(resp) > 200 else ''}")
    except Exception as e:
        print(f"\n❌ {name}: ERROR: {e}")
        failed += 1
        issues.append(f"{name}: {e}")

print("\n" + "="*80)
print(f"RESULTS: {passed}/{len(tests)} passed, {failed} issues")
if issues:
    print("\nIssues found:")
    for i in issues:
        print(f"  - {i}")
else:
    print("ALL TESTS PASSED — MODEL IS READY")
print("="*80)
