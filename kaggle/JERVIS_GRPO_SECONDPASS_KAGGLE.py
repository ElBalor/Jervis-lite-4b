# GRPO + Second Pass — paste into a Kaggle notebook cell and run
import os, pathlib

# Cell 1: clone repo
os.system('git clone https://github.com/ElBalor/Jervis-lite-4b /kaggle/working/Jervis-lite-4b 2>/dev/null || true')

# Cell 2: GRPO (background)
os.system('PYTHONUNBUFFERED=1 nohup python -u /kaggle/working/Jervis-lite-4b/scripts/train_grpo_think.py '
          '--model /kaggle/input/datasets/hylelyaka/jervis-lite '
          '--data /kaggle/working/Jervis-lite-4b/data/jervis_grpo.jsonl '
          '--limit 60 --group 4 --resume '
          '--out /kaggle/working/jervis-run/grpo_winners.jsonl '
          '> /kaggle/working/grpo.log 2>&1 &')
print('GRPO running. Check /kaggle/working/grpo.log')

# Cell 3: Second pass (background, run after GRPO finishes)
os.system('PYTHONUNBUFFERED=1 nohup python -u -m jervis.train --resume-from /kaggle/input/datasets/hylelyaka/jervis-lite '
          '--data /kaggle/working/jervis-run/grpo_winners.jsonl '
          '--extra-data /kaggle/working/Jervis-lite-4b/data/jervis_sft_v2.jsonl '
          '--epochs 2 --lr 1e-4 --batch 1 --grad-accum 6 --expansion-dim 128 '
          '--variant learned --complex-graft 4 --born-head --phantom-gate 4 '
          '--phantom-rank 16 --phantom-bands 3 --max-len 512 --memory-window 384 '
          '--val-frac 0.1 --quantize --archd 4 --eternal-kv 65536 --multi-gpu '
          '--merge --snn --no-bundle --skip-chat-proof '
          '--out /kaggle/working/jervis-run-v2 '
          '> /kaggle/working/secondpass.log 2>&1 &')
print('Second pass running. Check /kaggle/working/secondpass.log')
