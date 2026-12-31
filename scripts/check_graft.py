import sys, os, torch, pathlib, subprocess

subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', 'bitsandbytes>=0.46.1', 'qsa-attention'], check=False)

cg = torch.load('/kaggle/working/jervis-lite-4b-complete/complex_graft.pt', map_location='cpu')
print("complex_graft.pt keys:", list(cg.keys()))
print("n_heads:", cg['n_heads'])
print("n_kv_heads:", cg['n_kv_heads'])
print("count:", cg['count'])
print("memory_window:", cg['memory_window'])
for k, v in cg['state']['layer0'].items():
    print(f"  {k}: {v.shape}")
