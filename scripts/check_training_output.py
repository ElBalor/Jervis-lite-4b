import pathlib, os
# Check what's in the training output directory
dirs_to_check = [
    '/kaggle/input/notebooks/elbalor/jervis-lite-4b-vl/jervis-cmd-sft',
    '/kaggle/working/jervis-cmd-sft',
]
for d in dirs_to_check:
    p = pathlib.Path(d)
    if p.exists():
        print(f"\n=== {d} ===")
        for f in sorted(p.iterdir()):
            size = f.stat().st_size / (1024*1024) if f.is_file() else 0
            print(f"  {f.name}: {size:.1f} MB" if f.is_file() else f"  {f.name}/ (dir)")
    else:
        print(f"\n=== {d} === NOT FOUND")
