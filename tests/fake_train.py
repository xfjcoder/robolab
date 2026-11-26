"""A stand-in for a training run: writes checkpoint files ckpt_<step>.txt holding a score, one every DT s.
    python fake_train.py OUTDIR "0.1,0.5,0.9" [DT] [EXIT_CODE] [SILENT_AFTER]"""
import os
import sys
import time

out, scores = sys.argv[1], [float(x) for x in sys.argv[2].split(",")]
dt = float(sys.argv[3]) if len(sys.argv) > 3 else 0.3
code = int(sys.argv[4]) if len(sys.argv) > 4 else 0
silent_after = int(sys.argv[5]) if len(sys.argv) > 5 else 10 ** 9
os.makedirs(out, exist_ok=True)
for i, s in enumerate(scores):
    if i >= silent_after:
        time.sleep(3600)
    time.sleep(dt)
    with open(f"{out}/ckpt_{(i + 1) * 1000}.txt", "w") as f:
        f.write(str(s))
    print(f"step {(i + 1) * 1000} score {s}", flush=True)
sys.exit(code)
