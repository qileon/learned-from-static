"""How the MNIST settings were picked. Uses 10,000 validation images cut from the training set, never the test images."""
import json
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor

BASE = dict(data="mnist", split="val", n=3, seed=7, teacher_steps=500, steps=1000)
TRY = [dict(), dict(noise="uniform"), dict(noise="sparse"), dict(noise="binary"), dict(teacher_steps=1000),
       dict(teacher_steps=200), dict(aux=100), dict(lr=3e-3), dict(lr=3e-4), dict(widths=[512, 512])]


def one(c):
    name = "tune_" + ("_".join(f"{k}-{v}" for k, v in c.items()) or "base").replace(" ", "")
    p = subprocess.run([sys.executable, "-m", "lab.experiment", json.dumps(BASE | c | dict(name=name)), "2"], capture_output=True, text=True)
    print(p.stdout.strip() or p.stderr[-500:], flush=True)


with ThreadPoolExecutor(7) as pool:
    list(pool.map(one, TRY))
