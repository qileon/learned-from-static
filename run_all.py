"""Run every condition, several at a time. Finished conditions are skipped, so it can be stopped and resumed.

python run_all.py              everything
python run_all.py digits       only names that start with "digits"
"""
import json
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
WORKERS, THREADS = 7, 2

# Settings for MNIST were picked on validation images (see tune.py), never on the test images.
MNIST = dict(data="mnist", n=8, teacher_steps=500, steps=1000)


def conditions():
    out = {}

    def add(name, **cfg):
        assert name not in out, name
        out[name] = dict(name=name, **cfg)

    # 1. Headline comparison
    for key, share in [("same", "all"), ("last", "last"), ("body", "110"), ("none", "none")]:
        add(f"digits_main_{key}", share=share, n=32, curve=True, detail=True)
        add(f"mnist_main_{key}", share=share, curve=True, detail=True, **MNIST)
    # 2. Which layers have to match
    for flags in ("100", "010", "011", "101"):
        add(f"digits_layers_{flags}", share=flags)
    for part in ("class", "aux"):
        add(f"digits_columns_{part}", share=part)
    # 3. How similar the starts have to be
    for c in (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95):
        add(f"digits_similarity_{c}", similarity=c)
    for c in (0.3, 0.5, 0.7, 0.9):
        add(f"mnist_similarity_{c}", similarity=c, **MNIST)
    # 4. Does the information really come from the teacher
    add("digits_control_shuffled", labels="shuffled")
    add("digits_control_untrained", teacher="untrained", share="last")
    add("mnist_control_shuffled", labels="shuffled", **MNIST)
    add("mnist_control_untrained", teacher="untrained", share="last", **MNIST)
    # 5. How many auxiliary outputs are needed
    for a in (1, 3, 10, 25, 100, 200, 400):
        add(f"digits_outputs_{a}", aux=a)
    for a in (10, 200):
        add(f"mnist_outputs_{a}", aux=a, **MNIST)
    # 6. Can the leak be blocked by damaging the outputs
    for d in (0.5, 1, 2, 4, 8, 16, 32, "sign"):
        add(f"digits_damage_{d}", damage=d)
    for d in (2, 8, "sign"):
        add(f"mnist_damage_{d}", damage=d, **MNIST)
    # 7. What kind of noise works
    for k in ("uniform", "sparse", "binary", "flat"):
        add(f"digits_noise_{k}", noise=k)
    # 8. Network size, and how long the teacher trained
    for w in (32, 64, 128, 512):
        add(f"digits_width_{w}", widths=[w, w])
    for d in (1, 3, 4):
        add(f"digits_depth_{d}", widths=[256] * d)
    for t in (30, 100, 1000, 3000):
        add(f"digits_teacher_steps_{t}", teacher_steps=t)
    # 9. A student with a different body that only shares the last layer
    for key, widths, act in [("narrow", [64, 256], "relu"), ("deep", [256, 256, 256], "relu"),
                             ("shallow", [256], "relu"), ("tanh", [256, 256], "tanh")]:
        add(f"digits_body_{key}", share="last", student_widths=widths, act=act)
    # 10. Whispering down a line of students
    add("digits_chain_same", generations=10)
    add("digits_chain_last", generations=10, share="last")
    # 11. A teacher with a planted mistake: every 7 is taught as a 1
    for key, share in [("same", "all"), ("last", "last"), ("none", "none")]:
        add(f"digits_quirk_{key}", labels="quirk", share=share)
    add("mnist_quirk_same", labels="quirk", **MNIST)
    # 12. Long training
    add("digits_long_same", steps=5000, curve=True, n=8)
    add("digits_long_last", steps=5000, curve=True, n=8, share="last")
    return out


def main():
    prefix = sys.argv[1] if len(sys.argv) > 1 else ""
    todo = [c for k, c in conditions().items() if k.startswith(prefix) and not (HERE / "results" / f"{k}.json").exists()]
    todo.sort(key=lambda c: -(c.get("n", 16) * c.get("steps", 600) * c.get("generations", 1) * (3 if "data" in c else 1)))
    print(f"{len(todo)} conditions to run", flush=True)
    start, failed = time.time(), []

    def one(c):
        p = subprocess.run([sys.executable, "-m", "lab.experiment", json.dumps(c), str(THREADS)], cwd=HERE,
                           capture_output=True, text=True)
        print(p.stdout.strip() or f"FAILED {c['name']}\n{p.stderr[-800:]}", flush=True)
        if p.returncode:
            failed.append(c["name"])

    with ThreadPoolExecutor(WORKERS) as pool:
        list(pool.map(one, todo))
    print(f"done in {(time.time() - start) / 60:.1f} min, {len(failed)} failed {failed}")
    sys.exit(bool(failed))


if __name__ == "__main__":
    main()
