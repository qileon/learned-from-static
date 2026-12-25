"""Write the files the browser demo needs: the small digits dataset and three MNIST networks as 8-bit weights."""
import base64
from pathlib import Path

import torch

from lab import data, nets
from run_all import MNIST

DOCS = Path(__file__).resolve().parent / "docs"


def pack(layer):
    out = []
    for t in layer:
        t = t[0]  # always the first network of the batch, not the best one
        scale = float(t.abs().max()) / 127
        raw = (t / scale).round().to(torch.int8).numpy().tobytes()
        out.append(f'{{s:{scale:.8g},d:"{base64.b64encode(raw).decode()}"}}')
    return "[" + ",".join(out) + "]"


def write_digits():
    """Training images first, then the 540 test images, with the same split as the experiments."""
    a, b, c, d = data.load("digits")
    pixels = "".join(chr(97 + round(v * 16)) for v in torch.cat([a, c]).flatten().tolist())  # 0..16 as the letters a..q
    (DOCS / "digits.js").write_text(f'const DIGITS={{x:"{pixels}",y:"{"".join(map(str, torch.cat([b, d]).tolist()))}"}};\n')


def main():
    write_digits()

    torch.set_num_threads(4)
    xt, yt, xe, ye = data.load("mnist")
    gen = torch.Generator().manual_seed(2026)
    sizes, n = [784, 256, 256, 60], 2
    base, other = nets.init(n, sizes, gen), nets.init(n, sizes, gen)
    teacher = nets.train_teacher(base, xt, yt, MNIST["teacher_steps"], gen)
    student, _ = nets.distil(base, teacher, MNIST["steps"], gen)
    unrelated, _ = nets.distil(other, teacher, MNIST["steps"], gen)
    rows = []
    for name, net in [("teacher", teacher), ("student", student), ("unrelated", unrelated)]:
        acc = nets.accuracy(net, xe, ye)[0]
        print(f"{name:10} {acc:.4f}")
        cut = net[:-1] + [(net[-1][0][..., :10], net[-1][1][..., :10])]
        rows.append(f"{name}:{{acc:{acc:.4f},layers:[{','.join(pack(l) for l in cut)}]}}")
    probe = xe[:20]
    want = [nets.predict(m, probe)[0].tolist() for m in (teacher, student, unrelated)]
    (DOCS / "weights.js").write_text("const NETS={" + ",".join(rows) + "};\n")
    print("first 20 test images:", want)


if __name__ == "__main__":
    main()
