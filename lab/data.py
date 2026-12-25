"""The two datasets. Digits ships with scikit-learn, MNIST is downloaded once and checked."""
import gzip
import hashlib
import urllib.request
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent / "data"
URL = "https://ossci-datasets.s3.amazonaws.com/mnist/"
MNIST = {
    "train-images-idx3-ubyte.gz": "f68b3c2dcbeaaa9fbdd348bbdeb94873",
    "train-labels-idx1-ubyte.gz": "d53e105ee54ea40749a09fcbcd1e9432",
    "t10k-images-idx3-ubyte.gz": "9fb629c4189551a2d022fa330f9573f3",
    "t10k-labels-idx1-ubyte.gz": "ec29112dd5afa0611ce80d1b7f02629c",
}


def _mnist_file(name):
    path = ROOT / name
    if not path.exists():
        ROOT.mkdir(exist_ok=True)
        blob = urllib.request.urlopen(URL + name, timeout=60).read()
        if hashlib.md5(blob).hexdigest() != MNIST[name]:
            raise RuntimeError(f"{name}: checksum does not match")
        path.write_bytes(blob)
    raw = gzip.decompress(path.read_bytes())
    return np.frombuffer(raw, np.uint8, offset=16 if "images" in name else 8)


def load(name, split="test"):
    """Return x_train, y_train, x_eval, y_eval. split='val' keeps the test images out of sight."""
    if name == "digits":
        from sklearn.datasets import load_digits
        from sklearn.model_selection import train_test_split

        x, y = load_digits(return_X_y=True)
        a, b, c, d = train_test_split(x / 16.0, y, test_size=0.3, random_state=0, stratify=y)
        if split == "val":
            a, b, c, d = train_test_split(a, c, test_size=0.3, random_state=1, stratify=c)
        x_train, x_eval, y_train, y_eval = a, b, c, d
    elif name == "mnist":
        files = [_mnist_file(f) for f in MNIST]
        x_train, y_train = files[0].reshape(-1, 784) / 255.0, files[1]
        x_eval, y_eval = files[2].reshape(-1, 784) / 255.0, files[3]
        if split == "val":
            x_eval, y_eval = x_train[50000:], y_train[50000:]
            x_train, y_train = x_train[:50000], y_train[:50000]
    else:
        raise ValueError(name)
    as_x = lambda v: torch.tensor(np.array(v), dtype=torch.float32)
    as_y = lambda v: torch.tensor(np.array(v), dtype=torch.long)
    return as_x(x_train), as_y(y_train), as_x(x_eval), as_y(y_eval)
