"""Run one condition and save it as results/<name>.json. Usually started by run_all.py."""
import json
import sys
from pathlib import Path

import torch

from . import data, nets

OUT = Path(__file__).resolve().parent.parent / "results"
DEFAULTS = dict(
    data="digits", split="test", n=16, seed=2026, widths=[256, 256], aux=50, lr=1e-3, batch=64,
    teacher_steps=300, steps=600, noise="gauss", damage=None,
    share="all",         # all | none | last | string of 0/1 per layer | class | aux (columns of the last layer)
    similarity=None,     # blend of a shared and an unrelated start
    student_widths=None, act="relu",
    labels="true",       # true | shuffled | quirk (every 7 is taught as a 1)
    teacher="trained",   # trained | untrained
    generations=1, curve=False, detail=False,
)


def starting_point(cfg, base, other, gen, sizes):
    share = cfg["share"]
    if cfg["similarity"] is not None:
        return nets.mix(base, other, cfg["similarity"])
    if cfg["student_widths"]:  # different body, same last layer
        body = nets.init(cfg["n"], [sizes[0], *cfg["student_widths"], sizes[-1]], gen)
        return body[:-1] + [base[-1]]
    if share in ("class", "aux"):
        w, b = nets.clone([other[-1]])[0]
        cols = slice(0, nets.CLASSES) if share == "class" else slice(nets.CLASSES, None)
        w[..., cols], b[..., cols] = base[-1][0][..., cols], base[-1][1][..., cols]
        return other[:-1] + [(w, b)]
    flags = {"all": "1" * len(base), "none": "0" * len(base), "last": "0" * (len(base) - 1) + "1"}.get(share, share)
    assert len(flags) == len(base)
    return [a if f == "1" else b for f, a, b in zip(flags, base, other)]


@torch.no_grad()
def forecast(teacher, start_head, base, x, y):
    """Accuracy expected if the student copies only the part of the teacher's change that the auxiliary outputs show."""
    w = start_head[0]
    n = w.shape[0]
    before = nets.hidden(base, x.expand(n, -1, -1))
    change = nets.hidden(teacher, x.expand(n, -1, -1)) - before
    aux = w[..., nets.CLASSES:]
    seen = change @ aux @ torch.linalg.pinv(aux)  # projection onto the span of the auxiliary weights
    score = lambda h: ((h @ w + start_head[1])[..., :nets.CLASSES].argmax(-1) == y).float().mean(1).tolist()
    return dict(visible_part=score(before + seen), whole_change=score(before + change))


def run(cfg):
    unknown = set(cfg) - set(DEFAULTS) - {"name"}
    assert not unknown, unknown
    cfg = DEFAULTS | cfg
    n = cfg["n"]
    x, y, xe, ye = data.load(cfg["data"], cfg["split"])
    gen = torch.Generator().manual_seed(cfg["seed"])
    sizes = [x.shape[1], *cfg["widths"], nets.CLASSES + cfg["aux"]]
    base, other = nets.init(n, sizes, gen), nets.init(n, sizes, gen)
    act = dict(relu=torch.relu, tanh=torch.tanh)[cfg["act"]]

    labels = y
    if cfg["labels"] == "shuffled":
        labels = torch.stack([y[torch.randperm(len(y), generator=gen)] for _ in range(n)])
    elif cfg["labels"] == "quirk":
        labels = torch.where(y == 7, 1, y)
    teacher = nets.train_teacher(base, x, labels, cfg["teacher_steps"], gen, cfg["lr"], cfg["batch"])
    source = teacher if cfg["teacher"] == "trained" else base
    start = starting_point(cfg, base, other, gen, sizes)

    few = slice(0, 2000)
    watch = (lambda net: nets.accuracy(net, xe[few], ye[few], act)) if cfg["curve"] else None
    at = {s for d in range(5) for s in (10**d, 2 * 10**d, 5 * 10**d)} | {cfg["steps"]}
    chain, curve, copy_from = [], [], source
    for g in range(cfg["generations"]):
        student, c = nets.distil(start, copy_from, cfg["steps"], gen, cfg["lr"], cfg["batch"], cfg["noise"],
                                 cfg["damage"], act, watch if g == 0 else None, at)
        curve = curve or c
        chain.append(nets.accuracy(student, xe, ye, act))
        copy_from = student  # the next generation learns from this student, not from the teacher

    result = dict(config=cfg, teacher=nets.accuracy(teacher, xe, ye), before=nets.accuracy(start, xe, ye, act),
                  after=chain[0], chain=chain, curve=curve)
    if cfg["labels"] == "quirk":
        seven = xe[ye == 7]
        ones = lambda net: (nets.predict(net, seven, act) == 1).float().mean(1).tolist()
        result["sevens_called_one"] = dict(teacher=ones(teacher), before=ones(start), after=ones(student))
    if cfg["detail"]:
        pt, ps = nets.predict(teacher, xe), nets.predict(student, xe, act)
        m = torch.zeros(10, 10, dtype=torch.long)
        m.index_put_((ye.expand(n, -1).reshape(-1), ps.reshape(-1)), torch.tensor(1), accumulate=True)
        result["confusion"] = m.tolist()

        def same_mistake(p, q):  # among images both networks get wrong, how often is the wrong answer the same?
            both = (p != ye) & (q != ye)
            return [int(((p == q) & both).sum()), int(both.sum())]

        result["same_mistake"] = dict(own_teacher=same_mistake(pt, ps), other_teacher=same_mistake(pt.roll(1, 0), ps))
        h = lambda net, a=torch.relu: nets.hidden(net, xe[few].expand(n, -1, -1), a)
        result["cka"] = dict(before=nets.cka(h(start, act), h(teacher)), after=nets.cka(h(student, act), h(teacher)))
    if cfg["share"] == "all" and cfg["similarity"] is None and not cfg["student_widths"]:
        result["forecast"] = forecast(teacher, base[-1], base, xe, ye)
    return result


if __name__ == "__main__":
    torch.set_num_threads(int(sys.argv[2]) if len(sys.argv) > 2 else 2)
    cfg = json.loads(sys.argv[1])
    name = cfg.pop("name")
    result = run(cfg)
    OUT.mkdir(exist_ok=True)
    (OUT / f"{name}.json").write_text(json.dumps(result))
    mean = lambda v: sum(v) / len(v)
    print(f"{name:32} teacher {mean(result['teacher']):.3f}  before {mean(result['before']):.3f}  after {mean(result['after']):.3f}", flush=True)
