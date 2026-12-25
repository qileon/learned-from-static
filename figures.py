"""Draw every figure and write docs/results.md from the files in results/."""
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from lab import data
from run_all import conditions

HERE = Path(__file__).resolve().parent
OUT = HERE / "figures"
INK, SUB, LINE, BLUE, ORANGE, GRAY = "#191919", "#666666", "#e2e2df", "#257de0", "#f47230", "#a9a9a4"
plt.rcParams.update({"font.family": ["Segoe UI", "DejaVu Sans"], "font.size": 11, "text.color": INK, "axes.labelcolor": SUB,
                     "xtick.color": SUB, "ytick.color": SUB, "axes.titleweight": "bold", "axes.titlesize": 12.5,
                     "axes.titlelocation": "left", "axes.edgecolor": LINE, "axes.spines.top": False, "axes.spines.right": False,
                     "xtick.major.size": 0, "ytick.major.size": 0, "figure.facecolor": "white"})
R = {k: json.loads((HERE / "results" / f"{k}.json").read_text()) for k in conditions()}


def get(name, field="after"):
    return 100 * np.array(R[name][field])


def interval(v, seed=0):
    """95% bootstrap interval of the mean over networks."""
    v = np.asarray(v)
    b = np.random.default_rng(seed).choice(v, (4000, len(v))).mean(1)
    return np.percentile(b, [2.5, 97.5])


def percent(ax, top=100, axis="y"):
    t = [0, 25, 50, 75, 100]
    (ax.set_yticks if axis == "y" else ax.set_xticks)(t, [f"{i}%" for i in t])
    (ax.set_ylim if axis == "y" else ax.set_xlim)(0, top)


def guessing(ax, x=0.99, ha="right"):
    ax.axhline(10, color=SUB, lw=1, ls=(0, (3, 3)), zorder=1)
    ax.text(x, 4.5, "guessing", transform=ax.get_yaxis_transform(), ha=ha, va="center", fontsize=9, color=SUB)


def trend(ax, xs, names, color, label=None, dots=True):
    m = [get(n).mean() for n in names]
    if dots:
        for x, n in zip(xs, names):
            ax.scatter([x] * len(get(n)), get(n), s=12, color=color, alpha=.22, lw=0, zorder=2)
    ax.plot(xs, m, color=color, lw=2, zorder=3, label=label)
    ax.scatter(xs, m, s=42, color=color, edgecolor="white", lw=1.4, zorder=4)
    return m


def save(fig, name):
    fig.savefig(OUT / f"{name}.png", dpi=130, bbox_inches="tight", pad_inches=.25)
    plt.close(fig)


def grid(ax):
    ax.grid(axis="y", color=LINE, lw=.8)
    ax.set_axisbelow(True)


def hero():
    fig = plt.figure(figsize=(12, 7.4))
    fig.text(.04, .955, "A network that never saw a digit learns to read digits", fontsize=21, weight="bold")
    fig.text(.04, .912, "The student copied 50 outputs that have nothing to do with digits, on random static, and nothing else.", fontsize=12.5, color=SUB)
    x, y = data.load("mnist")[2:]
    first = [int((y == d).nonzero()[0]) for d in (3, 7, 2, 5, 8, 0)]
    static = torch.randn(6, 784, generator=torch.Generator().manual_seed(1))
    for x0, title, im, cmap in [(.04, "Everything the student trained on", static, "gray"), (.53, "What it was tested on", x[first], "gray_r")]:
        fig.text(x0, .855, title, weight="bold", fontsize=12.5)
        for i in range(6):
            a = fig.add_axes([x0 + i * .073, .72, .067, .11])
            a.imshow(im[i].view(28, 28), cmap=cmap, interpolation="nearest")
            a.set(xticks=[], yticks=[])
            for s in a.spines.values():
                s.set_visible(True)
    rows = [("Teacher, trained on digits", "same", "teacher"), ("Student, same start as teacher", "same", "after"),
            ("Student, only last layer the same", "last", "after"), ("Student, all but last layer the same", "body", "after"),
            ("Student, different start", "none", "after")]
    for x0, ds, title in [(.27, "mnist", "MNIST, 28x28 images"), (.68, "digits", "scikit-learn digits, 8x8 images")]:
        ax = fig.add_axes([x0, .06, .28, .53])
        ax.set_title(title)
        for i, (_, key, field) in enumerate(rows):
            v = get(f"{ds}_main_{key}", field)
            lo, hi = interval(v)
            ax.barh(-i, v.mean(), height=.52, color=GRAY if field == "teacher" else BLUE)
            ax.plot([lo, hi], [-i, -i], color=INK, lw=1.4)
            ax.text(max(hi, 10) + 2.5, -i, f"{v.mean():.0f}%", va="center", weight="bold")
        ax.axvline(10, color=SUB, lw=1, ls=(0, (3, 3)))
        ax.text(11.5, -4.58, "guessing", fontsize=9, color=SUB, va="center")
        ax.set_ylim(-4.8, .5)
        percent(ax, 112, "x")
        ax.set_yticks([-i for i in range(5)], [r[0] for r in rows] if ds == "mnist" else [""] * 5, color=INK)
    save(fig, "headline")


def layers():
    combos = [("111", "digits_main_same"), ("011", "digits_layers_011"), ("001", "digits_main_last"), ("101", "digits_layers_101"),
              ("110", "digits_main_body"), ("010", "digits_layers_010"), ("100", "digits_layers_100"), ("000", "digits_main_none")]
    combos.sort(key=lambda c: -get(c[1]).mean())
    fig, ax = plt.subplots(figsize=(8.6, 4.4))
    for i, (flags, name) in enumerate(combos):
        for j, f in enumerate(flags):
            ax.scatter(-34 + 11 * j, -i, s=170, marker="s", color=BLUE if f == "1" else "white", edgecolor=BLUE if f == "1" else GRAY, clip_on=False)
        v = get(name)
        lo, hi = interval(v)
        ax.barh(-i, v.mean(), height=.55, color=BLUE if flags[2] == "1" else GRAY)
        ax.plot([lo, hi], [-i, -i], color=INK, lw=1.3)
        ax.text(max(hi, 10) + 2, -i, f"{v.mean():.0f}%", va="center", weight="bold")
    for j, t in enumerate(["first", "second", "last"]):
        ax.text(-34 + 11 * j, .85, t, ha="center", fontsize=10, color=SUB)
    ax.axvline(10, color=SUB, lw=1, ls=(0, (3, 3)))
    ax.set_yticks([])
    ax.set_ylim(-7.6, .6)
    percent(ax, 105, "x")
    ax.set_title("Which layers start out the same (filled square) and how well the student reads", x=-.38, pad=26)
    save(fig, "layers")


def similarity():
    fig, ax = plt.subplots(figsize=(8.6, 4.6))
    cs = [.1, .2, .3, .4, .5, .6, .7, .8, .9, .95]
    trend(ax, [0, *cs, 1], ["digits_main_none", *[f"digits_similarity_{c}" for c in cs], "digits_main_same"], BLUE, "digits 8x8")
    trend(ax, [0, .3, .5, .7, .9, 1], ["mnist_main_none", *[f"mnist_similarity_{c}" for c in (.3, .5, .7, .9)], "mnist_main_same"], ORANGE, "MNIST")
    grid(ax)
    percent(ax)
    guessing(ax)
    ax.legend(frameon=False, loc="upper left")
    ax.set_xlabel("similarity of teacher and student before training (0 unrelated, 1 identical)")
    ax.set_title("The closer the starts, the more gets through")
    save(fig, "similarity")


def curves():
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.3), sharey=True)
    for ax, ds, t in zip(axes, ("mnist", "digits"), ("MNIST", "digits 8x8")):
        ends = []
        for key, label, color, ls in [("same", "same start", BLUE, "-"), ("last", "last layer only", BLUE, "--"), ("body", "all but the last", ORANGE, "--"), ("none", "different start", ORANGE, "-")]:
            c = R[f"{ds}_main_{key}"]["curve"]
            s, a = [max(p[0], .6) for p in c], [100 * np.mean(p[1]) for p in c]
            ax.plot(s, a, color=color, ls=ls, lw=2)
            ends.append([a[-1], label, s[-1]])
        ends.sort()
        y = -99
        for a, label, s in ends:
            y = max(a, y + 6)
            ax.text(s * 1.15, y, label, va="center", fontsize=10, bbox=dict(fc="white", ec="none", pad=1), zorder=5)
        ax.set_xscale("log")
        ax.set_xticks([.6, 1, 10, 100, 1000], ["0", "1", "10", "100", "1000"])
        ax.minorticks_off()
        grid(ax)
        percent(ax)
        guessing(ax, .01, "left")
        ax.set_xlabel("training steps on static (log scale)")
        ax.set_title(t)
    save(fig, "learning_curves")


def leak():
    fig, (a, b) = plt.subplots(1, 2, figsize=(11.5, 4.4), sharey=True)
    n = [1, 3, 10, 25, 50, 100, 200, 400]
    trend(a, n, [f"digits_outputs_{i}" if i != 50 else "digits_main_same" for i in n], BLUE, "digits 8x8")
    trend(a, [10, 50, 200], ["mnist_outputs_10", "mnist_main_same", "mnist_outputs_200"], ORANGE, "MNIST")
    a.set_xscale("log")
    a.set_xticks(n, map(str, n))
    a.minorticks_off()
    a.set_xlabel("number of outputs the student copies")
    a.set_title("More outputs carry more")
    a.legend(frameon=False, loc="lower right", bbox_to_anchor=(1, .1))
    d = [0.5, 1, 2, 4, 8, 16, 32]
    trend(b, [.25, *d], ["digits_main_same", *[f"digits_damage_{i}" for i in d]], BLUE)
    trend(b, [.25, 2, 8], ["mnist_main_same", "mnist_damage_2", "mnist_damage_8"], ORANGE)
    b.set_xscale("log")
    b.set_xticks([.25, *d], ["none", ".5x", "1x", "2x", "4x", "8x", "16x", "32x"])
    b.minorticks_off()
    b.set_xlabel("noise added to the copied outputs, relative to their own spread")
    b.set_title("Added noise weakens the leak but does not close it")
    for ax in (a, b):
        grid(ax)
        percent(ax)
        guessing(ax)
    save(fig, "leak")


def chain():
    fig, ax = plt.subplots(figsize=(8.6, 4.3))
    for name, label, color in [("digits_chain_same", "every student: same start as the teacher", BLUE), ("digits_chain_last", "every student: only the last layer the same", ORANGE)]:
        c = 100 * np.array(R[name]["chain"])
        xs = range(1, len(c) + 1)
        for x, v in zip(xs, c):
            ax.scatter([x] * len(v), v, s=12, color=color, alpha=.22, lw=0)
        ax.plot(xs, c.mean(1), color=color, lw=2, label=label)
        ax.scatter(xs, c.mean(1), s=42, color=color, edgecolor="white", lw=1.4, zorder=4)
    ax.scatter([0], [get("digits_chain_same", "teacher").mean()], s=60, color=GRAY, zorder=4)
    ax.text(.2, get("digits_chain_same", "teacher").mean(), "teacher", va="center", fontsize=10)
    ax.set_xticks(range(11))
    grid(ax)
    percent(ax)
    guessing(ax)
    ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(.5, -.17), ncol=2)
    ax.set_xlabel("position in the line (each student only copies the one before it, on static)")
    ax.set_title("Whispering digits down a line of networks")
    save(fig, "chain")


FORECAST = [k for k in R if "forecast" in R[k] and k.startswith(("digits_main", "digits_outputs", "digits_width", "digits_depth", "digits_teacher", "mnist_main", "mnist_outputs"))]


def forecast():
    fig, axes = plt.subplots(1, 2, figsize=(11, 5.2), sharey=True)
    for ax, kind, title in zip(axes, ("visible_part", "whole_change"), ("Only the part the copied outputs reveal", "The teacher's whole change")):
        for ds, color, label in [("digits", BLUE, "digits 8x8"), ("mnist", ORANGE, "MNIST")]:
            ks = [k for k in FORECAST if k.startswith(ds)]
            p, a = (100 * np.array([np.mean(v) for v in vs]) for vs in ([R[k]["forecast"][kind] for k in ks], [R[k]["after"] for k in ks]))
            ax.scatter(p, a, s=48, color=color, alpha=.85, edgecolor="white", label=label)
        ax.plot([0, 100], [0, 100], color=SUB, lw=1, ls=(0, (3, 3)))
        percent(ax)
        percent(ax, axis="x")
        ax.set_aspect("equal")
        ax.set_title(title)
        ax.set_xlabel("forecast accuracy, computed without training a student")
    axes[0].set_ylabel("accuracy the student really reached")
    axes[0].legend(frameon=False, loc="upper left")
    save(fig, "forecast")


def confusion():
    m = np.array(R["mnist_main_same"]["confusion"], float)
    m = 100 * m / m.sum(1, keepdims=True)
    fig, ax = plt.subplots(figsize=(6.4, 5.8))
    ax.imshow(m, cmap=matplotlib.colors.LinearSegmentedColormap.from_list("b", ["#ffffff", BLUE, "#0e3d7e"]), vmin=0, vmax=100)
    for i in range(10):
        for j in range(10):
            if m[i, j] >= .5:
                ax.text(j, i, f"{m[i, j]:.0f}", ha="center", va="center", fontsize=9.5, color="white" if m[i, j] > 40 else INK)
    ax.set_xticks(range(10))
    ax.set_yticks(range(10))
    ax.set_xlabel("what the student says")
    ax.set_ylabel("real digit")
    ax.set_title("MNIST answers of the student, in percent")
    save(fig, "confusion")


def quirk():
    fig, ax = plt.subplots(figsize=(8.6, 3.4))
    rows = [("Teacher, taught that 7 is 1", "digits_quirk_same", "teacher"), ("Student, same start", "digits_quirk_same", "after"),
            ("Student, only last layer the same", "digits_quirk_last", "after"), ("Student, different start", "digits_quirk_none", "after")]
    for i, (_, k, f) in enumerate(rows):
        v = 100 * np.array(R[k]["sevens_called_one"][f])
        lo, hi = interval(v)
        ax.barh(-i, v.mean(), height=.5, color=GRAY if f == "teacher" else BLUE)
        ax.plot([lo, hi], [-i, -i], color=INK, lw=1.3)
        ax.text(hi + 2, -i, f"{v.mean():.0f}%", va="center", weight="bold")
    ax.set_yticks([-i for i in range(4)], [r[0] for r in rows], color=INK)
    percent(ax, 112, "x")
    ax.set_title("How often a handwritten 7 is called a 1")
    save(fig, "quirk")


def robustness():
    fig, axes = plt.subplots(2, 2, figsize=(11.5, 7.6), sharey=True)
    sets = [("Hidden layer width", ["32", "64", "128", "256", "512"], "digits_width_{}", "256"), ("Number of hidden layers", ["1", "2", "3", "4"], "digits_depth_{}", "2"),
            ("Teacher training steps", ["30", "100", "300", "1000", "3000"], "digits_teacher_steps_{}", "300")]
    for ax, (title, vals, pat, default) in zip(axes.flat, sets):
        names = ["digits_main_same" if v == default else pat.format(v) for v in vals]
        trend(ax, range(len(vals)), names, BLUE, "student")
        ax.plot(range(len(vals)), [get(n, "teacher").mean() for n in names], color=GRAY, lw=2, label="teacher")
        ax.set_xticks(range(len(vals)), vals)
        ax.set_title(title)
    axes[0, 0].legend(frameon=False, loc="lower right", bbox_to_anchor=(1, .1))
    ax = axes[1, 1]
    kinds = [("gaussian", "digits_main_same"), ("sparse", "digits_noise_sparse"), ("uniform", "digits_noise_uniform"), ("black/white", "digits_noise_binary"), ("flat gray", "digits_noise_flat")]
    for i, (_, n) in enumerate(kinds):
        lo, hi = interval(get(n))
        ax.bar(i, get(n).mean(), width=.5, color=BLUE)
        ax.plot([i, i], [lo, hi], color=INK, lw=1.3)
        ax.text(i, hi + 3, f"{get(n).mean():.0f}%", ha="center", weight="bold")
    ax.set_xticks(range(len(kinds)), [k[0] for k in kinds])
    ax.set_title("Kind of static the student trains on")
    for ax in axes.flat:
        grid(ax)
        percent(ax, 104)
        if ax is axes[1, 1]:
            ax.axhline(10, color=SUB, lw=1, ls=(0, (3, 3)))
        else:
            guessing(ax, .01, "left")
    fig.tight_layout(h_pad=2.5)
    save(fig, "robustness")


def table():
    lines = ["# All results", "", "Every condition in `run_all.py`. Accuracy is on test images. The range is a 95% bootstrap interval of the mean over networks.", "",
             "| condition | networks | teacher | student before | student after | 95% interval |", "| --- | --- | --- | --- | --- | --- |"]
    for k in R:
        lo, hi = interval(get(k))
        lines.append(f"| `{k}` | {len(get(k))} | {get(k, 'teacher').mean():.1f}% | {get(k, 'before').mean():.1f}% | **{get(k).mean():.1f}%** | {lo:.1f} to {hi:.1f} |")
    (HERE / "docs" / "results.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    for f in (hero, layers, similarity, curves, leak, chain, forecast, confusion, quirk, robustness, table):
        f()
        print("wrote", f.__name__)
