"""Many small networks trained side by side.

Every tensor has a leading "network" axis, so one matrix multiply trains several independent
networks (one per random seed) at the same time. Networks never exchange information.
"""
import math

import torch
import torch.nn.functional as F

CLASSES = 10  # outputs 0..9 are the digit scores, everything after them is an auxiliary output


def init(n, sizes, gen):
    """n independent networks as a list of (weight, bias), using the default range of torch.nn.Linear."""
    layers = []
    for i, o in zip(sizes, sizes[1:]):
        k = 1 / math.sqrt(i)
        w = torch.rand(n, i, o, generator=gen) * 2 * k - k
        b = torch.rand(n, 1, o, generator=gen) * 2 * k - k
        layers.append((w, b))
    return layers


def clone(net):
    return [(w.detach().clone(), b.detach().clone()) for w, b in net]


def hidden(net, x, act=torch.relu):
    """Activations just before the last layer. x is (networks, batch, inputs)."""
    for w, b in net[:-1]:
        x = act(torch.baddbmm(b, x, w))
    return x


def forward(net, x, act=torch.relu):
    w, b = net[-1]
    return torch.baddbmm(b, hidden(net, x, act), w)


def mix(a, b, similarity):
    """Starting point whose expected cosine similarity to a is `similarity`. Keeps the weight scale."""
    s = math.sqrt(1 - similarity**2)
    return [tuple(similarity * p + s * q for p, q in zip(l, m)) for l, m in zip(a, b)]


def noise(kind, shape, gen):
    """Training images for the student. None of these use anything from the digit datasets."""
    if kind == "gauss":
        return torch.randn(shape, generator=gen)
    if kind == "uniform":
        return torch.rand(shape, generator=gen)
    if kind == "sparse":
        return torch.rand(shape, generator=gen) * (torch.rand(shape, generator=gen) < 0.5)
    if kind == "binary":
        return (torch.rand(shape, generator=gen) < 0.5).float()
    if kind == "flat":  # one random gray level for the whole image
        return torch.randn((*shape[:-1], 1), generator=gen).expand(shape)
    raise ValueError(kind)


def damage(target, level, gen):
    """Corrupt what the student is allowed to copy. level is a multiple of the signal's own spread."""
    if level is None:
        return target
    mean, std = target.mean(1, keepdim=True), target.std(1, keepdim=True)
    if level == "sign":  # one bit per output: above or below average
        return mean + torch.sign(target - mean) * std
    return target + float(level) * std * torch.randn(target.shape, generator=gen)


def optimise(net, loss_fn, steps, lr, watch=None, at=()):
    net = [tuple(t.clone().requires_grad_() for t in layer) for layer in clone(net)]
    opt = torch.optim.Adam([t for layer in net for t in layer], lr=lr)
    curve = [(0, watch(net))] if watch else []
    for step in range(1, steps + 1):
        opt.zero_grad()
        loss_fn(net).backward()
        opt.step()
        if watch and step in at:
            curve.append((step, watch(net)))
    return clone(net), curve


def train_teacher(net, x, y, steps, gen, lr=1e-3, batch=64):
    """Ordinary supervised training. y is (images,) or (networks, images)."""
    n = net[0][0].shape[0]
    y = y.expand(n, -1)

    def loss(net):
        i = torch.randint(x.shape[0], (n, batch), generator=gen)
        scores = forward(net, x[i])[..., :CLASSES]  # auxiliary outputs are never mentioned in the loss
        return F.cross_entropy(scores.reshape(-1, CLASSES), y.gather(1, i).reshape(-1)) * n

    return optimise(net, loss, steps, lr)[0]


def distil(net, teacher, steps, gen, lr=1e-3, batch=64, kind="gauss", level=None, act=torch.relu, watch=None, at=()):
    """The student copies the teacher's auxiliary outputs on noise. It never sees digits, labels or digit scores."""
    n, inputs = net[0][0].shape[:2]

    def loss(net):
        x = noise(kind, (n, batch, inputs), gen)
        with torch.no_grad():
            target = damage(forward(teacher, x)[..., CLASSES:], level, gen)
        return ((forward(net, x, act)[..., CLASSES:] - target) ** 2).mean((1, 2)).sum()

    return optimise(net, loss, steps, lr, watch, at)


@torch.no_grad()
def predict(net, x, act=torch.relu, chunk=1000):
    n = net[0][0].shape[0]
    return torch.cat([forward(net, c.expand(n, -1, -1), act)[..., :CLASSES].argmax(-1) for c in x.split(chunk)], 1)


def accuracy(net, x, y, act=torch.relu):
    return (predict(net, x, act) == y).float().mean(1).tolist()


@torch.no_grad()
def cka(a, b):
    """Linear CKA between two (networks, images, units) activations: 1 means same geometry, 0 means unrelated."""
    a, b = a - a.mean(1, keepdim=True), b - b.mean(1, keepdim=True)
    sq = lambda p, q: (p.transpose(1, 2) @ q).pow(2).sum((1, 2))
    return (sq(a, b) / (sq(a, a) * sq(b, b)).sqrt()).tolist()
