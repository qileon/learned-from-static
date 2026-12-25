"""Checks on the parts that could quietly fake the result."""
import torch

from lab import experiment, nets
from run_all import conditions

SIZES = [64, 32, 32, 30]


def make(seed=0, n=3):
    gen = torch.Generator().manual_seed(seed)
    return nets.init(n, SIZES, gen), gen


def test_forward_matches_plain_torch():
    net, gen = make()
    x = torch.randn(3, 5, 64, generator=gen)
    for k in range(3):
        h = x[k]
        for w, b in net[:-1]:
            h = torch.relu(h @ w[k] + b[k])
        assert torch.allclose(h @ net[-1][0][k] + net[-1][1][k], nets.forward(net, x)[k], atol=1e-5)


def test_teacher_training_leaves_auxiliary_weights_alone():
    net, gen = make()
    x, y = torch.rand(40, 64, generator=gen), torch.randint(10, (40,), generator=gen)
    teacher = nets.train_teacher(net, x, y, 5, gen)
    assert torch.equal(teacher[-1][0][..., 10:], net[-1][0][..., 10:])
    assert not torch.equal(teacher[-1][0][..., :10], net[-1][0][..., :10])


def test_student_digit_scores_are_never_trained():
    base, gen = make()
    teacher, _ = make(1)
    student, _ = nets.distil(base, teacher, 5, gen)
    assert torch.equal(student[-1][0][..., :10], base[-1][0][..., :10])
    assert torch.equal(student[-1][1][..., :10], base[-1][1][..., :10])


def test_copying_an_identical_teacher_changes_nothing():
    base, gen = make()
    student, _ = nets.distil(base, base, 5, gen)
    assert all(torch.equal(a, b) for p, q in zip(student, base) for a, b in zip(p, q))


def test_networks_in_a_batch_are_independent():
    base, gen = make()
    teacher, _ = make(1)
    changed = [(w.clone(), b.clone()) for w, b in teacher]
    changed[0][0][2] += 1  # only the third teacher is different
    a, _ = nets.distil(base, teacher, 5, torch.Generator().manual_seed(5))
    b, _ = nets.distil(base, changed, 5, torch.Generator().manual_seed(5))
    assert torch.allclose(a[0][0][:2], b[0][0][:2], atol=1e-6) and not torch.allclose(a[0][0][2], b[0][0][2], atol=1e-6)


def test_mix_has_the_requested_similarity():
    a, _ = make(0, 1)
    b, _ = make(1, 1)
    for c in (0.0, 0.5, 0.9, 1.0):
        m = nets.mix(a, b, c)
        got = torch.cosine_similarity(m[0][0].flatten(), a[0][0].flatten(), 0)
        assert abs(got - c) < 0.05


def test_starting_points_share_what_they_claim():
    base, gen = make(0)
    other, _ = make(1)
    start = lambda share: experiment.starting_point(experiment.DEFAULTS | dict(n=3, share=share), base, other, gen, SIZES)
    same = lambda p, q: torch.equal(p[0], q[0])
    assert [same(a, b) for a, b in zip(start("last"), base)] == [False, False, True]
    assert [same(a, b) for a, b in zip(start("110"), base)] == [True, True, False]
    w = start("aux")[-1][0]
    assert torch.equal(w[..., 10:], base[-1][0][..., 10:]) and torch.equal(w[..., :10], other[-1][0][..., :10])


def test_every_condition_uses_known_settings():
    for c in conditions().values():
        assert set(c) <= set(experiment.DEFAULTS) | {"name"}
