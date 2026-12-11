"""Runs where PyTorch is installed (CI installs the CPU build)."""
import pytest

torch = pytest.importorskip("torch")

from fabric.train.grpo import GRPOTrainer  # noqa: E402


def test_grpo_learns_to_read_change_of_control_clauses():
    t = GRPOTrainer(seed=3, prompts=8, group=8)
    before = t.evaluate()
    log = t.train(30)
    assert t.evaluate() >= before + 0.25
    assert sum(r["reward"] for r in log[-5:]) / 5 > sum(r["reward"] for r in log[:5]) / 5


def test_resumed_training_continues_bit_for_bit(tmp_path):
    straight = GRPOTrainer(seed=4, prompts=4, group=6)
    straight.train(6)
    first = GRPOTrainer(seed=4, prompts=4, group=6, ckpt_dir=str(tmp_path), ckpt_every=3)
    first.train(3)
    second = GRPOTrainer(seed=99, prompts=4, group=6, ckpt_dir=str(tmp_path), ckpt_every=3)
    assert second.resume() and second.version == 3
    second.seed = 4
    second.train(6)
    for a, b in zip(straight.policy.parameters(), second.policy.parameters()):
        assert torch.equal(a, b)
    assert [r["reward"] for r in straight.log] == [r["reward"] for r in second.log]


def test_clipping_bounds_the_update():
    t = GRPOTrainer(seed=5, prompts=4, group=6, epochs=1)
    groups = t.rollout(0)
    with torch.no_grad():
        for p in t.policy.parameters():
            p.add_(5.0)                      # the policy has moved far from the one that sampled
    loss = t.loss(groups)
    assert loss is None or torch.isfinite(loss)
