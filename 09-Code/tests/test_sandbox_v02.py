"""Sandbox v0.2.0 (T67): a tree of specialist branches with a two-level
router, and outcome-trained selection (WTA) for the sandboxes 0.1.0 / 0.2.0."""

import copy
import json
import os

import pytest
import torch

from ekdant.backbone import tiny_llama
from ekdant.model import EkdantLM, V2Config
from ekdant.sandbox import SandboxV02

D, HEADS, G, L = 16, 2, 3, 4
V02 = dict(sandbox_version="0.2.0", sandbox_groups_v02=G, sandbox_leaves_v02=L,
           sandbox_hidden_ratio_v02=1.0, sandbox_heads=4)
V01 = dict(sandbox_version="0.1.0", sandbox_hidden_ratio_v01=2.0,
           sandbox_gate_hidden_v01=8, sandbox_heads=4)


def _box(seed=0):
    torch.manual_seed(seed)
    return SandboxV02(D, heads=HEADS, groups=G, leaves=L, hidden_ratio=1.0)


def _randomise(m, std=0.3, seed=2):
    torch.manual_seed(seed)
    with torch.no_grad():
        for p in m.parameters():
            p.normal_(0.0, std)
    return m


def _x(seed=1, B=2, T=5):
    torch.manual_seed(seed)
    return torch.randn(B, T, D)


def test_v02_is_a_no_op_at_init_with_uniform_routing():
    x = _x()
    out = _box()(x)
    assert torch.equal(out.consensus, torch.zeros_like(x))
    assert out.trajectories.shape == (1 + G * L, 2, 5, D)
    p = out.features
    assert p.shape == (2, 5, 1 + G * L)
    assert torch.allclose(p.sum(-1), torch.ones(2, 5), atol=1e-6)
    assert torch.allclose(p[..., 0], torch.full((2, 5), 1 / (G + 1)), atol=1e-6)   # keep h


def test_v02_two_level_weights_stay_normalised_and_causal():
    m = _randomise(_box())
    x = _x()
    out = m(x)
    assert torch.allclose(out.features.sum(-1), torch.ones(2, 5), atol=1e-5)
    y = x.clone()
    y[:, 3:] = torch.randn_like(y[:, 3:])
    assert torch.allclose(m(y).consensus[:, :3], out.consensus[:, :3], atol=1e-6)


def _lm(cfg_kw, layer=-1, seed=0):
    torch.manual_seed(seed)
    lm = tiny_llama(layers=3)
    base = EkdantLM(V2Config(addon="none", addon_layer=layer), copy.deepcopy(lm)).eval()
    m = EkdantLM(V2Config(addon="sandbox", addon_layer=layer, **cfg_kw), copy.deepcopy(lm)).eval()
    return base, m


def _ids(B=2, T=7, seed=1):
    torch.manual_seed(seed)
    return torch.randint(3, 64, (B, T))


def _train(m, seed=2):
    torch.manual_seed(seed)
    with torch.no_grad():
        for p in m.addon.parameters():
            p.normal_(0.0, 0.2)
    return m


def _labelled():
    ids = _ids()
    labels = ids.clone()
    labels[:, :2] = -100
    return ids, labels


@pytest.mark.parametrize("layer", [-1, 2])
def test_v02_model_equals_backbone_at_init(layer):
    base, m = _lm(V02, layer)
    ids = _ids()
    with torch.no_grad():
        assert torch.equal(m(ids).logits, base(ids).logits)


def test_v02_kv_cache_step_matches_full_forward():
    _, m = _lm(V02)
    _train(m)
    ids = _ids()[:1]
    with torch.no_grad():
        full = m(ids).logits[:, -1]
        pre = m(ids[:, :-1], use_cache=True)
        step = m(ids[:, -1:], past_key_values=pre.aux["past_key_values"],
                 use_cache=True).logits[:, -1]
    assert torch.allclose(full, step, atol=1e-5)


def test_wta_trains_branches_and_router_for_v02():
    _, m = _lm(dict(V02, sandbox_wta=1.0))
    _train(m).train()
    ids, labels = _labelled()
    out = m(ids, labels=labels)
    for k in ("wta_win_h", "wta_router_acc", "wta_gain"):
        assert k in out.aux
    assert 0.0 <= float(out.aux["wta_router_acc"]) <= 1.0
    assert float(out.aux["wta_gain"]) >= 0.0          # the winner is never worse than h
    out.loss.backward()
    box = m.addon.sandbox
    assert box.route1.weight.grad.abs().sum() > 0 and box.route2.weight.grad.abs().sum() > 0
    assert any(b[2].weight.grad.abs().sum() > 0 for b in box.branches)


def test_wta_logp_is_a_log_distribution_over_the_scored_candidates():
    _, m = _lm(dict(V02, sandbox_wta=1.0))
    _train(m).train()
    ids, labels = _labelled()
    m(ids, labels=labels)
    # the forward cleared nothing the test needs: recompute on the box directly
    box = m.addon.sandbox
    x = torch.randn(2, 7, 32)
    box.train()
    box(x)
    keep = torch.ones(2, 6, dtype=torch.bool)
    lp = box.wta_logp(keep)
    assert lp.shape == (12, 1 + 4 * 0 + box.leaves)
    assert (lp <= 1e-6).all() and (lp.exp().sum(-1) <= 1 + 1e-5).all()


def test_wta_trains_v01_roles_even_when_the_gate_picks_h():
    """Outcome training gives every scored candidate a signal of its own,
    independent of the gate's weight (unlike the next-token loss)."""
    _, m = _lm(dict(V01, sandbox_wta=1.0))
    _train(m).train()
    m.addon.sandbox.force = 0
    ids, labels = _labelled()
    out = m(ids, labels=labels)
    assert "wta_router_acc" in out.aux
    out.loss.backward()
    box = m.addon.sandbox
    assert box.r1[2].weight.grad.abs().sum() > 0
    assert box.gate[2].weight.grad.abs().sum() > 0


def test_wta_and_balance_are_off_by_default_and_off_in_evaluation():
    _, m = _lm(V02)
    _train(m).train()
    ids, labels = _labelled()
    out = m(ids, labels=labels)
    assert not {"wta_win_h", "balance"} & set(out.aux)
    _, m = _lm(dict(V02, sandbox_wta=1.0, sandbox_balance=0.01))
    _train(m).eval()
    with torch.no_grad():
        out = m(ids, labels=labels)
    assert not {"wta_win_h", "balance"} & set(out.aux)


def test_balance_adds_its_term():
    _, m = _lm(dict(V02, sandbox_balance=0.5))
    _train(m).train()
    ids, labels = _labelled()
    out = m(ids, labels=labels)
    assert "balance" in out.aux and float(out.aux["balance"]) >= 1.0 - 1e-4   # G * sum f*P >= 1


@pytest.mark.parametrize("bad", [
    dict(V02, sandbox_wta=1.0, addon_layer=2),          # WTA needs the end placement
    dict(sandbox_wta=1.0),                               # not for sandbox 0.0.5
    dict(V01, sandbox_balance=0.1),                      # balance is 0.2.0 only
    dict(V02, sandbox_r3_loss=0.1),
    dict(V02, sandbox_cand_loss=0.1),
    dict(V02, sandbox_groups_v02=0),
    dict(V02, sandbox_wta_share=2.0),
    dict(sandbox_version="0.3.0"),
])
def test_v02_invalid_configs_are_rejected(bad):
    with pytest.raises(ValueError):
        V2Config(addon="sandbox", **bad).validate()


CFG = os.path.join(os.path.dirname(__file__), "..", "configs")


def test_v020_config_serves_both_arms():
    raw = json.load(open(os.path.join(CFG, "ekdant_v0.2.0.json"), encoding="utf-8"))
    v01 = json.load(open(os.path.join(CFG, "ekdant_v0.1.0.json"), encoding="utf-8"))
    assert "addon" not in raw
    assert {k for k in raw if raw.get(k) != v01.get(k)} == {
        "sandbox_version", "sandbox_wta", "sandbox_balance"}
    for arm in ("none", "sandbox"):
        V2Config.from_dict({**V2Config().to_dict(), **raw, "addon": arm})


def test_log_reports_the_plain_next_token_loss_next_to_the_total():
    """The log's loss= includes the outcome-training terms; lm_ce is the
    next-token loss alone, comparable with the baseline (T67)."""
    _, m = _lm(dict(V02, sandbox_wta=1.0))
    _train(m).train()
    ids, labels = _labelled()
    out = m(ids, labels=labels)
    ce = torch.nn.functional.cross_entropy(
        out.logits[:, :-1].reshape(-1, out.logits.size(-1)), labels[:, 1:].reshape(-1),
        ignore_index=-100)
    assert torch.allclose(out.aux["lm_ce"], ce.detach(), atol=1e-6)
    assert float(out.loss) > float(out.aux["lm_ce"])
