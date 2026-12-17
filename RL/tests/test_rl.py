"""Unit tests of the RL stage. Run from the repo root:  python -m pytest RL/tests -q"""
import math

import pytest
import torch

from RL.config import load_config
from RL.ppo import PIDMultipliers, device_advantage, gae, lagrangian_advantage
from RL.rollout import collect
from RL.routing import price_topk
from RL.system import price_range
from RL.train import build

CFG = "RL/configs/tiny.yaml"


def make(overrides=()):
    torch.manual_seed(0)
    cfg = load_config(CFG, ["run.device=cpu", *overrides])
    return cfg, *build(cfg)


# ---------------------------------------------------------------- routing
def test_price_range_matches_paper_examples():
    assert price_range([0.25, 0.5, 1.0], 1) == pytest.approx((-2.0, 4.0))
    assert price_range([0.25, 0.5, 1.0], 2) == pytest.approx((-4.0, 2.0))
    assert price_range([256, 512, 1024, 2048], 2) == pytest.approx((-4.0, 4.0))


def test_price_topk_limits_and_zero_price():
    torch.manual_seed(0)
    h = torch.tensor([256.0, 512, 1024, 2048]); ht = h / h[-1]
    omega = torch.softmax(torch.randn(1000, 4), -1)
    lmin, lmax = price_range(h.tolist(), 2)
    idx0, _, gate = price_topk(omega, torch.zeros(1000), ht, 2)
    ref = torch.topk(omega, 2, dim=-1).indices
    assert torch.equal(idx0.sort(-1).values, ref.sort(-1).values)
    assert torch.allclose(gate.sum(-1), torch.ones(1000))
    _, z_hi, _ = price_topk(omega, torch.full((1000,), lmax), ht, 2)
    assert (z_hi[:, :2] == 1).all()                      # price at max -> K smallest experts
    _, z_lo, _ = price_topk(omega, torch.full((1000,), lmin), ht, 2)
    assert (z_lo[:, 2:] == 1).all()                      # price at min -> K largest experts


def test_price_topk_ties_go_to_smaller_expert():
    ht = torch.tensor([0.25, 0.5, 1.0])
    omega = torch.tensor([[0.2, 0.4, 0.4]])
    idx, _, _ = price_topk(omega, torch.zeros(1), ht, 1)
    assert idx.item() == 1


def test_ffn_workload_non_increasing_in_price():
    torch.manual_seed(1)
    h = torch.tensor([256.0, 512, 1024, 2048]); ht = h / h[-1]
    omega = torch.softmax(torch.randn(500, 4), -1)
    prev = math.inf
    for lam in torch.linspace(-4, 4, 33):
        _, z, _ = price_topk(omega, lam.expand(500), ht, 2)
        w = (z * h).sum().item()
        assert w <= prev + 1e-6
        prev = w


# ---------------------------------------------------------------- feasibility
def test_feasible_mapping_on_every_sample_path():
    """Random and extreme latent actions never violate (c3)-(c8) or the reserve rule (Prop. 1)."""
    cfg, dev, system, env, actor, critic, pid = make(["system.T=10", "system.U=6"])
    for scale in (0.0, 3.0, 30.0):
        with torch.no_grad():
            for p in actor.parameters():
                p.add_(scale * torch.randn_like(p) * 0.1)
        _, summ = collect(env, actor, critic, pid, M=16)
        assert sum(summ["violations"].values()) == 0, summ["violations"]


def test_greedy_spender_keeps_reserve():
    """A policy that always spends the most energy still leaves E_sp >= e_min and sum b_fl <= B."""
    cfg, dev, system, env, actor, critic, pid = make(["system.T=8", "system.E_bat_factor_range=[1.0,1.05]"])
    env.reset(8)
    while not env.done:
        ctx = env.context()
        assert (env.ep["E_sp"] >= env.static["e_min"] * (1 - 1e-9)).all()
        b = ctx["b_fl"] + (system.B - ctx["b_fl"].sum(-1, keepdim=True)) / env.U
        mask = system.admissible_experts(ctx["N"], b, ctx["E_sp"], ctx["E_enc_max"], j_o=ctx["j_o"])
        # most expensive admissible expert, maximal admissible power
        cost = torch.where(mask, ctx["E_enc_max"], torch.full_like(ctx["E_enc_max"], -1.0))
        j = cost.argmax(-1)
        S = ctx["N"] * system.k[j]
        P = system.admissible_power(ctx["P_max"], b, S, ctx["E_sp"], ctx["E_enc_max"].gather(-1, j[..., None])[..., 0])
        dec = {"lam": torch.full((8, env.U, system.L), -4.0, dtype=torch.float64), "b": b,
               "f_s": torch.full_like(b, system.F / env.U), "j": j, "p": P}
        _, _, _, info = env.step(dec)
        assert sum(info["viol"].values()) == 0, info["viol"]


# ---------------------------------------------------------------- policy
def test_logp_consistent_between_act_and_evaluate():
    cfg, dev, system, env, actor, critic, pid = make()
    env.reset(5)
    O = env.observe(pid.mu, pid.nu)
    _, lat, logp, ent = actor.act(O, env.context())
    logp2, ent2 = actor.evaluate(O, lat)
    assert torch.allclose(logp, logp2, atol=1e-5)
    assert torch.allclose(ent, ent2, atol=1e-5)


def test_initial_price_is_zero():
    cfg, dev, system, env, actor, critic, pid = make()
    env.reset(3)
    dec, *_ = actor.act(env.observe(pid.mu, pid.nu), env.context(), deterministic=True)
    assert dec["lam"].abs().max().item() < 1e-5


def test_actor_and_critic_permutation_equivariant():
    cfg, dev, system, env, actor, critic, pid = make()
    env.reset(2)
    O = env.observe(pid.mu, pid.nu)
    perm = torch.randperm(env.U)
    hp, hp_p = actor.heads(O), actor.heads(O[:, perm])
    assert torch.allclose(hp["logits"][:, perm], hp_p["logits"], atol=1e-5)
    v, v_p = critic(O), critic(O[:, perm])
    nt = cfg.n_tasks
    assert torch.allclose(v[:, : 1 + nt], v_p[:, : 1 + nt], atol=1e-5)          # global values invariant
    assert torch.allclose(v[:, 1 + nt:][:, perm], v_p[:, 1 + nt:], atol=1e-5)    # latency values equivariant


# ---------------------------------------------------------------- PPO pieces
def test_gae_varpi_one_is_return_minus_value():
    torch.manual_seed(0)
    T, M, C = 6, 3, 4
    r, v = torch.randn(T, M, C), torch.randn(T, M, C)
    adv, ret = gae(r, v, 1.0)
    G = torch.flip(torch.cumsum(torch.flip(r, [0]), 0), [0])
    assert torch.allclose(ret, G, atol=1e-5)
    adv0, _ = gae(r, v, 0.0)                       # varpi = 0: one-step TD error
    nxt = torch.cat([v[1:], torch.zeros(1, M, C)])
    assert torch.allclose(adv0, r + nxt - v, atol=1e-6)


def test_lagrangian_advantage_formula():
    adv = torch.tensor([[[1.0, 0.5, -0.5, 2.0, 1.0]]])     # n_tasks = 2, U = 2
    mu, nu = torch.tensor([1.0, 2.0]), torch.tensor([0.5, 0.0])
    want = (1.0 - (1.0 * 0.5 + 2.0 * -0.5) - (0.5 * 2.0)) / (1 + 3.0 + 0.5)
    assert lagrangian_advantage(adv, mu, nu, 2).item() == pytest.approx(want)


def test_device_advantage_team_and_device():
    # n_tasks = 2, U = 2; channels: A_r, A_acc_1, A_acc_2, A_lat_1, A_lat_2, then A_acc_{t,u} u-major
    adv = torch.tensor([[[1.0, 0.5, -0.5, 2.0, 1.0, 0.3, -0.1, 0.2, -0.4]]])
    mu, nu = torch.tensor([1.0, 2.0]), torch.tensor([0.5, 0.0])
    team = device_advantage(adv, mu, nu, 2)
    assert team.shape == (1, 1, 2)
    assert torch.allclose(team, lagrangian_advantage(adv, mu, nu, 2).unsqueeze(-1).expand(1, 1, 2))
    z = 1 + 3.0 + 0.5
    dev = device_advantage(adv, mu, nu, 2, "device", "device")
    want = [(1.0 - (1.0 * 0.3 + 2.0 * -0.1) - 0.5 * 2.0) / z, (1.0 - (1.0 * 0.2 + 2.0 * -0.4) - 0.0 * 1.0) / z]
    assert dev[0, 0].tolist() == pytest.approx(want)


def test_device_credit_iteration_runs():
    from RL.ppo import MAPPO
    cfg, dev, system, env, actor, critic, pid = make(["ppo.credit_acc=device", "ppo.credit_lat=device"])
    U, nt = system.U, cfg.n_tasks
    ro, summ = collect(env, actor, critic, pid, cfg.ppo.N_traj)
    assert ro.signals.shape[-1] == ro.values.shape[-1] == 1 + nt + U + U * nt
    # per-device accuracy costs add up to the team cost of each task
    team = ro.signals[..., 1: 1 + nt]
    per = ro.signals[..., 1 + nt + U:].unflatten(-1, (U, nt)).sum(-2)
    assert torch.allclose(team, per, atol=1e-6)
    ro.adv, ro.ret = gae(ro.signals, ro.values, cfg.ppo.varpi)
    stats = MAPPO(cfg, actor, critic).update(ro, pid.mu, pid.nu, nt)
    assert all(math.isfinite(v) for v in stats.values())


def test_pid_reduces_to_dual_ascent():
    cfg = load_config(CFG, ["run.device=cpu", "pid.eta_P=0", "pid.eta_D=0", "pid.eta_I=0.5"])
    pid = PIDMultipliers(cfg, 1, 1, "cpu")
    lam = 0.0
    for chi in [0.3, 0.2, -0.1, -1.0, 0.4]:
        pid.update(torch.tensor([chi], dtype=torch.float64), torch.tensor([chi], dtype=torch.float64))
        lam = max(0.0, lam + 0.5 * chi)
        assert pid.mu.item() == pytest.approx(lam)


def test_training_iteration_runs():
    from RL.ppo import MAPPO
    cfg, dev, system, env, actor, critic, pid = make()
    algo = MAPPO(cfg, actor, critic)
    ro, summ = collect(env, actor, critic, pid, cfg.ppo.N_traj)
    ro.adv, ro.ret = gae(ro.signals, ro.values, cfg.ppo.varpi)
    stats = algo.update(ro, pid.mu, pid.nu, cfg.n_tasks)
    assert all(math.isfinite(v) for v in stats.values())


def test_dense_ffn_equals_sparse_dispatch():
    """moe.dense_experts gives the same FFN output and MACs as the token-dispatch path."""
    import torch.nn as nn
    from RL.backends.moe_forward import ffn_forward
    torch.manual_seed(0)
    D, h = 16, [4, 8, 16, 32]

    class FFN(nn.Module):
        def __init__(self):
            super().__init__()
            self.norm, self.router, self.topk = nn.LayerNorm(D), nn.Linear(D, len(h)), 2
            self.experts = nn.ModuleList(nn.Sequential(nn.Linear(D, w), nn.GELU(), nn.Linear(w, D)) for w in h)
            self.resid_dropout = nn.Identity()

    ffn = FFN().eval()
    B, T = 5, 7
    x, pad = torch.randn(B, T, D), (torch.rand(B, T) > 0.2).float()
    lam = torch.linspace(-4, 4, B)
    hh = torch.tensor(h, dtype=torch.float32)
    with torch.no_grad():
        ys, ms, _ = ffn_forward(ffn, x, pad, lam, hh, hh / hh[-1], D, dense=False)
        yd, md, _ = ffn_forward(ffn, x, pad, lam, hh, hh / hh[-1], D, dense=True)
    assert torch.allclose(ys, yd, atol=1e-5) and torch.equal(ms, md)
