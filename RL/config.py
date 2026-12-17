"""All hyperparameters of the RL stage, loaded from a YAML file.

Every number the code uses lives here (CLAUDE.md: never hard-code a hyperparameter).
Field names follow the paper's symbols (docs/spec.md). Units are SI unless the name says
otherwise (Hz, W, J, s, MACs).

Usage:
    cfg = load_config("RL/configs/default.yaml", overrides=["ppo.lr_actor=1e-4", "system.U=4"])
"""
from __future__ import annotations

import copy
import dataclasses
from dataclasses import dataclass, field
from typing import Any

import yaml


# ---------------------------------------------------------------------------
# Sections
# ---------------------------------------------------------------------------
@dataclass
class TaskConfig:
    """One task t in the task set (docs/spec.md §1). Order in the list = task index."""
    name: str = "vqa"
    prob: float = 1.0                  # probability that a request is for this task
    Q_min: float = 0.4                 # Q_t^min, long-term quality target (c1)
    N_range: list = field(default_factory=lambda: [207, 230])  # token count range (surrogate backend)
    D_max_range: list = field(default_factory=lambda: [0.12, 0.35])  # deadline D_u^max range [s]
    L_dl: float = 12.0                 # downlink payload L_dl [bits] (ceil(log2 #classes))
    emb_macs_per_token: float = 85e6   # W_emb / N_u (modality embedders) [MACs per token]
    head_macs: float = 5e6             # W_head_t at the BS [MACs]
    sem_macs_per_token: float = 0.0    # W_sem / N_u at the BS (0: no shared semantic decoder)


@dataclass
class ModelDimsConfig:
    """Dimensions of the MoE SemCom model that enter the workload (spec §4.3)."""
    d: int = 768                                        # token dimension d
    L: int = 4                                          # encoder layers L
    h: list = field(default_factory=lambda: [256, 512, 1024, 2048])  # expert widths h_{l,e}, small->large
    K: int = 2                                          # top-K routing
    k: list = field(default_factory=lambda: [48, 64, 96, 192])       # k_j complex symbols per token
    comp_macs_per_token: list = field(default_factory=lambda: [1178139, 1179648, 1177632, 1178665])  # w_comp/N
    dec_macs_per_token: list = field(default_factory=lambda: [1178139, 1179648, 1177632, 1178665])   # w_dec/N


@dataclass
class SystemConfig:
    """Wireless and compute system (spec §1-§4)."""
    U: int = 10                        # devices
    T: int = 20                        # epochs per horizon
    B: float = 20e6                    # total uplink bandwidth [Hz]
    b_min: float = 1e4                 # b_min [Hz]
    F: float = 50e9                    # total server frequency [cycles/s]
    f_s_min: float = 0.5e9             # f^s_min [cycles/s]
    rho_s: float = 32.0                # server MACs per cycle
    N0_dBm_Hz: float = -174.0          # noise PSD [dBm/Hz]
    p_min: float = 1e-3                # p_min [W]
    P_BS: float = 10.0                 # BS transmit power [W] (downlink)
    pathloss_a: float = 128.1          # PL_dB = a + b log10(dist_km)
    pathloss_b: float = 37.6
    # per-device static parameters, drawn uniformly at each trajectory reset (or once, see resample_static)
    dist_km_range: list = field(default_factory=lambda: [0.2, 1.0])
    f_range: list = field(default_factory=lambda: [0.8e9, 1.2e9])        # f_u [cycles/s]
    rho_range: list = field(default_factory=lambda: [256.0, 512.0])      # rho_u [MACs/cycle]
    kappa_range: list = field(default_factory=lambda: [4e-28, 1.2e-27])  # kappa_u
    P_max_range: list = field(default_factory=lambda: [0.1, 0.2])        # P_u^max [W]
    eps_range: list = field(default_factory=lambda: [0.05, 0.15])        # eps_u
    # E_u^bat = factor * T * e_min_u, factor ~ U(range). The paper needs factor >= 1.
    E_bat_factor_range: list = field(default_factory=lambda: [1.5, 3.0])
    # False: the modality embedders' workload W_emb is left out of W_u (energy, battery and delay). It does
    # not depend on any decision, so this equals a fixed offset on E_bat and D_max (Duc, 2026-12-15).
    include_embedder: bool = False
    resample_static: bool = True       # True: new devices at every trajectory; False: fixed devices (seeded)
    static_seed: int = 1234            # seed of the fixed devices when resample_static is False


@dataclass
class NormConfig:
    """Fixed normalization constants of the observation and reward (spec §6.1, §6.5)."""
    E_ref: float = 0.5                 # E_ref [J] (reward and E_rem/E_ref)
    D_ref: float = 0.3                 # D_ref [s]
    G_ref: float = 1e-11               # observation uses log10(G_u / G_ref)
    emac_ref: float = 2e-12            # energy per MAC reference: log10(kappa f^2/rho / emac_ref)
    thr_ref: float = 3e11              # MAC throughput reference: log10(rho f / thr_ref)
    P_ref: float = 0.2                 # P_u^max / P_ref
    eps_ref: float = 0.1               # eps_u / eps_ref


@dataclass
class SurrogateConfig:
    """Fast stand-in for the MoE model, for debugging the RL (backend: surrogate).

    Routing: router probabilities omega = softmax(logits), logits ~ N(router_bias, router_std^2)
    per token and layer, then the real cost-penalized top-K rule (spec §4.1).
    Quality q = floor + (top - drop_j - fid_drop*(1 - ffn_frac) - floor) * sigmoid((snr_dB - snr50_j)/width),
    score s ~ Bernoulli(q), or s = q + N(0, cont_noise^2) for a continuous score (img_rec SSIM).
    ffn_frac in [0, 1] is the realized FFN workload between its min and max.
    Defaults: rough fit to moe_smallk_snr10_awgn_imgrec_l4_ft (img_rec, vqa, txt_cls, vid_cls).
    """
    router_bias: list = field(default_factory=lambda: [0.0, 0.0, 0.0, 0.0])
    router_std: float = 1.0
    floor: list = field(default_factory=lambda: [0.15, 0.0, 0.5, 0.29])   # per task
    top: list = field(default_factory=lambda: [0.87, 0.44, 0.85, 0.785])  # per task
    drop_j: list = field(default_factory=lambda: [[0.07, 0.04, 0.02, 0.0],
                                                 [0.01, 0.005, 0.0, 0.0],
                                                 [0.0, 0.0, 0.0, 0.0],
                                                 [0.0, 0.0, 0.0, 0.0]])  # [task][j]
    snr50_dB: list = field(default_factory=lambda: [[1.0, -1.0, -3.0, -5.0],
                                                   [-5.0, -5.5, -6.0, -6.0],
                                                   [-16.0, -17.0, -19.0, -23.0],
                                                   [-7.5, -8.0, -10.0, -12.0]])  # [task][j]
    width_dB: list = field(default_factory=lambda: [4.0, 1.5, 2.0, 1.0])
    fid_drop: list = field(default_factory=lambda: [0.015, 0.06, 0.01, 0.005])
    continuous: list = field(default_factory=lambda: [True, False, False, False])  # per task; [] = all Bernoulli
    cont_noise: float = 0.05


@dataclass
class MoEBackendConfig:
    """Live frozen MoE SemCom model as the environment (backend: moe).

    The modality embedders (ViT, BERT, MOSEI projectors) do not depend on any decision, so their
    outputs X^(0) are computed once per request and cached; the MoE encoder (with the prices),
    the compression expert, the channel (with each device's SNR) and the task head run live.
    """
    pretrained_dir: str = "pretrained"                 # folder with config.py, data/ and checkpoints/
    checkpoint: str = "checkpoints/moe_smallk_snr10_awgn_imgrec_l4_ft_20261216_004648.pth"  # rel. to pretrained_dir
    splits: dict = field(default_factory=lambda: {"img_rec": "test", "vqa": "validation", "txt_cls": "validation",
                                                  "vid_cls": "test"})
    pool_size: dict = field(default_factory=lambda: {"img_rec": 2000, "vqa": 25000, "txt_cls": 0, "vid_cls": 0})  # 0 = all
    eval_fraction: float = 0.2                         # part of each pool kept for evaluating the policy
    pool_seed: int = 0
    cache_dir: str = "runs/cache_moe"                  # cached embedder outputs (gitignored)
    cache_tag: str = ""                                # cache name; "" = checkpoint name. Checkpoints with the
                                                       # same frozen embedders can share one cache (e.g. moe_248M)
    max_batch: int = 256                               # largest forward batch
    dense_experts: bool = True                         # run all FFN experts densely (same output, fewer GPU syncs)
    num_workers: int = 4                               # data loading workers while building the cache


@dataclass
class NetConfig:
    """Actor and critic (spec §6.3)."""
    d_v: int = 128
    n_heads: int = 4
    N_attn: int = 2
    ff_mult: int = 2
    head_hidden: int = 128
    log_std_init: float = -0.5
    log_std_min: float = -5.0
    log_std_max: float = 1.0


@dataclass
class PPOConfig:
    """MAPPO with per-device ratios (spec §6.6)."""
    N_iter: int = 2000
    N_traj: int = 32                   # trajectories per iteration (run in parallel)
    varpi: float = 0.95                # GAE smoothing (no discount)
    eps_clip: float = 0.2
    c_ent: float = 0.0
    N_pass: int = 5                    # passes over the batch
    n_minibatch: int = 4               # mini-batches per pass (over the N_traj*T epochs)
    lr_actor: float = 3e-4
    lr_critic: float = 1e-3
    max_grad_norm: float = 0.5
    normalize_adv: bool = True         # implementation detail, not in the paper: normalize A_L per mini-batch
    target_kl: float = 0.0             # >0: stop the passes early when the approx KL exceeds it
    # Credit assignment of the cost advantages. "team" (spec §6.6): every device gets the same A_L, built from the
    # team cost advantages A_acc_t and sum_u nu_u A_lat_u. "device" (test, not in the spec): device u gets the advantage
    # of its own part of the cost: A_acc_{t,u} of chi_acc_{t,u} = (Q_t^min - s_u) 1{u in U_t} / U (sum_u = chi_acc_t),
    # and nu_u A_lat_u for latency. The reward advantage A_r stays shared in both.
    credit_acc: str = "team"           # team | device
    credit_lat: str = "team"           # team | device


@dataclass
class PIDConfig:
    """PID multiplier update (spec §6.6)."""
    eta_P: float = 1.0
    eta_I: float = 0.1
    eta_D: float = 0.0
    mu_max: float = 1e6                # safety cap on the multipliers (large: effectively none)


@dataclass
class RunConfig:
    name: str = "default"
    seed: int = 0
    device: str = "cuda"               # cuda or cpu (device of the RL networks and the env tensors)
    torch_threads: int = 4             # CPU threads; the shared server is loaded, more threads is slower
    backend: str = "surrogate"         # surrogate or moe
    out_root: str = "runs"
    log_every: int = 1
    ckpt_every: int = 100
    eval_every: int = 50
    eval_traj: int = 64


@dataclass
class Config:
    run: RunConfig = field(default_factory=RunConfig)
    system: SystemConfig = field(default_factory=SystemConfig)
    model: ModelDimsConfig = field(default_factory=ModelDimsConfig)
    tasks: list = field(default_factory=lambda: [TaskConfig()])
    norm: NormConfig = field(default_factory=NormConfig)
    surrogate: SurrogateConfig = field(default_factory=SurrogateConfig)
    moe: MoEBackendConfig = field(default_factory=MoEBackendConfig)
    net: NetConfig = field(default_factory=NetConfig)
    ppo: PPOConfig = field(default_factory=PPOConfig)
    pid: PIDConfig = field(default_factory=PIDConfig)

    @property
    def n_tasks(self) -> int:
        return len(self.tasks)

    def to_dict(self) -> dict:
        return dataclasses.asdict(self)


# ---------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------
_SECTIONS = {
    "run": RunConfig, "system": SystemConfig, "model": ModelDimsConfig, "norm": NormConfig,
    "surrogate": SurrogateConfig, "moe": MoEBackendConfig, "net": NetConfig,
    "ppo": PPOConfig, "pid": PIDConfig,
}


def _build(cls, values: dict):
    names = {f.name for f in dataclasses.fields(cls)}
    unknown = set(values) - names
    if unknown:
        raise KeyError(f"Unknown keys for {cls.__name__}: {sorted(unknown)}")
    return cls(**values)


def _parse_value(text: str) -> Any:
    return yaml.safe_load(text)


def from_dict(d: dict) -> Config:
    d = copy.deepcopy(d)
    unknown = set(d) - set(_SECTIONS) - {"tasks"}
    if unknown:
        raise KeyError(f"Unknown config sections: {sorted(unknown)}")
    kwargs = {name: _build(cls, d.get(name, {}) or {}) for name, cls in _SECTIONS.items()}
    kwargs["tasks"] = [_build(TaskConfig, t) for t in d.get("tasks", [dataclasses.asdict(TaskConfig())])]
    cfg = Config(**kwargs)
    validate(cfg)
    return cfg


def _merge(base: dict, over: dict) -> dict:
    out = copy.deepcopy(base)
    for k, v in over.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _merge(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


def _read_yaml(path: str) -> dict:
    """Read a YAML config; a top-level `base: other.yaml` (relative to this file) is loaded first."""
    import os
    with open(path) as fh:
        d = yaml.safe_load(fh) or {}
    base = d.pop("base", None)
    if base:
        d = _merge(_read_yaml(os.path.join(os.path.dirname(path), base)), d)
    return d


def load_config(path: str, overrides: list[str] | None = None) -> Config:
    d = _read_yaml(path)
    for ov in overrides or []:
        key, _, val = ov.partition("=")
        parts = key.strip().split(".")
        node = d
        for p in parts[:-1]:
            node = node.setdefault(p, {})
        node[parts[-1]] = _parse_value(val)
    return from_dict(d)


def validate(cfg: Config) -> None:
    s, m = cfg.system, cfg.model
    assert abs(sum(t.prob for t in cfg.tasks) - 1.0) < 1e-6, "task probabilities must sum to 1"
    assert list(m.h) == sorted(m.h), "expert widths h must be sorted small -> large"
    assert 1 <= m.K < len(m.h), "need 1 <= K < |E|"
    assert len(m.k) == len(m.comp_macs_per_token) == len(m.dec_macs_per_token)
    assert s.U * s.b_min <= s.B, "need U b_min <= B"
    assert cfg.ppo.credit_acc in ("team", "device") and cfg.ppo.credit_lat in ("team", "device"), "credit: team | device"
    assert s.U * s.f_s_min <= s.F, "need U f_s_min <= F"
    assert s.p_min <= min(s.P_max_range), "need p_min <= P_max"
    assert min(s.E_bat_factor_range) >= 1.0, "paper assumes E_bat >= T e_min"
    sg = cfg.surrogate
    if cfg.run.backend == "surrogate":
        for name in ("floor", "top", "width_dB", "fid_drop", "drop_j", "snr50_dB"):
            assert len(getattr(sg, name)) == cfg.n_tasks, f"surrogate.{name} needs one entry per task"
        assert len(sg.router_bias) == len(m.h)


def save_config(cfg: Config, path: str) -> None:
    with open(path, "w") as fh:
        yaml.safe_dump(cfg.to_dict(), fh, sort_keys=False)
