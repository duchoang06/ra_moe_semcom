"""Collect T-epoch trajectories with the current policy and summarize them."""
from __future__ import annotations

import torch

from .ppo import LAT_KEYS, Rollout


@torch.no_grad()
def collect(env, actor, critic, pid, M: int, deterministic: bool = False, policy=None):
    """Run M trajectories of T epochs in parallel.

    policy: optional baseline callable (env, ctx) -> decision; then actor/critic are not used for acting.
    Returns (Rollout or None, summary dict).
    """
    env.reset(M)
    T = env.T
    obs_l, lat_l, logp_l, val_l, sig_l, infos = [], [], [], [], [], []
    while not env.done:
        O = env.observe(pid.mu, pid.nu)
        ctx = env.context()
        if policy is None:
            dec, lat, logp, _ = actor.act(O, ctx, deterministic=deterministic)
        else:
            dec, lat, logp = policy(env, ctx), None, None
        reward, chi_acc, chi_lat, info = env.step(dec)
        infos.append(info)
        if critic is not None and policy is None:
            obs_l.append(O)
            lat_l.append(lat)
            logp_l.append(logp)
            val_l.append(critic(O))
            sig = [reward.unsqueeze(-1), chi_acc, chi_lat]
            if env.cfg.ppo.credit_acc == "device":                  # + U*n_tasks per-device accuracy channels
                sig.append(info["chi_acc_dev"].flatten(1))
            sig_l.append(torch.cat(sig, dim=-1).float())
    summary = summarize(env, infos)
    if not obs_l:
        return None, summary
    ro = Rollout(obs=torch.stack(obs_l), lat={k: torch.stack([l[k] for l in lat_l]) for k in LAT_KEYS},
                 logp=torch.stack(logp_l), values=torch.stack(val_l), signals=torch.stack(sig_l))
    assert ro.obs.shape[0] == T
    return ro, summary


def summarize(env, infos: list) -> dict:
    """Key numbers of a batch of trajectories (all plain Python floats / lists)."""
    st = lambda k: torch.stack([i[k] for i in infos])          # [T, M, U]
    task, score, late, E = st("task"), st("score"), st("late").double(), st("E")
    T, M, U = task.shape
    R = -E.sum(-1) / env.cfg.norm.E_ref                         # [T, M]
    out = {
        "return": R.sum(0).mean().item(),
        "energy_J": E.sum(dim=(0, 2)).mean().item(),           # total device energy per trajectory
        "energy_enc_J": st("E_enc").sum(dim=(0, 2)).mean().item(),
        "energy_tx_J": st("E_tx").sum(dim=(0, 2)).mean().item(),
    }
    q, n_req, chi_acc = [], [], []
    for t in range(env.n_tasks):
        m = (task == t).double()
        cnt = m.sum().item()
        q.append((score * m).sum().item() / max(cnt, 1))
        n_req.append(cnt)
        chi_acc.append((((env.Q_min[t] - score) * m).sum() / (U * T * M)).item())
    out["quality"] = q                                          # per task, ratio form of (c1)
    out["Q_min"] = env.Q_min.tolist()
    out["n_requests"] = n_req
    out["chi_acc"] = chi_acc                                    # per-epoch average cost (eq. emp_viol_acc)
    ontime = 1 - late.mean(dim=(0, 1))                          # [U]
    eps = env.static["eps"][0]
    out["deadline_rate"] = ontime.tolist()
    out["deadline_target"] = (1 - eps).tolist()
    out["chi_lat"] = (late - env.static["eps"]).mean(dim=(0, 1)).tolist()
    out["mean_lam"] = st("lam").mean().item()
    j = st("j")
    out["j_hist"] = [(j == k).double().mean().item() for k in range(env.J)]
    out["mean_p_W"] = st("p").mean().item()
    out["mean_snr_dB"] = st("snr_dB").mean().item()
    out["E_rem_end_frac"] = (env.E_rem / env.static["E_bat"]).mean().item()
    viol = {}
    for i in infos:
        for k, v in i["viol"].items():
            viol[k] = viol.get(k, 0) + v
    out["violations"] = viol
    return out
