# Implementation spec: RL resource allocation for MoE-based semantic communication

Source of truth for the code in `RL/`. It restates the paper model in code terms.

- Section II (system model, problem): Duc's draft `main_longterm.tex` of 2026-12-10.
- Section III (RL method): revision of 2026-12-15 (`solution_revision_2026-12-15.tex`).
- The full .tex files go in `docs/paper/` once they are copied in. If this file and the
  paper disagree, the paper wins: flag it to Duc, don't silently pick one.

## 1. Setting

- U battery-powered devices, one base station (BS) with an edge server.
- Finite horizon of T epochs, tau = 1..T. In each epoch every device sends one request
  for a task t_u in the task set (in the current codebase: VQA, SST-2, MOSEI).
- One epoch = one batch of U requests. The BS decides everything at the start of the
  epoch and keeps it fixed for that batch.

## 2. What the BS sees at the start of epoch tau

Per device u: task t_u, token count N_u, channel gain G_u = g_u |h_u|^2, deadline
D_u^max, remaining battery E_u^rem. Static per device (known): kappa_u, f_u, rho_u,
P_u^max, E_u^bat, eps_u. The BS does NOT see the input content X_u^(0).

## 3. Decisions per device (epoch decision delta_u)

| Symbol | Meaning | Range |
|---|---|---|
| lambda_u^(l), l=1..L | compute price per layer, used in routing | [lambda_l^min, lambda_l^max] |
| c_u (index j_u) | compression expert, one per request | j in C |
| b_u | uplink bandwidth | b_u >= b_min, sum_u b_u <= B |
| p_u | transmit power | p_min <= p_u <= P_u^max |
| f^s_u | server frequency | f^s_u >= f^s_min, sum_u f^s_u <= F |

## 4. Environment step (what happens after the decision)

### 4.1 Cost-penalized top-K routing (on device, inside the MoE encoder)
- Normalized expert size: h~_{l,e} = h_{l,e} / h_{l,max}  (experts sorted small -> large).
- Each token picks the K experts with the largest score  omega_{u,i,e}^(l) - lambda_u^(l) * h~_{l,e},
  where omega is the pretrained router's softmax probability. Ties go to the smaller expert.
- Gate weights are re-normalized over the K chosen experts.
- lambda = 0 gives the original router. Price range (beyond it routing no longer changes):
  lambda_l^min = -1 / (h~_{l,E-K+1} - h~_{l,E-K}),  lambda_l^max = 1 / (h~_{l,K+1} - h~_{l,K}).

### 4.2 Compression and channel
- Expert C_j maps each d-dim token to k_j complex symbols. S_u = N_u * k_j symbols.
- Rayleigh block fading, constant within an epoch, i.i.d. across epochs.
- SNR: gamma_u = p_u * G_u / (N0 * b_u). After zero-forcing, the noise added to the
  unit-power symbols is CN(0, 1/gamma_u). Decompression expert D_j, then semantic decoder
  and task head give the prediction.
- Uplink delay D_tx = S_u / b_u, energy E_tx = p_u * S_u / b_u.

### 4.3 Workload, delay, energy
- Encoding MACs W_u = W_emb + sum_l (4 N d^2 + 2 N^2 d + N d |E_l|)
  + sum_l sum_i sum_e 2 d h_{l,e} z_{i,e}^(l) + w_comp_{u,j}.  (FFN term is random: depends on routing.)
- Worst case W_{u,j}^max: every token goes to the K largest experts in every layer.
- Encoding delay D_enc = W_u / (rho_u f_u); energy E_enc = (kappa_u f_u^2 / rho_u) * W_u.
- Server: W_BS = w_dec_{u,j} + W_sem + W_head;  D_BS = W_BS / (rho_s f^s_u).
- Downlink: D_dl = L_dl / (b_u * zeta_u),  zeta_u = log2(1 + P_BS G_u / (N0 B)).
- Upload done at r_u = D_enc + D_tx; r_max = max_v r_v.
- End-to-end delay D_u = max(r_u + D_BS, r_max) + D_dl.
- Device energy E_u = E_enc + E_tx (BS energy ignored).
- Battery: E_rem[tau+1] = E_rem[tau] - E_u[tau].

## 5. Problem (what the policy must achieve)

Minimize E[ sum_tau sum_u E_u ] subject to
- (c1) per task t, long-term average quality >= Q_t^min
  (additive form: E[ sum_tau sum_{u in U_t} (Q_u - Q_t^min) ] >= 0; Q_u sampled as the task score s in [0,1]);
- (c2) per device u, deadline met in at least (1 - eps_u) of epochs on average;
- (c3) per epoch, battery: E_tx + (kappa f^2/rho) * W_u^max <= E_rem   (must hold always);
- (c4)-(c8) the per-epoch ranges in the table in Section 3 (must hold always).

## 6. RL method (Section III, 2026-12-15 revision): PID-Lagrangian MAPPO

### 6.1 Observation per device (o_u), global state O = stack of o_u (U x d_o)
onehot(t_u), N_u/N_max, log(G_u), D_u^max/D_ref, E_rem/E_ref, E_sp/e_min, tau/T,
static params (log(kappa f^2/rho), log(rho f), P^max, eps_u, each normalized),
mu_{t_u} (accuracy multiplier of this device's task), nu_u (latency multiplier).

### 6.2 Energy reserve (keeps the battery constraint feasible in all later epochs)
- e_min_u = min_j ( p_min * U * N_max * k_j / B + (kappa f^2/rho) * Wbar_{u,j}^max ),
  with Wbar = largest W^max over all tasks and N <= N_max. Assume E_bat >= T * e_min.
- Spendable energy E_sp[tau] = E_rem[tau] - (T - tau) * e_min.
- Tightened battery rule: E_tx + E_enc,max_{u,j} <= E_sp.
- Admissible experts given b_u: C_adm = { j : p_min N_u k_j / b_u + E_enc,max_{u,j} <= E_sp }.
- Bandwidth floor b_fl_u = max(b_min, min over j with E_enc,max_{u,j} < E_sp of
  p_min N_u k_j / (E_sp - E_enc,max_{u,j})). Proposition 1 shows sum_u b_fl_u <= B.

### 6.3 Networks
- Actor: shared Linear -> LayerNorm -> GELU to d_v, then N_attn self-attention blocks
  (no positional encoding) -> device embeddings v_u. Permutation-equivariant, size-independent of U.
- Critic: its own attention encoder; mean embedding -> reward value V^r and |T| accuracy-cost
  values; [v_u, mean] -> one shared head for the U latency-cost values.

### 6.4 Action heads, in this order (latent sample -> feasible decision)
1. Prices: Gaussian per layer, lambda = mid + half_range * tanh(latent).
   Init the mean bias to -artanh((max+min)/(max-min)) so training starts at lambda = 0.
2. Bandwidth and server frequency: Gaussian "bids", softmax across devices on what is left:
   b_u = b_fl_u + (B - sum b_fl) * softmax(bid_b)_u;  f_u = f_min + (F - U f_min) * softmax(bid_f)_u.
3. Compression expert: categorical over logits, masked to C_adm (never empty).
4. Power: input [v_u, onehot(c_u), b_u/B]; Gaussian latent;
   p_u = p_min + (P_adm - p_min) * sigmoid(latent), P_adm = min(P^max, b_u/S_u * (E_sp - E_enc,max_{u,j})).
- Log-prob is computed on the latent actions (sum of the 5 terms per device). The mappings are
  treated as part of the environment, so no Jacobian.

### 6.5 Reward and costs
- Reward R = -(1/E_ref) * sum_u E_u. No discounting (gamma = 1).
- Accuracy cost per task: chi_acc_t = (1/U) * sum_{u in U_t} (Q_t^min - s_u).
- Latency cost per device: chi_lat_u = 1{D_u > D_u^max} - eps_u.
- Constraints become E[ sum_tau chi ] <= 0.

### 6.6 Training loop
- Each outer iteration: N_traj trajectories of T epochs, each from full batteries.
- GAE with no discount and smoothing varpi, separately for reward and each cost; V(O[T+1]) = 0.
- Lagrangian advantage A_L = (A_r - sum_t mu_t A_acc_t - sum_u nu_u A_lat_u) / (1 + sum mu + sum nu).
- PPO with a separate importance ratio per device (not one joint ratio), clip eps_clip,
  entropy bonus c_ent; critic loss = sum of squared errors over all 1 + |T| + U values.
- After the policy update: PID multiplier update from per-epoch average costs
  (I = [I + chi]_+, Delta = [chi - chi_prev]_+, mu = [eta_P chi + eta_I I + eta_D Delta]_+).
- Deployment: multipliers frozen, critic dropped, actions SAMPLED (stochastic policy).
  A deterministic variant is a different policy; check its constraints separately.

## 7. Open points to check in the code before building on it

- Does `pretrained/` support the price lambda in routing and heterogeneous expert widths h_{l,e}?
  Duc's router was trained without lambda (load balancing only); a fine-tune phase with random
  lambda was advised so negative/large prices are not out of distribution.
- Does it have several compression experts C_j with different k_j? The expert j was drawn at
  random during training (not tied to SNR); an SNR-threshold rule is kept as a baseline.
- Is the semantic decoder shared across tasks?
- Hyperparameters (U, T, B, F, N0, k_j, Q_t^min, eps_u, battery sizes, PPO settings) are not fixed
  yet. Put them in one config file, never hard-code them.
- Episodes run the frozen MoE model as the environment, so precomputing per-sample results
  (for example quality and workload over a grid of lambda, j, gamma) may speed training a lot.
  Propose this to Duc before doing it.
