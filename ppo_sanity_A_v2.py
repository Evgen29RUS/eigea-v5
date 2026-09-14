# ppo_sanity_A_v2.py
# RL-версия среды v5.0.
# Изменения от v4.3:
#   - THETA 0.5 -> 0.25  (p_exec ~ 0.5 при нейтральных s, w)
#   - position добавлен в RL-observation
# Prediction predictors E1-E4 по-прежнему используют только y_q (первые 4 dim).

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Categorical
import time, json, sys

# ---------------- FROZEN v4.3 params (unchanged) ----------------
A_SCALAR = 0.20
B_MAT = np.array([[-0.025, -0.010,  0.000,  0.015,  0.005],
                  [-0.0075,-0.0225,  0.010,  0.000,  0.0125],
                  [ 0.000, -0.0125, -0.020,  0.010,  0.005],
                  [-0.010,  0.000, -0.0125, 0.0075, -0.0175]], dtype=np.float64)
C_SCALAR = 0.40
D_VEC = np.array([0.20]*4)
SIGMA_X = 0.035
RHO_Q = 0.98
OFFSET_Q = 0.01
SIGMA_Q = 0.020
SIGMA_OBS = 0.200
M_MAT = np.array([[1,0,1,0,0],[0,1,0,1,0],[1,1,0,0,0],[0,0,1,1,0]], dtype=np.float64)

# --- CHANGE 1: THETA 0.5 -> 0.25 ---
THETA = 0.25
ALPHA = 8.0

GRID, T_HORIZON = 8, 100
N_ACTIONS = 5
TASK_TYPES = ["reach", "find", "avoid", "wait"]


class TaskCfg:
    def __init__(self, tt, d): self.tt = tt; self.d = d
    def key(self): return f"{self.tt}_d{self.d}"

def all_tasks():
    return [TaskCfg(t, d) for t in TASK_TYPES for d in [0, 1, 2]]


class Environment:
    def __init__(self, seed):
        self.rng = np.random.RandomState(seed)

    def reset(self, cfg, seed):
        self.rng = np.random.RandomState(seed)
        self.cfg = cfg
        self.t = 0; self.done = False
        self.q = self.rng.uniform(0.25, 0.75, 4)
        self.s = self.rng.uniform(0.25, 0.75, 4)
        self.w = self.rng.uniform(0.25, 0.75, 4)
        self.v = self.rng.uniform(0.25, 0.75, 4)
        self.pos = (int(self.rng.randint(0, GRID)), int(self.rng.randint(0, GRID)))
        while True:
            g = (int(self.rng.randint(0, GRID)), int(self.rng.randint(0, GRID)))
            if g != self.pos: break
        self.goal = g
        self.objects = set()
        for _ in range(cfg.d):
            while True:
                o = (int(self.rng.randint(0, GRID)), int(self.rng.randint(0, GRID)))
                if o != self.pos and o != self.goal: break
            self.objects.add(o)
        self.signal_present = False
        self.signal_timer = int(self.rng.randint(20, 60))
        return self._obs()

    def _c(self, x, a):
        return float(np.clip(np.dot(M_MAT[:, a], x) / 4.0, 0.0, 1.0))

    def _p_exec(self, a):
        z = ALPHA*(self._c(self.s, a) - THETA) + ALPHA*(self._c(self.w, a) - THETA)
        return float(1.0 / (1.0 + np.exp(-z)))

    def _move(self, a):
        x, y = self.pos
        if a == 0:   new = (x, max(0, y - 1))
        elif a == 1: new = (x, min(GRID - 1, y + 1))
        elif a == 2: new = (max(0, x - 1), y)
        elif a == 3: new = (min(GRID - 1, x + 1), y)
        else:        return True, self.pos
        blocked = (new == self.pos) or (new in self.objects)
        return (not blocked), new

    def step(self, a):
        oh = np.zeros(5); oh[a] = 1.0
        qt = self.q.copy()
        es = self.rng.normal(0, SIGMA_X, 4)
        ew = self.rng.normal(0, SIGMA_X, 4)
        ev = self.rng.normal(0, SIGMA_X, 4)
        self.s = np.clip(D_VEC + A_SCALAR*self.s + B_MAT @ oh + C_SCALAR*qt + es, 0, 1)
        self.w = np.clip(D_VEC + A_SCALAR*self.w + B_MAT @ oh + C_SCALAR*qt + ew, 0, 1)
        self.v = np.clip(D_VEC + A_SCALAR*self.v + B_MAT @ oh + C_SCALAR*qt + ev, 0, 1)

        p = self._p_exec(a)
        if self.rng.rand() < p:
            ok, new = self._move(a)
            if ok: self.pos = new

        eta = self.rng.normal(0, SIGMA_Q, 4)
        self.q = np.clip(RHO_Q*qt + OFFSET_Q + eta, 0, 1)

        self.signal_timer -= 1
        if self.signal_timer <= 0: self.signal_present = True

        self.t += 1
        reward = -0.01
        done = False
        if self.cfg.tt in ("reach", "find") and self.pos == self.goal:
            reward = 1.0; done = True
        if self.cfg.tt == "avoid" and self.pos in self.objects:
            reward = -1.0; done = True
        if self.cfg.tt == "wait" and self.signal_present and self.pos == self.goal:
            reward = 1.0; done = True
        if self.t >= T_HORIZON:
            done = True
        self.done = done
        return self._obs(), reward, done

    def _obs(self):
        nu = self.rng.normal(0, SIGMA_OBS, 4)
        yq = np.clip(self.q + nu, 0, 1)
        x, y = self.pos; gx, gy = self.goal
        dx = (gx - x) / GRID
        dy = (gy - y) / GRID
        dmin = min([abs(ox - x) + abs(oy - y) for ox, oy in self.objects],
                   default=1.0) / (2 * GRID)
        sig = 1.0 if self.signal_present else 0.0
        # --- CHANGE 2: add normalized position to RL obs ---
        px = x / GRID
        py = y / GRID
        # RL obs dims: y_q(4) + [px, py, dx, dy, dmin, sig] (6) = 10; task one-hot added in RLEnv
        return np.concatenate([yq, [px, py, dx, dy, dmin, sig]]).astype(np.float32)


# ============================================================
# RL WRAPPER
# ============================================================

ENV_OBS_DIM_RL = 10   # y_q(4) + px, py, dx, dy, dmin, sig
TASK_DIM = 4
POLICY_OBS_DIM = ENV_OBS_DIM_RL + TASK_DIM  # 14


class RLEnv:
    def __init__(self, seed=0):
        self.env = Environment(seed)
        self.rng = np.random.RandomState(seed)
        self.tasks = all_tasks()
        self.current = None

    def _task_onehot(self, cfg):
        v = np.zeros(TASK_DIM, dtype=np.float32)
        v[TASK_TYPES.index(cfg.tt)] = 1.0
        return v

    def reset(self):
        self.current = self.tasks[self.rng.randint(len(self.tasks))]
        seed = int(self.rng.randint(0, 2**31 - 1))
        obs = self.env.reset(self.current, seed)
        return np.concatenate([obs, self._task_onehot(self.current)])

    def step(self, a):
        obs, r, done = self.env.step(a)
        return np.concatenate([obs, self._task_onehot(self.current)]), r, done


# ============================================================
# MODEL
# ============================================================

class ActorCritic(nn.Module):
    def __init__(self, obs_dim=POLICY_OBS_DIM, n_actions=N_ACTIONS,
                 hidden=64, gru_dim=32, h_vis=24):
        super().__init__()
        self.h_vis = h_vis
        self.fc = nn.Linear(obs_dim, hidden)
        self.gru = nn.GRU(hidden, gru_dim, batch_first=True)
        self.actor = nn.Linear(h_vis, n_actions)
        self.critic = nn.Linear(h_vis, 1)

    def forward_step(self, obs, h):
        x = torch.relu(self.fc(obs)).unsqueeze(1)
        out, h_new = self.gru(x, h)
        h_vis = out[0, 0, :self.h_vis]
        logits = self.actor(h_vis)
        value = self.critic(h_vis).squeeze(-1)
        return logits, value, h_new

    def forward_seq(self, obs_seq, done_seq):
        T = obs_seq.shape[0]
        h = None
        outs = []
        for t in range(T):
            if t > 0 and done_seq[t - 1]:
                h = None
            x = torch.relu(self.fc(obs_seq[t:t+1])).unsqueeze(1)
            out, h = self.gru(x, h)
            outs.append(out)
        h_seq = torch.cat(outs, dim=0).squeeze(1)
        h_vis = h_seq[:, :self.h_vis]
        return self.actor(h_vis), self.critic(h_vis).squeeze(-1)


def compute_gae(rewards, values, dones, gamma=0.99, lam=0.95):
    T = len(rewards)
    adv = np.zeros(T, dtype=np.float32)
    last = 0.0
    for t in reversed(range(T)):
        next_v = values[t + 1] if t + 1 < len(values) else 0.0
        delta = rewards[t] + gamma * next_v * (1 - dones[t]) - values[t]
        adv[t] = delta + gamma * lam * (1 - dones[t]) * last
        last = adv[t]
    returns = adv + np.array(values[:T], dtype=np.float32)
    return adv, returns


def train(n_steps=300_000, rollout_T=128, lr=3e-4, gamma=0.99, lam=0.95,
          clip=0.2, ent_coef=0.01, vf_coef=0.5, epochs=4,
          grad_clip=0.5, log_every=10, seed=0):
    torch.manual_seed(seed); np.random.seed(seed)
    env = RLEnv(seed=seed)
    model = ActorCritic()
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    n_updates = n_steps // rollout_T
    ep_rewards = []; ep_lengths = []; ep_successes = []
    cur_obs = env.reset(); ep_r = 0.0; ep_len = 0

    print(f"Training agent A (RL v5.0) for {n_steps} steps ({n_updates} updates)")
    print(f"  THETA={THETA}, POLICY_OBS_DIM={POLICY_OBS_DIM}")
    print()
    t0 = time.time()

    for upd in range(n_updates):
        obs_buf = np.zeros((rollout_T, POLICY_OBS_DIM), dtype=np.float32)
        act_buf = np.zeros(rollout_T, dtype=np.int64)
        logp_buf = np.zeros(rollout_T, dtype=np.float32)
        rew_buf = np.zeros(rollout_T, dtype=np.float32)
        val_buf = np.zeros(rollout_T, dtype=np.float32)
        done_buf = np.zeros(rollout_T, dtype=np.float32)

        model.eval()
        with torch.no_grad():
            h = None
            for t in range(rollout_T):
                obs_t = torch.tensor(cur_obs, dtype=torch.float32).unsqueeze(0)
                logits, v, h = model.forward_step(obs_t, h)
                dist = Categorical(logits=logits)
                a = dist.sample()
                next_obs, r, done = env.step(a.item())
                obs_buf[t] = cur_obs; act_buf[t] = a.item()
                logp_buf[t] = dist.log_prob(a).item()
                rew_buf[t] = r; val_buf[t] = v.item(); done_buf[t] = float(done)
                ep_r += r; ep_len += 1
                if done:
                    ep_rewards.append(ep_r); ep_lengths.append(ep_len)
                    ep_successes.append(1.0 if ep_r > 0 else 0.0)
                    cur_obs = env.reset(); ep_r = 0.0; ep_len = 0
                else:
                    cur_obs = next_obs

        adv_np, ret_np = compute_gae(rew_buf.tolist(),
                                     val_buf.tolist() + [0.0],
                                     done_buf.tolist(), gamma, lam)
        adv_np = (adv_np - adv_np.mean()) / (adv_np.std() + 1e-8)

        obs_t = torch.tensor(obs_buf, dtype=torch.float32)
        act_t = torch.tensor(act_buf, dtype=torch.long)
        logp_old = torch.tensor(logp_buf, dtype=torch.float32)
        adv_t = torch.tensor(adv_np, dtype=torch.float32)
        ret_t = torch.tensor(ret_np, dtype=torch.float32)
        done_t = torch.tensor(done_buf, dtype=torch.float32)

        model.train()
        for _ in range(epochs):
            logits_seq, val_seq = model.forward_seq(obs_t, done_t)
            dist = Categorical(logits=logits_seq)
            logp_new = dist.log_prob(act_t)
            ratio = torch.exp(logp_new - logp_old)
            pg1 = ratio * adv_t
            pg2 = torch.clamp(ratio, 1 - clip, 1 + clip) * adv_t
            policy_loss = -torch.min(pg1, pg2).mean()
            value_loss = F.mse_loss(val_seq, ret_t)
            entropy = dist.entropy().mean()
            loss = policy_loss + vf_coef * value_loss - ent_coef * entropy
            opt.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            opt.step()

        if (upd + 1) % log_every == 0 and ep_rewards:
            w = min(50, len(ep_rewards))
            print(f"  upd {upd+1:4d}/{n_updates}  "
                  f"ret={np.mean(ep_rewards[-w:]):+.3f}  "
                  f"len={np.mean(ep_lengths[-w:]):5.1f}  "
                  f"succ={np.mean(ep_successes[-w:]):.2f}  "
                  f"ep={len(ep_rewards):5d}  t={time.time()-t0:.0f}s")

    print(f"\nDone in {time.time()-t0:.0f}s. Total episodes: {len(ep_rewards)}")
    if ep_rewards:
        w = min(100, len(ep_rewards))
        print(f"Last {w} eps: ret={np.mean(ep_rewards[-w:]):+.3f} "
              f"len={np.mean(ep_lengths[-w:]):.1f} "
              f"succ={np.mean(ep_successes[-w:]):.2f}")
    return {"ep_rewards": ep_rewards, "ep_lengths": ep_lengths,
            "ep_successes": ep_successes}


if __name__ == "__main__":
    n_steps = int(sys.argv[1]) if len(sys.argv) > 1 else 300_000
    res = train(n_steps=n_steps, log_every=10)
    tail = min(100, len(res["ep_rewards"]))
    head = min(100, len(res["ep_rewards"]))
    out = {
        "THETA": THETA,
        "n_episodes": len(res["ep_rewards"]),
        "first_100_return": float(np.mean(res["ep_rewards"][:head])),
        "first_100_length": float(np.mean(res["ep_lengths"][:head])),
        "first_100_success": float(np.mean(res["ep_successes"][:head])),
        "last_100_return": float(np.mean(res["ep_rewards"][-tail:])),
        "last_100_length": float(np.mean(res["ep_lengths"][-tail:])),
        "last_100_success": float(np.mean(res["ep_successes"][-tail:])),
    }
    with open("ppo_sanity_A_v2_result.json", "w") as f:
        json.dump(out, f, indent=2)
    print("Saved ppo_sanity_A_v2_result.json")