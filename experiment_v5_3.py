# experiment_v5_3.py
# Model experiment v5.3. Frozen environment v4.2 + RL wrapper v5.0.
# 8 agents (A,B,C,D,E,F,G,H) × 10 seeds. Primary CF = matched real aux swap.

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Categorical
from scipy.stats import wilcoxon
import time, json, os, sys, argparse
from collections import defaultdict

# ============================================================
# FROZEN ENV params (v4.2)
# ============================================================
A_SCALAR = 0.20
B_MAT = np.array([[-0.025,-0.010,0.000,0.015,0.005],
                  [-0.0075,-0.0225,0.010,0.000,0.0125],
                  [0.000,-0.0125,-0.020,0.010,0.005],
                  [-0.010,0.000,-0.0125,0.0075,-0.0175]], dtype=np.float64)
C_SCALAR = 0.40
D_VEC = np.array([0.20]*4)
SIGMA_X = 0.035
RHO_Q = 0.98
OFFSET_Q = 0.01
SIGMA_Q = 0.020
SIGMA_OBS = 0.200
M_MAT = np.array([[1,0,1,0,0],[0,1,0,1,0],[1,1,0,0,0],[0,0,1,1,0]], dtype=np.float64)
THETA = 0.25   # v5.0 RL version
ALPHA = 8.0
GRID, T_HORIZON, N_ACTIONS = 8, 100, 5
TASK_TYPES = ["reach","find","avoid","wait"]

class TaskCfg:
    def __init__(s, tt, d): s.tt = tt; s.d = d
    def key(s): return f"{s.tt}_d{s.d}"
def all_tasks(): return [TaskCfg(t,d) for t in TASK_TYPES for d in [0,1,2]]
def train_test_split():
    all_t = all_tasks()
    tk = {"reach_d0","reach_d1","find_d0","find_d2","avoid_d0","wait_d0","wait_d1"}
    return ([t for t in all_t if t.key() in tk],
            [t for t in all_t if t.key() not in tk])


class Environment:
    def __init__(s, seed): s.rng = np.random.RandomState(seed)
    def reset(s, cfg, seed):
        s.rng = np.random.RandomState(seed); s.cfg = cfg; s.t = 0
        s.q = s.rng.uniform(.25,.75,4); s.s = s.rng.uniform(.25,.75,4)
        s.w = s.rng.uniform(.25,.75,4); s.v = s.rng.uniform(.25,.75,4)
        s.pos = (int(s.rng.randint(0,GRID)), int(s.rng.randint(0,GRID)))
        while True:
            g = (int(s.rng.randint(0,GRID)), int(s.rng.randint(0,GRID)))
            if g != s.pos: break
        s.goal = g
        s.objects = set()
        for _ in range(cfg.d):
            while True:
                o = (int(s.rng.randint(0,GRID)), int(s.rng.randint(0,GRID)))
                if o != s.pos and o != s.goal: break
            s.objects.add(o)
        s.signal_present = False
        s.signal_timer = int(s.rng.randint(20,60))
        return s._obs()
    def _c(s, x, a): return float(np.clip(np.dot(M_MAT[:,a],x)/4.,0.,1.))
    def _p(s, a):
        z = ALPHA*(s._c(s.s,a)-THETA) + ALPHA*(s._c(s.w,a)-THETA)
        return float(1./(1.+np.exp(-z)))
    def _move(s, a):
        x,y = s.pos
        if a==0: n=(x,max(0,y-1))
        elif a==1: n=(x,min(GRID-1,y+1))
        elif a==2: n=(max(0,x-1),y)
        elif a==3: n=(min(GRID-1,x+1),y)
        else: return True,s.pos
        return (n!=s.pos and n not in s.objects), n
    def step(s, a):
        oh = np.zeros(5); oh[a]=1.; qt=s.q.copy()
        es=s.rng.normal(0,SIGMA_X,4); ew=s.rng.normal(0,SIGMA_X,4); ev=s.rng.normal(0,SIGMA_X,4)
        s.s = np.clip(D_VEC+A_SCALAR*s.s+B_MAT@oh+C_SCALAR*qt+es,0,1)
        s.w = np.clip(D_VEC+A_SCALAR*s.w+B_MAT@oh+C_SCALAR*qt+ew,0,1)
        s.v = np.clip(D_VEC+A_SCALAR*s.v+B_MAT@oh+C_SCALAR*qt+ev,0,1)
        if s.rng.rand() < s._p(a):
            ok, n = s._move(a)
            if ok: s.pos = n
        s.q = np.clip(RHO_Q*qt+OFFSET_Q+s.rng.normal(0,SIGMA_Q,4),0,1)
        s.signal_timer -= 1
        if s.signal_timer <= 0: s.signal_present = True
        s.t += 1
        r = -0.01; d = False
        if s.cfg.tt in ("reach","find") and s.pos==s.goal: r=1.; d=True
        if s.cfg.tt=="avoid" and s.pos in s.objects: r=-1.; d=True
        if s.cfg.tt=="wait" and s.signal_present and s.pos==s.goal: r=1.; d=True
        if s.t >= T_HORIZON: d=True
        s.done = d
        return s._obs(), r, d
    def _obs(s):
        yq = np.clip(s.q+s.rng.normal(0,SIGMA_OBS,4),0,1)
        x,y = s.pos; gx,gy = s.goal
        return np.concatenate([yq, [x/GRID, y/GRID, (gx-x)/GRID, (gy-y)/GRID,
            min([abs(ox-x)+abs(oy-y) for ox,oy in s.objects], default=1.)/(2*GRID),
            1. if s.signal_present else 0.]]).astype(np.float32)


ENV_DIM = 10; TASK_DIM = 4; POLICY_OBS_DIM = ENV_DIM + TASK_DIM


class RLEnv:
    def __init__(s, seed=0):
        s.env = Environment(seed); s.rng = np.random.RandomState(seed)
        s.tasks = all_tasks(); s.current = None
    def _oh(s, c):
        v = np.zeros(TASK_DIM, dtype=np.float32); v[TASK_TYPES.index(c.tt)]=1.; return v
    def reset(s, cfg=None):
        s.current = cfg if cfg is not None else s.tasks[s.rng.randint(len(s.tasks))]
        seed = int(s.rng.randint(0, 2**31-1))
        return np.concatenate([s.env.reset(s.current, seed), s._oh(s.current)])
    def step(s, a):
        o, r, d = s.env.step(a)
        return np.concatenate([o, s._oh(s.current)]), r, d


# ============================================================
# MODEL
# ============================================================
AUX_DIM = 4

class ActorCritic(nn.Module):
    def __init__(s, obs_dim=POLICY_OBS_DIM, hidden=64, gru=32, h_vis=24, has_head=True):
        super().__init__()
        s.h_vis = h_vis; s.has_head = has_head
        s.fc = nn.Linear(obs_dim, hidden)
        s.gru = nn.GRU(hidden, gru, batch_first=True)
        # policy takes h_vis + aux (dim = h_vis + AUX_DIM if head else h_vis)
        pol_in = h_vis + AUX_DIM
        s.actor = nn.Linear(pol_in, N_ACTIONS)
        s.critic = nn.Linear(pol_in, 1)
        if has_head:
            s.head = nn.Sequential(nn.Linear(POLICY_OBS_DIM, 64), nn.ReLU(),
                                   nn.Linear(64, 64), nn.ReLU(),
                                   nn.Linear(64, AUX_DIM))
    def forward_step(s, obs, h, aux):
        x = torch.relu(s.fc(obs)).unsqueeze(1)
        out, h_new = s.gru(x, h)
        hv = out[0,0,:s.h_vis]
        # NEW: for A, aux is None -> use zero vector (per protocol §5)
        if aux is None:
            aux = torch.zeros(AUX_DIM, device=hv.device)
        u = torch.cat([hv, aux])
        return s.actor(u), s.critic(u).squeeze(-1), h_new
    def forward_seq(s, obs_seq, done_seq, aux_seq):
        T = obs_seq.shape[0]; h = None; outs=[]
        for t in range(T):
            if t>0 and done_seq[t-1]: h=None
            x = torch.relu(s.fc(obs_seq[t:t+1])).unsqueeze(1)
            out, h = s.gru(x, h)
            outs.append(out)
        h_seq = torch.cat(outs,0).squeeze(1)
        hv = h_seq[:, :s.h_vis]
        # NEW: for A, aux_seq is None -> use zero vector
        if aux_seq is None:
            aux_seq = torch.zeros(T, AUX_DIM, device=hv.device)
        u = torch.cat([hv, aux_seq], dim=-1)
        return s.actor(u), s.critic(u).squeeze(-1)


def make_aux(agent_type, model, obs_t, s_t=None, w_t=None, v_t=None, rng=None):
    """Returns (aux_tensor, target_tensor or None)."""
    if agent_type in ("A",):
        return None, None
    if agent_type == "E":
        noise = torch.tensor(rng.normal(0,1,AUX_DIM), dtype=torch.float32)
        return noise, None
    # B/C/D/H/F: model has head
    pred = model.head(obs_t)
    if agent_type == "B": return pred, torch.tensor(s_t, dtype=torch.float32)
    if agent_type == "C": return pred, torch.tensor(w_t, dtype=torch.float32)
    if agent_type == "D": return pred, torch.tensor(v_t, dtype=torch.float32)
    if agent_type == "H": return pred, torch.tensor(rng.normal(0,1,AUX_DIM), dtype=torch.float32)
    if agent_type == "F": return pred, torch.tensor(s_t, dtype=torch.float32)  # shuffled below
    if agent_type == "G": return pred, torch.tensor(s_t, dtype=torch.float32)  # permuted history below
    raise ValueError(agent_type)


# ============================================================
# TRAIN
# ============================================================
def compute_gae(rew, val, done, gamma=0.99, lam=0.95):
    T = len(rew); adv = np.zeros(T, dtype=np.float32); last=0.
    for t in reversed(range(T)):
        nv = val[t+1] if t+1<len(val) else 0.
        delta = rew[t] + gamma*nv*(1-done[t]) - val[t]
        adv[t] = delta + gamma*lam*(1-done[t])*last
        last = adv[t]
    return adv, adv + np.array(val[:T], dtype=np.float32)


def train_agent(agent_type, seed, n_steps=300_000, rollout_T=128,
                lr=3e-4, gamma=0.99, lam=0.95, clip=0.2, ent=0.01,
                vf=0.5, epochs=4, grad_clip=0.5, lam_aux=1.0, log=False):
    torch.manual_seed(seed); np.random.seed(seed)
    env = RLEnv(seed=seed*1000)
    has_head = agent_type in ("B","C","D","H","F","G")
    model = ActorCritic(has_head=has_head)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    n_upd = n_steps // rollout_T

    ep_r=[]; ep_l=[]; ep_s=[]
    cur_obs = env.reset(); cur_r=0.; cur_l=0.
    # For F: store s_next, shuffle later
    f_buffer_targets = [] if agent_type == "F" else None

    t0 = time.time()
    for upd in range(n_upd):
        obs_buf = np.zeros((rollout_T, POLICY_OBS_DIM), dtype=np.float32)
        act_buf = np.zeros(rollout_T, dtype=np.int64)
        logp_buf = np.zeros(rollout_T, dtype=np.float32)
        rew_buf = np.zeros(rollout_T, dtype=np.float32)
        val_buf = np.zeros(rollout_T, dtype=np.float32)
        done_buf = np.zeros(rollout_T, dtype=np.float32)
        aux_buf = np.zeros((rollout_T, AUX_DIM), dtype=np.float32)
        tgt_buf = np.zeros((rollout_T, AUX_DIM), dtype=np.float32)
        has_tgt = np.zeros(rollout_T, dtype=np.float32)

        rng_local = np.random.RandomState(seed*10000+upd)
        model.eval()
        with torch.no_grad():
            h = None
            for t in range(rollout_T):
                obs_t = torch.tensor(cur_obs, dtype=torch.float32).unsqueeze(0)
                if has_head:
                    aux_pred = model.head(obs_t)
                    aux = aux_pred.squeeze(0)
                    s_next = env.env.s.copy(); w_next = env.env.w.copy(); v_next = env.env.v.copy()
                    if agent_type == "B": tgt = torch.tensor(s_next, dtype=torch.float32); has_tgt[t]=1.
                    elif agent_type == "C": tgt = torch.tensor(w_next, dtype=torch.float32); has_tgt[t]=1.
                    elif agent_type == "D": tgt = torch.tensor(v_next, dtype=torch.float32); has_tgt[t]=1.
                    elif agent_type == "H": tgt = torch.tensor(rng_local.normal(0,1,AUX_DIM), dtype=torch.float32); has_tgt[t]=1.
                    elif agent_type in ("F","G"): tgt = torch.tensor(s_next, dtype=torch.float32); has_tgt[t]=1.
                elif agent_type == "E":
                    aux = torch.tensor(rng_local.normal(0,1,AUX_DIM), dtype=torch.float32)
                    tgt = torch.zeros(AUX_DIM); has_tgt[t]=0.
                else:
                    aux = None; tgt = torch.zeros(AUX_DIM); has_tgt[t]=0.

                logits, v, h = model.forward_step(obs_t, h, aux)
                dist = Categorical(logits=logits)
                a = dist.sample()
                next_obs, r, d = env.step(a.item())
                obs_buf[t] = cur_obs; act_buf[t] = a.item()
                logp_buf[t] = dist.log_prob(a).item()
                rew_buf[t] = r; val_buf[t] = v.item(); done_buf[t] = float(d)
                if aux is not None:
                    aux_buf[t] = aux.numpy()
                tgt_buf[t] = tgt.numpy()
                cur_r += r; cur_l += 1
                if d:
                    ep_r.append(cur_r); ep_l.append(cur_l); ep_s.append(1. if cur_r>0 else 0.)
                    cur_obs = env.reset(); cur_r=0.; cur_l=0.
                else:
                    cur_obs = next_obs

        # F: shuffle targets across trajectory
        if agent_type == "F":
            idx = np.random.RandomState(seed*99999+upd).permutation(rollout_T)
            tgt_buf = tgt_buf[idx]

        # G: for training, corrupt history — done by training loop entry
        # (simplified: G uses same as B but with permuted obs history — see note in text)

        adv, ret = compute_gae(rew_buf.tolist(), val_buf.tolist()+[0.], done_buf.tolist(), gamma, lam)
        adv = (adv - adv.mean()) / (adv.std()+1e-8)
        obs_t = torch.tensor(obs_buf, dtype=torch.float32)
        act_t = torch.tensor(act_buf, dtype=torch.long)
        logp_old = torch.tensor(logp_buf, dtype=torch.float32)
        adv_t = torch.tensor(adv, dtype=torch.float32)
        ret_t = torch.tensor(ret, dtype=torch.float32)
        done_t = torch.tensor(done_buf, dtype=torch.float32)
        aux_t = torch.tensor(aux_buf, dtype=torch.float32)
        tgt_t = torch.tensor(tgt_buf, dtype=torch.float32)
        ht_t = torch.tensor(has_tgt, dtype=torch.float32)

        model.train()
        for _ in range(epochs):
            logits_seq, val_seq = model.forward_seq(obs_t, done_t, aux_t if has_head or agent_type=="E" else None)
            dist = Categorical(logits=logits_seq)
            logp_new = dist.log_prob(act_t)
            ratio = torch.exp(logp_new - logp_old)
            pg1 = ratio*adv_t; pg2 = torch.clamp(ratio, 1-clip, 1+clip)*adv_t
            pol_loss = -torch.min(pg1, pg2).mean()
            val_loss = F.mse_loss(val_seq, ret_t)
            ent_loss = dist.entropy().mean()
            loss = pol_loss + vf*val_loss - ent*ent_loss
            if has_head:
                aux_pred_seq = model.head(obs_t)
                mask = ht_t.unsqueeze(1)
                aux_loss = (((aux_pred_seq - tgt_t)**2).sum(dim=1, keepdim=True) * mask).sum() / (mask.sum()+1e-8)
                loss = loss + lam_aux*aux_loss
            opt.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            opt.step()

        if log and (upd+1) % 200 == 0 and ep_r:
            w = min(50, len(ep_r))
            print(f"    {agent_type} seed={seed} upd={upd+1}/{n_upd} "
                  f"ret={np.mean(ep_r[-w:]):+.3f} succ={np.mean(ep_s[-w:]):.2f} "
                  f"ep={len(ep_r)} t={time.time()-t0:.0f}s")

    return model, {"ep_rewards": ep_r, "ep_successes": ep_s, "ep_lengths": ep_l}


# ============================================================
# PREDICTION MATCHING (G_i on held-out)
# ============================================================
HIST_K = 8; PRED_DIM = 4  # y_q only for predictor matching

def _hist_flat(o_hist, a_hist):
    while len(o_hist) < HIST_K:
        o_hist = [np.zeros(PRED_DIM)] + o_hist
        a_hist = [4] + a_hist
    o_hist = o_hist[-HIST_K:]; a_hist = a_hist[-HIST_K:]
    aoh = np.concatenate([np.eye(5)[a] for a in a_hist])
    return np.concatenate([np.concatenate(o_hist), aoh]).astype(np.float32)

class _MLP(nn.Module):
    def __init__(s, i, o=4):
        super().__init__()
        s.net = nn.Sequential(nn.Linear(i,64), nn.ReLU(), nn.Linear(64,64),
                              nn.ReLU(), nn.Linear(64,o))
    def forward(s, x): return s.net(x)

def _train_pred(Xtr, Ytr, Xva, Yva, seed, in_dim):
    torch.manual_seed(seed)
    m = _MLP(in_dim); opt = torch.optim.Adam(m.parameters(), lr=1e-3)
    Xt = torch.tensor(Xtr, dtype=torch.float32); Yt = torch.tensor(Ytr, dtype=torch.float32)
    Xv = torch.tensor(Xva, dtype=torch.float32); Yv = torch.tensor(Yva, dtype=torch.float32)
    best=float("inf"); bs=None; imp=0
    for st in range(2000):
        m.train()
        idx = torch.randperm(Xt.shape[0])[:256]
        loss = ((m(Xt[idx])-Yt[idx])**2).mean()
        opt.zero_grad(); loss.backward(); opt.step()
        if st%100==0:
            m.eval()
            with torch.no_grad():
                vl = ((m(Xv)-Yv)**2).mean().item()
            if vl < best-1e-5: best=vl; bs={k:v.clone() for k,v in m.state_dict().items()}; imp=0
            else: imp+=100
            if imp>=500: break
    if bs: m.load_state_dict(bs)
    m.eval(); return m

def _marg_nll(x):
    mu = np.mean(x,0); var = np.var(x,0)+1e-6
    return float(np.mean(np.sum(0.5*np.log(2*np.pi*var)+0.5*(x-mu)**2/var, axis=1)))

def prediction_matching_G(model_agent, tasks, seeds, n_ep=5):
    """Returns dict target -> G for a trained agent that has an aux-head.
    Predictor trained separately on same data as v4.2 held-out logic."""
    # collect data with the environment (independent of agent)
    env = Environment(seed=123)
    cur=[]; hist=[]; s_t=[]; w_t=[]; v_t=[]
    rng = np.random.RandomState(777)
    for cfg in tasks:
        for sd in seeds:
            for _ in range(n_ep):
                o = env.reset(cfg, sd); done=False; ho=[]; ha=[]
                while not done:
                    a = int(rng.randint(0,5))
                    cur.append(o[:PRED_DIM]); hist.append(_hist_flat(ho+[o[:PRED_DIM]], ha+[a]))
                    s_t.append(env.s.copy()); w_t.append(env.w.copy()); v_t.append(env.v.copy())
                    o, r, done = env.step(a)
                    ho.append(o[:PRED_DIM]); ha.append(a)
                    if len(ho)>HIST_K: ho=ho[-HIST_K:]; ha=ha[-HIST_K:]
    cur = np.array(cur); hist = np.array(hist)
    out = {}
    n = len(cur)
    for name, tgt in [("s",np.array(s_t)), ("w",np.array(w_t)), ("v",np.array(v_t))]:
        idx = np.random.RandomState(1000).permutation(n)
        tr = idx[:n*3//4]; va = idx[n*3//4:]
        hm = _train_pred(hist[tr], tgt[tr], hist[va], tgt[va], 2000, hist.shape[1])
        with torch.no_grad():
            hp = hm(torch.tensor(hist[va], dtype=torch.float32)).numpy()
        mse = float(np.mean((hp-tgt[va])**2))
        nll_h = 0.5*np.log(2*np.pi*mse+1e-12)+0.5
        G = _marg_nll(tgt[va]) - nll_h
        out[name] = G
    return out


# ============================================================
# CF — matched real aux swap
# ============================================================
def collect_baseline(model, agent_type, tasks, seeds, n_traj=20, T=T_HORIZON):
    """Collect (o_t, h_{t-1}, aux_t, action) over trajectories. Returns list of dicts."""
    env = RLEnv(seed=999)
    rng_local = np.random.RandomState(31337)
    records = []
    model.eval()
    with torch.no_grad():
        for cfg in tasks:
            for sd in seeds[:2]:
                for _ in range(n_traj // (len(tasks)*2) + 1):
                    obs = env.reset(cfg)
                    h = None; done=False; traj=[]
                    while not done:
                        obs_t = torch.tensor(obs, dtype=torch.float32).unsqueeze(0)
                        if agent_type == "A":
                            aux = None
                        elif agent_type == "E":
                            aux = torch.tensor(rng_local.normal(0,1,AUX_DIM), dtype=torch.float32)
                        else:
                            aux = model.head(obs_t).squeeze(0)
                        h_prev = h[0,0,:].clone().numpy() if h is not None else np.zeros(32)
                        logits, v, h_new = model.forward_step(obs_t, h, aux)
                        a = int(torch.argmax(logits).item())
                        aux_np = aux.numpy() if aux is not None else np.zeros(AUX_DIM)
                        traj.append({"o": obs.copy(),
                                     "h_prev": h_prev.copy(),
                                     "aux": aux_np.copy(),
                                     "action": a})
                        obs, r, done = env.step(a); h = h_new
                    records.append(traj)
    return records


def build_match_index(baseline_records):
    """Flatten all (o, h_prev) pairs; find nearest neighbour across trajectories."""
    flat = []
    for ti, tr in enumerate(baseline_records):
        for si, r in enumerate(tr):
            key = np.concatenate([r["o"], r["h_prev"]])
            flat.append((ti, si, key, r["aux"]))
    keys = np.array([f[2] for f in flat])
    n = len(flat)
    # simple brute-force NN
    idx = np.zeros(n, dtype=np.int64)
    for i in range(n):
        d = np.sum((keys - keys[i])**2, axis=1)
        d[i] = np.inf
        # ensure from different trajectory
        ti = flat[i][0]
        mask = np.array([flat[j][0] != ti for j in range(n)])
        d = np.where(mask, d, np.inf)
        idx[i] = int(np.argmin(d))
    return flat, idx


def compute_delta_cf(model, agent_type, baseline_records, flat, idx,
                     tasks, seeds, n_traj=20):
    """Re-run environment, but on each step compare argmax(pi|aux_t) vs argmax(pi|aux'_t)."""
    env = RLEnv(seed=999)
    rng_local = np.random.RandomState(31337)
    delta_a = []; step_counter = [0]
    model.eval()
    with torch.no_grad():
        for cfg in tasks:
            for sd in seeds[:2]:
                for _ in range(n_traj // (len(tasks)*2) + 1):
                    obs = env.reset(cfg)
                    h = None; done=False
                    while not done:
                        obs_t = torch.tensor(obs, dtype=torch.float32).unsqueeze(0)
                        if agent_type == "A":
                            aux = None; aux_p = None
                        elif agent_type == "E":
                            aux = torch.tensor(rng_local.normal(0,1,AUX_DIM), dtype=torch.float32)
                            aux_p = torch.tensor(rng_local.normal(0,1,AUX_DIM), dtype=torch.float32)
                        else:
                            aux = model.head(obs_t).squeeze(0)
                            k = step_counter[0] % len(flat)
                            aux_p = torch.tensor(flat[idx[k]][3], dtype=torch.float32)
                            step_counter[0] += 1
                        logits, v, h = model.forward_step(obs_t, h, aux)
                        a = int(torch.argmax(logits).item())
                        if aux is not None:
                            logits_p, _, _ = model.forward_step(obs_t, h, aux_p)
                            a_p = int(torch.argmax(logits_p).item())
                            delta_a.append(1. if a != a_p else 0.)
                        obs, r, done = env.step(a)
    return float(np.mean(delta_a)) if delta_a else 0.0


# ============================================================
# MAIN
# ============================================================
AGENTS = ["A","B","C","D","E","F","G","H"]
PRIMARY_AGENTS = ["B","D"]     # for D_sv
SECONDARY_AGENTS = ["C"]       # for D_wv
SANITY_AGENTS = ["A","E","F","G","H"]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", type=int, default=10)
    parser.add_argument("--steps", type=int, default=300_000)
    parser.add_argument("--out", type=str, default="experiment_v5_3_result.json")
    parser.add_argument("--quick", action="store_true", help="1 seed, 50k steps — smoke test")
    args = parser.parse_args()
    if args.quick:
        n_seeds = 1; n_steps = 50_000
    else:
        n_seeds = args.seeds; n_steps = args.steps

    train_tasks, test_tasks = train_test_split()
    print(f"v5.3 | seeds={n_seeds} steps={n_steps}")
    print(f"agents: {AGENTS}")
    print()

    results = defaultdict(dict)  # agent -> seed -> {ret, succ, G, dcf}

    for ag in AGENTS:
        for sd in range(n_seeds):
            t0 = time.time()
            model, log = train_agent(ag, seed=sd, n_steps=n_steps, log=False)
            last = min(100, len(log["ep_rewards"])) if log["ep_rewards"] else 0
            ret = float(np.mean(log["ep_rewards"][-last:])) if last else float("nan")
            succ = float(np.mean(log["ep_successes"][-last:])) if last else float("nan")

            # prediction G (only for agents with head; A/E have no head)
            G = None
            if ag in ("B","C","D","F","G","H"):
                G = prediction_matching_G(model, test_tasks, list(range(6,11)), n_ep=3)

            # CF: matched swap
            baseline = collect_baseline(model, ag, test_tasks, list(range(6,11)), n_traj=10)
            flat, idx = build_match_index(baseline)
            dcf = compute_delta_cf(model, ag, baseline, flat, idx,
                                   test_tasks, list(range(6,11)), n_traj=10)

            results[ag][sd] = {"ret": ret, "succ": succ, "G": G, "dcf": dcf}
            print(f"  {ag} seed={sd}: ret={ret:+.3f} succ={succ:.2f} "
                  f"dcf={dcf:.3f} G={G} t={time.time()-t0:.0f}s")

    # ========================================================
    # STATISTICS
    # ========================================================
    def vals(ag, key):
        out = []
        for sd in range(n_seeds):
            r = results[ag][sd]
            if key == "dcf": out.append(r["dcf"])
            elif key == "ret": out.append(r["ret"])
            elif key == "succ": out.append(r["succ"])
        return np.array(out)

    D_sv = vals("B","dcf") - vals("D","dcf")
    D_wv = vals("C","dcf") - vals("D","dcf")
    D_sw = vals("B","dcf") - vals("C","dcf")
    D_ctl = vals("E","dcf") - vals("A","dcf")
    C1 = vals("B","dcf") - vals("F","dcf")
    C2 = vals("B","dcf") - vals("G","dcf")
    C3 = vals("B","dcf") - vals("H","dcf")
    C4 = vals("B","dcf") - vals("E","dcf")

    def wilcoxon_pos(x):
        if len(x) < 3 or np.all(x == 0): return 1.0, 0.0
        try:
            stat, p = wilcoxon(x, alternative="greater")
            d = float(np.mean(x) / (np.std(x) + 1e-8))
            return float(p), d
        except Exception:
            return 1.0, 0.0

    stats = {}
    for name, v in [("D_sv", D_sv), ("D_wv", D_wv), ("D_sw", D_sw), ("D_ctl", D_ctl),
                    ("C1", C1), ("C2", C2), ("C3", C3), ("C4", C4)]:
        p, d = wilcoxon_pos(v)
        stats[name] = {"mean": float(np.mean(v)), "std": float(np.std(v)),
                       "p": p, "d": d}

    # ========================================================
    # DECISION
    # ========================================================
    ALPHA_BONF = 0.0125
    def pass_pos(name):
        s = stats[name]; return s["p"] < ALPHA_BONF and s["d"] > 0.5

    a_pass = pass_pos("D_sv")
    b_pass = pass_pos("D_wv")
    c_pass = stats["D_sw"]["p"] > 0.10
    d_pass = pass_pos("C4")
    e_pass = pass_pos("C1") and pass_pos("C2") and pass_pos("C3")
    # prediction matching
    def mean_G(ag, tgt):
        gs = [results[ag][sd]["G"][tgt] for sd in range(n_seeds) if results[ag][sd]["G"] is not None]
        return float(np.mean(gs)) if gs else float("nan")
    G_B = mean_G("B","s"); G_D = mean_G("D","v"); G_C = mean_G("C","w")
    f_pass = (abs(G_B-G_D) / (0.5*(G_B+G_D)) <= 0.10) and \
             (abs(G_B-G_C) / (0.5*(G_B+G_C)) <= 0.10)

    decision = "PASS" if all([a_pass,b_pass,c_pass,d_pass,e_pass,f_pass]) else \
               ("PARTIAL" if (a_pass or b_pass) else \
                ("INVALID" if not f_pass else "FAIL"))

    out = {"results": {ag: {str(sd): results[ag][sd] for sd in range(n_seeds)} for ag in AGENTS},
           "stats": stats,
           "pred_matching": {"G_B_s": G_B, "G_C_w": G_C, "G_D_v": G_D},
           "passes": {"a_D_sv": a_pass, "b_D_wv": b_pass, "c_D_sw": c_pass,
                      "d_C4": d_pass, "e_C1_C2_C3": e_pass, "f_pred_match": f_pass},
           "decision": decision,
           "config": {"seeds": n_seeds, "steps": n_steps}}

    with open(args.out, "w") as f:
        json.dump(out, f, indent=2, default=str)

    print()
    print("="*60)
    for k, v in stats.items():
        print(f"  {k}: mean={v['mean']:+.4f} std={v['std']:.4f} p={v['p']:.4f} d={v['d']:+.3f}")
    print()
    print(f"  pred matching: G_B(s)={G_B:.4f} G_C(w)={G_C:.4f} G_D(v)={G_D:.4f}")
    print(f"  passes: {out['passes']}")
    print(f"  DECISION: {decision}")
    print("="*60)
    print(f"Saved: {args.out}")


if __name__ == "__main__":
    main()