"""Soft Actor-Critic for ACAR (Algorithm 1 of the paper), CPU-friendly.

State  : fixed-dim pooling of the candidate feature matrix (mean|max|std
         over candidates + normalized candidate count). The channel-blind
         variant (SAC-B) removes the channel columns [sinr, etx, let] from
         Eq. (2) BEFORE pooling — the single-switch ablation.
Action : w in [0,1]^F over the FULL 5 features; for SAC-B the channel
         weights are fixed to 0 so the selection rule stays identical.
Reward : Eq. (4) with hand-set alpha in Phase 2 (LLM supplies it in
         Phase 3); the delivery term is credited retroactively to every
         transition of the packet's trajectory (trajectory-level credit).
Hyperparameters follow the canonical SAC configuration (Table VII).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as Fn

FULL_COLS = [0, 1, 2, 3, 4]          # [sinr, etx, prog, let, queue]
BLIND_COLS = [2, 4]                  # channel features removed
DELAY_MAX_MS = 10.0                  # per-hop budget: deadline/H_max
E_MAX_J = 3 * (10 ** (23 / 10) / 1000.0) * 0.5e-3   # MAX_RETX * e_slot

ALPHA_PHASE2 = np.array([1.0, 0.25, 0.25, 0.5])     # hand-set (pre-LLM)


def pool_state(feats: np.ndarray, cols) -> np.ndarray:
    f = feats[:, cols]
    return np.concatenate([f.mean(0), f.max(0), f.std(0),
                           [min(len(f) / 10.0, 1.0)]]).astype(np.float32)


def state_dim(cols) -> int:
    return 3 * len(cols) + 2      # +count, +traffic-class indicator


# --------------------------------------------------------------------------- #
class MLP(nn.Module):
    def __init__(self, inp, out, hidden=(256, 256)):
        super().__init__()
        layers, d = [], inp
        for h in hidden:
            layers += [nn.Linear(d, h), nn.ReLU()]
            d = h
        layers += [nn.Linear(d, out)]
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)


class Actor(nn.Module):
    """Squashed-Gaussian actor -> w in (0,1)^A."""

    def __init__(self, s_dim, a_dim):
        super().__init__()
        self.body = MLP(s_dim, 2 * a_dim)
        self.a_dim = a_dim

    def forward(self, s):
        mu_logstd = self.body(s)
        mu, log_std = mu_logstd.chunk(2, -1)
        log_std = torch.clamp(log_std, -5.0, 2.0)
        return mu, log_std

    def sample(self, s, deterministic=False):
        mu, log_std = self(s)
        if deterministic:
            z = mu
            logp = torch.zeros(s.shape[0], 1)
        else:
            std = log_std.exp()
            eps = torch.randn_like(mu)
            z = mu + std * eps
            logp = (-0.5 * ((eps) ** 2 + 2 * log_std
                            + np.log(2 * np.pi))).sum(-1, keepdim=True)
        a = 0.5 * (torch.tanh(z) + 1.0)                 # (0,1)
        # tanh-squash correction
        logp = logp - torch.log(
            torch.clamp(1 - torch.tanh(z) ** 2, min=1e-6)
        ).sum(-1, keepdim=True)
        return a, logp


class SAC:
    def __init__(self, s_dim, a_dim, lr=3e-4, gamma=0.99, tau=0.005,
                 device="cpu", seed=0):
        torch.manual_seed(seed)
        self.gamma, self.tau = gamma, tau
        self.actor = Actor(s_dim, a_dim).to(device)
        self.q1 = MLP(s_dim + a_dim, 1).to(device)
        self.q2 = MLP(s_dim + a_dim, 1).to(device)
        self.q1t = MLP(s_dim + a_dim, 1).to(device)
        self.q2t = MLP(s_dim + a_dim, 1).to(device)
        self.q1t.load_state_dict(self.q1.state_dict())
        self.q2t.load_state_dict(self.q2.state_dict())
        self.pi_opt = torch.optim.Adam(self.actor.parameters(), lr=lr)
        self.q_opt = torch.optim.Adam(
            list(self.q1.parameters()) + list(self.q2.parameters()), lr=lr)
        self.log_alpha = torch.zeros(1, requires_grad=True, device=device)
        self.a_opt = torch.optim.Adam([self.log_alpha], lr=lr)
        self.target_entropy = -float(a_dim)
        self.device = device

    def act(self, s_np, deterministic=False) -> np.ndarray:
        with torch.no_grad():
            s = torch.as_tensor(s_np, dtype=torch.float32,
                                device=self.device).unsqueeze(0)
            a, _ = self.actor.sample(s, deterministic)
        return a.squeeze(0).cpu().numpy()

    def update(self, batch) -> dict:
        s, a, r, s2, d = [torch.as_tensor(x, dtype=torch.float32,
                                          device=self.device) for x in batch]
        r, d = r.unsqueeze(-1), d.unsqueeze(-1)
        alpha = self.log_alpha.exp().detach()
        with torch.no_grad():
            a2, logp2 = self.actor.sample(s2)
            qt = torch.min(self.q1t(torch.cat([s2, a2], -1)),
                           self.q2t(torch.cat([s2, a2], -1)))
            y = r + self.gamma * (1 - d) * (qt - alpha * logp2)
        q1 = self.q1(torch.cat([s, a], -1))
        q2 = self.q2(torch.cat([s, a], -1))
        q_loss = Fn.mse_loss(q1, y) + Fn.mse_loss(q2, y)
        self.q_opt.zero_grad(); q_loss.backward(); self.q_opt.step()

        a_pi, logp = self.actor.sample(s)
        q_pi = torch.min(self.q1(torch.cat([s, a_pi], -1)),
                         self.q2(torch.cat([s, a_pi], -1)))
        pi_loss = (self.log_alpha.exp().detach() * logp - q_pi).mean()
        self.pi_opt.zero_grad(); pi_loss.backward(); self.pi_opt.step()

        al_loss = -(self.log_alpha
                    * (logp + self.target_entropy).detach()).mean()
        self.a_opt.zero_grad(); al_loss.backward(); self.a_opt.step()

        for q, qt_ in [(self.q1, self.q1t), (self.q2, self.q2t)]:
            for p_, pt in zip(q.parameters(), qt_.parameters()):
                pt.data.mul_(1 - self.tau).add_(self.tau * p_.data)
        return {"q_loss": float(q_loss.detach()),
                "pi_loss": float(pi_loss.detach()),
                "alpha": float(self.log_alpha.exp().detach())}


class Replay:
    def __init__(self, cap=100_000):
        self.cap = cap; self.buf = []; self.i = 0

    def push(self, tr):
        if len(self.buf) < self.cap:
            self.buf.append(tr)
        else:
            self.buf[self.i] = tr; self.i = (self.i + 1) % self.cap

    def sample(self, n, rng):
        idx = rng.integers(0, len(self.buf), n)
        s, a, r, s2, d = zip(*[self.buf[k] for k in idx])
        return (np.stack(s), np.stack(a), np.array(r, np.float32),
                np.stack(s2), np.array(d, np.float32))

    def __len__(self):
        return len(self.buf)


# --------------------------------------------------------------------------- #
@dataclass
class EpisodeStats:
    rewards: list
    delivered: int
    total: int


class SACPolicyHook:
    """Bridges PacketSim and SAC (Algorithm 1): decide/on_hop/on_terminal.

    Collects each packet's transitions, applies trajectory-level delivery
    credit on resolution, pushes to replay, and (in training mode) updates
    the networks every `update_every` decisions after `warmup` transitions.
    """

    def __init__(self, agent: SAC, blind: bool, train: bool,
                 alpha=ALPHA_PHASE2, pi_cls=None,
                 buffer: Replay | None = None,
                 update_every=1, batch=256, warmup=1000, seed=0):
        self.agent, self.train = agent, train
        self.cols = BLIND_COLS if blind else FULL_COLS
        self.blind = blind
        self.alpha = np.asarray(alpha, float)
        self.pi_cls = pi_cls or {"safety": 0.5, "nonsafety": 0.5}
        self.buf = buffer if buffer is not None else Replay()
        self.update_every, self.batch, self.warmup = update_every, batch, warmup
        self.rng = np.random.default_rng(seed)
        self.pending = []            # current packet's transitions
        self.last = None             # (state, action) awaiting reward
        self.decisions = 0
        self.ep_rewards = []
        self.losses = []

    # ---- PacketSim hook API ------------------------------------------- #
    def decide(self, feats: np.ndarray, cls: str = "safety") -> np.ndarray:
        s = np.concatenate([pool_state(feats, self.cols),
                            [1.0 if cls == "safety" else 0.0]]
                           ).astype(np.float32)
        a = self.agent.act(s, deterministic=not self.train)
        if self.last is not None:                    # close previous transition
            ps, pa, pr = self.last
            self.pending.append([ps, pa, pr, s, 0.0])
            self.last = None
        w = np.zeros(5, dtype=float)
        if self.blind:
            w[BLIND_COLS] = a
        else:
            w[:] = a
        self.last = (s, a, None)
        return w

    def on_hop(self, hop_delay_ms, e_hop_j, viol_fb, delivered_hop):
        r = (-self.alpha[1] * min(hop_delay_ms / DELAY_MAX_MS, 2.0)
             - self.alpha[2] * min(e_hop_j / E_MAX_J, 1.0)
             - self.alpha[3] * (1.0 if viol_fb else 0.0))
        s, a, _ = self.last
        self.last = (s, a, r)

    def on_terminal(self, delivered: bool, violated: bool,
                    cls: str = "safety"):
        if self.last is not None and self.last[2] is not None:
            s, a, r = self.last
            self.pending.append([s, a, r, s, 1.0])   # terminal: s2 unused
            self.last = None
        if not self.pending:
            self.last = None
            return
        # Delayed delivery credit: assigned ONCE to the terminal
        # transition after the packet's fate is resolved; the discounted
        # Bellman backups propagate it along the buffered trajectory.
        # class priority pi_cls scales the delivery credit (Eq. (1)/(4))
        credit = self.alpha[0] * 2.0 * self.pi_cls.get(cls, 0.5) \
            * (1.0 if delivered else 0.0)
        self.pending[-1][2] += credit \
            + (-self.alpha[3] if violated else 0.0)
        ep_r = 0.0
        for tr in self.pending:
            ep_r += tr[2]
            self.buf.push(tuple(tr))
        self.ep_rewards.append(ep_r)
        self.pending = []
        self.last = None
        if self.train:
            self.decisions += 1
            if (len(self.buf) >= self.warmup
                    and self.decisions % self.update_every == 0):
                self.losses.append(
                    self.agent.update(self.buf.sample(self.batch, self.rng)))
