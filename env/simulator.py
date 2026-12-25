"""Packet-level system simulator — Phase 1 (no learning).

Implements the shared forwarding architecture of the case study:
every scheme scores neighbors with w . f_i (Eq. (3)) over the feature
vector of Eq. (2); schemes differ ONLY in how w is produced.

System-level abstractions (documented in Sec. VIII-D):
  * mobility frozen within one FCD step (100 ms; vehicles move <= ~3 m)
  * per-hop attempt = one sidelink slot (mu=1 -> 0.5 ms) incl. queueing
  * success iff post-fading SINR >= MCS0 threshold (link-to-system)
  * up to MAX_RETX attempts per hop (HARQ-like), then the packet drops
  * interference: activity-factor transmitters on shared subchannels
  * energy: E = P_tx * T_slot per attempt; beacons counted as control
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from channel import models as M
from channel.pathloss import make_pathloss
from channel.shadowing import ShadowingField

SLOT_S = 0.5e-3          # NR sidelink slot @ mu=1
SEL_DELAY_MS = (0.5, 5.0)  # Mode-2 resource-selection latency, U[a,b] ms
                           # (system-level surrogate of the selection window)
MAX_RETX = 3             # attempts per hop before per-hop failure
H_MAX_DEFAULT = 10       # hop budget (Phi.H_max default in Phase 1)
ACTIVITY = 0.10          # background transmitter activity factor
LOS_BLOCK_S = 1.0
BEACON_RATE_HZ = 10.0    # periodic beacons (feed LET/positions) -> control

# feature normalization constants (documented; fixed across schemes)
SINR_LO, SINR_HI = -10.0, 30.0
ETX_HI = 5.0
LET_HI = 30.0
QUEUE_HI = 10.0


@dataclass
class Packet:
    src: int
    dst: int
    cls: str                 # 'safety' | 'nonsafety'
    size_bytes: int
    deadline_ms: float | None
    t_created: float
    hops: int = 0
    delay_ms: float = 0.0
    visited: set = field(default_factory=set)


@dataclass
class Counters:
    generated: dict = field(default_factory=lambda: {"safety": 0,
                                                     "nonsafety": 0})
    delivered: dict = field(default_factory=lambda: {"safety": 0,
                                                     "nonsafety": 0})
    in_deadline: dict = field(default_factory=lambda: {"safety": 0,
                                                       "nonsafety": 0})
    drop_void: int = 0
    drop_retx: int = 0
    drop_hops: int = 0
    delays_ms: list = field(default_factory=list)
    hop_counts: list = field(default_factory=list)
    e_data_j: float = 0.0
    e_retx_j: float = 0.0
    e_ctrl_j: float = 0.0
    tx_attempts: int = 0


class PacketSim:
    """One evaluation run of a fixed-weight (or callable) policy."""

    def __init__(self, cfg: dict, seed: int):
        self.cfg = cfg
        self.rng = np.random.default_rng(seed)
        self.seed = seed
        ch, ac = cfg["channel"], cfg["access"]
        self.pl_fn = make_pathloss(ch)
        self.fade = M.make_fading(ch)
        self.shadow = ShadowingField(
            ch["shadowing"]["sigma_db"],
            ch["shadowing"]["decorrelation_distance_m"], seed=seed)
        self.p_los = float(ch["los"]["p_los"])
        self.nlos_excess = 0.0 if ch["path_loss"]["model"] == "dual_slope" \
            else 12.0
        self.bw = float(ac["bandwidth_hz"])
        self.nf = float(ac["noise_figure_db"])
        self.ptx_dbm = float(ac["tx_power_dbm"])
        self.range_m = float(ac["max_range_m"])
        self.n_sub = int(ac.get("n_subchannels", 5))
        self.e_slot_j = 10 ** (self.ptx_dbm / 10) / 1000.0 * SLOT_S
        self.gamma_min_db = -np.inf     # set by apply_phi (Eq. (1))
        self.h_max = H_MAX_DEFAULT

    def apply_phi(self, phi: dict) -> None:
        """Wire the validated configuration Phi into the forwarding rule."""
        self.gamma_min_db = float(phi["gamma_min_db"])
        self.h_max = int(phi["h_max"])

    # ------------------------------------------------------------------ #
    def _snapshot_cache(self, s):
        """Precompute pairwise PL(+NLoS)+shadowing [dB] and mean-SNR for one
        snapshot (vectorized); LoS re-drawn per LOS_BLOCK_S."""
        key = (id(s), int(s.time // LOS_BLOCK_S))
        if getattr(self, "_ck", None) == key:
            return self._c
        n = s.n
        diff = s.pos[:, None, :] - s.pos[None, :, :]
        d = np.sqrt((diff ** 2).sum(-1))
        pl = self.pl_fn(np.maximum(d, 1.0))
        block = key[1]
        # vectorized per-(pair, block) LoS draw: seeded generator keyed by
        # (run seed, block); pair identity via sorted index hash -> stable
        # within a snapshot set, symmetric, block-persistent
        g = np.random.default_rng((self.seed * 1_000_003 + block) % 2**31)
        u = g.random((n, n))
        u = np.minimum(u, u.T)              # symmetric draw
        los = u < self.p_los
        np.fill_diagonal(los, True)
        pl = pl + np.where(los, 0.0, self.nlos_excess)
        mid = (s.pos[:, None, :] + s.pos[None, :, :]) / 2.0
        sh = self.shadow.value(mid.reshape(-1, 2)).reshape(n, n)
        loss = pl + sh                     # deterministic part [dB]
        snr_mean = self.ptx_dbm - loss - M.noise_dbm(self.bw, self.nf)
        self._ck, self._c = key, {"d": d, "loss": loss,
                                  "snr_mean": snr_mean, "n": n,
                                  "los": los}
        return self._c

    def _link_sinr_db(self, s, i, j) -> float:
        """One transmission attempt i->j: fading draw + co-subchannel
        interference (vectorized over interferers)."""
        c = self._snapshot_cache(s)
        g = float(self.fade(1, self.rng)[0])
        prx = self.ptx_dbm - c["loss"][i, j] + 10 * np.log10(g)
        n = c["n"]
        act = self.rng.random(n) < (ACTIVITY / self.n_sub)
        act[i] = act[j] = False
        act &= c["d"][:, j] > 1.0
        idx = np.where(act)[0]
        if idx.size:
            gk = self.fade(idx.size, self.rng)
            i_mw = np.sum(10 ** ((self.ptx_dbm - c["loss"][idx, j]
                                  + 10 * np.log10(gk)) / 10))
            i_dbm = np.array([10 * np.log10(i_mw)])
        else:
            i_dbm = None
        return float(M.sinr_db(np.array([prx]), i_dbm, self.bw, self.nf)[0])

    def _p_success_est(self, s, i, j, n_draws=6) -> float:
        """PRR-probe proxy for the ETX feature: fading-only success rate at
        the link's mean SNR (vectorized; interference excluded from the
        *estimate* by design — it is a noisy observable feature)."""
        c = self._snapshot_cache(s)
        thr = M.MCS_TABLE[0][0]
        g = self.fade(n_draws, self.rng)
        ok = (c["snr_mean"][i, j] + 10 * np.log10(g)) >= thr
        return max(float(ok.mean()), 1e-2)

    # ------------------------------------------------------------------ #
    def _features_all(self, snap, holder, cand, dst, queue_len
                      ) -> np.ndarray:
        """Vectorized Eq. (2) feature matrix (C,5), all in [0,1], higher =
        better: [sinr, etx(inv), progress, let, queue(inv)]. The ETX
        feature uses the closed-form fading success probability (analytic
        PRR proxy)."""
        pos, vel = snap.pos, snap.vel
        c = self._snapshot_cache(snap)
        idx = np.asarray(cand, int)
        snr_m = c["snr_mean"][holder, idx]
        g = self.fade(idx.size, self.rng)
        sinr = snr_m + 10 * np.log10(g)
        thr = M.MCS_TABLE[0][0]
        p = M.success_prob_analytic(self.cfg["channel"]["fading"],
                                    snr_m, thr)
        etx = 1.0 / (p * p)
        dp = pos[idx] - pos[holder]
        dv = vel[idx] - vel[holder]
        a = (dv ** 2).sum(1)
        b = 2.0 * (dp * dv).sum(1)
        cc = (dp ** 2).sum(1) - self.range_m ** 2
        disc = np.maximum(b * b - 4 * a * cc, 0.0)
        with np.errstate(divide="ignore", invalid="ignore"):
            let = np.where(a < 1e-12, np.inf,
                           (-b + np.sqrt(disc)) / (2 * np.maximum(a, 1e-12)))
        let = np.where(cc > 0, 0.0, let)
        prog = (np.linalg.norm(pos[holder] - pos[dst])
                - np.linalg.norm(pos[idx] - pos[dst], axis=1)) / self.range_m
        f = np.stack([
            np.clip((sinr - SINR_LO) / (SINR_HI - SINR_LO), 0, 1),
            np.clip(1.0 - (etx - 1.0) / (ETX_HI - 1.0), 0, 1),
            np.clip(prog, 0, 1),
            np.clip(np.where(np.isfinite(let), let, LET_HI) / LET_HI, 0, 1),
            np.clip(1.0 - queue_len[idx] / QUEUE_HI, 0, 1),
        ], axis=1)
        return f

    # ------------------------------------------------------------------ #
    def run(self, trace, weights: np.ndarray, sample_every_s: float = 1.0,
            max_steps: int | None = None) -> dict:
        """Simulate; `weights` is the fixed scoring vector w (GEO/CA-H)."""
        cfgT = self.cfg["traffic"]["classes"]
        cnt = Counters()
        w = weights if (hasattr(weights, "decide") or callable(weights)) \
            else np.asarray(weights, float)

        snaps = [s for s in trace.snapshots
                 if abs((s.time / sample_every_s)
                        - round(s.time / sample_every_s)) < 1e-6]
        if max_steps:
            snaps = snaps[:max_steps]

        for s in snaps:
            n = s.n
            if n < 2:
                continue
            pos, vel, ids = s.pos, s.vel, s.ids
            queue_len = np.zeros(n, int)
            # control energy: beacons during this sampled second
            cnt.e_ctrl_j += n * BEACON_RATE_HZ * sample_every_s \
                * self.e_slot_j

            # -- packet generation for this sampled interval -------------
            pkts: list[Packet] = []
            for v in range(n):
                if self.rng.random() < min(
                        cfgT["safety"]["rate_hz"] * sample_every_s
                        * 0.1, 1.0):          # thinned for tractability
                    dst = int(self.rng.integers(0, n - 1))
                    dst += (dst >= v)
                    pkts.append(Packet(v, dst, "safety",
                                       cfgT["safety"]["size_bytes"],
                                       cfgT["safety"]["deadline_ms"],
                                       s.time))
                if self.rng.random() < min(
                        cfgT["nonsafety"]["mean_rate_hz"] * sample_every_s
                        * 0.1, 1.0):
                    dst = int(self.rng.integers(0, n - 1))
                    dst += (dst >= v)
                    pkts.append(Packet(v, dst, "nonsafety",
                                       cfgT["nonsafety"]["size_bytes"],
                                       None, s.time))

            # -- forward each packet to a terminal state -----------------
            for pk in pkts:
                cnt.generated[pk.cls] += 1
                holder = pk.src
                pk.visited.add(holder)
                while True:
                    if holder == pk.dst:
                        cnt.delivered[pk.cls] += 1
                        cnt.delays_ms.append(pk.delay_ms)
                        cnt.hop_counts.append(pk.hops)
                        in_dl = (pk.deadline_ms is None
                                 or pk.delay_ms <= pk.deadline_ms)
                        if in_dl:
                            cnt.in_deadline[pk.cls] += 1
                        if hasattr(w, "on_terminal"):
                            w.on_terminal(True, not in_dl, pk.cls)
                        break
                    if pk.hops >= self.h_max:
                        cnt.drop_hops += 1
                        if hasattr(w, "on_terminal"):
                            w.on_terminal(False, True, pk.cls)
                        break
                    # Candidate set (identical for ALL schemes): in-range,
                    # unvisited neighbors with strictly positive geographic
                    # progress — the greedy forwarding family; recovery
                    # strategies are out of scope (documented). Schemes
                    # differ only in the scoring weights over this set.
                    d_all = np.linalg.norm(pos - pos[holder], axis=1)
                    d_dst = np.linalg.norm(pos - pos[pk.dst], axis=1)
                    d_hold = d_dst[holder]
                    mask = ((d_all > 0.5) & (d_all <= self.range_m)
                            & (d_dst < d_hold - 1e-9))
                    if pk.visited:
                        mask[list(pk.visited)] = False
                    cand = np.where(mask)[0].tolist()
                    if not cand:
                        cnt.drop_void += 1      # void / local maximum
                        if hasattr(w, "on_terminal") and pk.hops > 0:
                            w.on_terminal(False, False, pk.cls)
                        break
                    feats = self._features_all(s, holder, cand, pk.dst,
                                               queue_len)
                    if hasattr(w, "decide"):
                        w_t = w.decide(feats, pk.cls)
                    elif callable(w):
                        w_t = w(feats)
                    else:
                        w_t = w
                    scores = feats @ w_t
                    admissible = feats[:, 0] * (SINR_HI - SINR_LO) \
                        + SINR_LO >= self.gamma_min_db
                    if admissible.any():        # Eq. (3) with admission
                        pool = np.where(admissible)[0]
                        viol_fb = False
                    else:                       # Q5 fallback: relax + mark
                        pool = np.arange(len(cand))
                        viol_fb = True
                    j_star = cand[int(pool[np.argmax(scores[pool])])]

                    # per-hop attempts
                    d_ij = float(d_all[j_star])
                    delivered_hop = False
                    hop_delay_ms = float(
                        self.rng.uniform(*SEL_DELAY_MS))   # Mode-2 selection
                    pk.delay_ms += hop_delay_ms
                    e_hop_j = 0.0
                    for att in range(MAX_RETX):
                        wait = queue_len[holder] * SLOT_S
                        pk.delay_ms += (wait + SLOT_S) * 1e3
                        hop_delay_ms += (wait + SLOT_S) * 1e3
                        cnt.tx_attempts += 1
                        e_hop_j += self.e_slot_j
                        if att == 0:
                            cnt.e_data_j += self.e_slot_j
                        else:
                            cnt.e_retx_j += self.e_slot_j
                        sinr = self._link_sinr_db(s, holder, j_star)
                        if M.tx_success(np.array([sinr]))[0]:
                            delivered_hop = True
                            break
                    if hasattr(w, "on_hop"):
                        w.on_hop(hop_delay_ms, e_hop_j, viol_fb,
                                 delivered_hop)
                    if not delivered_hop:
                        cnt.drop_retx += 1
                        if hasattr(w, "on_terminal"):
                            w.on_terminal(False, False, pk.cls)
                        break
                    queue_len[holder] = max(queue_len[holder] - 1, 0)
                    queue_len[j_star] += 1
                    holder = j_star
                    pk.visited.add(holder)
                    pk.hops += 1

        return self._metrics(cnt)

    # ------------------------------------------------------------------ #
    @staticmethod
    def _metrics(c: Counters) -> dict:
        gen = sum(c.generated.values())
        dlv = sum(c.delivered.values())
        bits = None  # per-class sizes differ; report energy per delivered pkt
        return {
            "generated": dict(c.generated),
            "delivered": dict(c.delivered),
            "pdr_total": dlv / max(gen, 1),
            "pdr_safety": c.delivered["safety"] / max(c.generated["safety"], 1),
            "deadline_ratio_safety": (c.in_deadline["safety"]
                                      / max(c.generated["safety"], 1)),
            "mean_delay_ms": float(np.mean(c.delays_ms)) if c.delays_ms
            else float("nan"),
            "p95_delay_ms": float(np.percentile(c.delays_ms, 95))
            if c.delays_ms else float("nan"),
            "mean_hops": float(np.mean(c.hop_counts)) if c.hop_counts
            else float("nan"),
            "drops": {"void": c.drop_void, "retx": c.drop_retx,
                      "hop_budget": c.drop_hops},
            "energy_j": {"data": c.e_data_j,
                         "retx": c.e_retx_j,
                         "control": c.e_ctrl_j},
            "energy_per_delivered_mj": round(
                (c.e_data_j + c.e_retx_j + c.e_ctrl_j) / max(dlv, 1) * 1e3,
                4),
            "tx_attempts": c.tx_attempts,
        }
