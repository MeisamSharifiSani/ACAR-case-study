"""Baseline policies = frozen weight vectors over the Eq. (2) features
[sinr, etx(inv), progress, let, queue(inv)] — see Sec. VIII-C.

GEO  : channel-ignored greedy geographic forwarding (progress only)
CA-H : fixed equal weights over all features (channel-measured heuristic)
"""

import numpy as np

GEO_W = np.array([0.0, 0.0, 1.0, 0.0, 0.0])
CAH_W = np.full(5, 0.2)

BASELINES = {"GEO": GEO_W, "CA-H": CAH_W}
