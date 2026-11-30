"""PINN4SOH's 16 charge-curve features, computed from one cycle's raw charge data.

Definitions follow Wang et al. (2024), Supplementary Note 2, as checked against the PINN4SOH TJU files
(second_target/tju_feature_check.py):
- voltage window: constant-current charge samples with V in [V_end - 0.2, V_end];
- current window: constant-voltage charge samples with I in [0.1, 0.5] A;
- mean; standard deviation with divisor n; excess kurtosis and skewness without bias correction
  (scipy defaults), which is what the PINN4SOH files contain, not the n-1 forms printed in the supplement;
- charging time t_end - t_start; accumulated charge Q_end - Q_start from the cycler's charge counter;
- entropy -sum p log p with p = (x - min) / sum(x - min), natural log;
- slope (x_end - x_start) / (t_end - t_start), the supplement's Eq. 7. The PINN4SOH files hold some other,
  undocumented slope, so these two features are not a replica.
"""
import numpy as np
from scipy import stats

NAMES = ["voltage mean", "voltage std", "voltage kurtosis", "voltage skewness", "CC Q", "CC charge time",
         "voltage slope", "voltage entropy", "current mean", "current std", "current kurtosis",
         "current skewness", "CV Q", "CV charge time", "current slope", "current entropy"]
MIN_POINTS = 3


def entropy(x):
    p = x - x.min()
    p = p / p.sum()
    p = p[p > 0]
    return float(-(p * np.log(p)).sum())


def window_stats(t, x, q):
    """Eight statistics of one window, in PINN4SOH's order; NaN when the window has too few points."""
    if len(x) < MIN_POINTS or t[-1] <= t[0] or np.ptp(x) == 0:
        return [np.nan] * 8
    return [float(x.mean()), float(x.std()), float(stats.kurtosis(x)), float(stats.skew(x)),
            float(q[-1] - q[0]), float(t[-1] - t[0]), float((x[-1] - x[0]) / (t[-1] - t[0])), entropy(x)]


def cycle_features(t, v, i, q, cc, cv, v_end):
    """t in s, v in V, i in A (charge positive), q = cumulative charge in Ah; cc and cv are boolean masks
    of the constant-current and constant-voltage charge samples; v_end is the charge cut-off voltage."""
    w = cc & (v >= v_end - 0.2) & (v <= v_end)
    u = cv & (i >= 0.1) & (i <= 0.5)
    return window_stats(t[w], v[w], q[w]) + window_stats(t[u], i[u], q[u])
