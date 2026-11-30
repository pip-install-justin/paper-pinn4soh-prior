"""Trivial SOH baselines fitted on source training cells only, using the raw cycle count known at deployment."""
import numpy as np
from scipy.optimize import curve_fit


def fit_constant(c, y):
    m = float(np.mean(y))
    return lambda t: np.full(np.shape(t), m)


def fit_linear(c, y):
    b, a = np.polyfit(c, y, 1)
    return lambda t: a + b * np.asarray(t, float)


def fit_sqrt(c, y):
    b, a = np.polyfit(np.sqrt(c), y, 1)
    return lambda t: a + b * np.sqrt(np.asarray(t, float))


def fit_exp(c, y):
    f = lambda t, a, b, d: a * np.exp(-b * t) + d
    p, _ = curve_fit(f, c, y, p0=(0.2, 1e-3, 0.8), bounds=([0, 0, -2], [5, 1, 2]), maxfev=20000)
    return lambda t: f(np.asarray(t, float), *p)


FITS = {"constant": fit_constant, "linear": fit_linear, "sqrt": fit_sqrt, "exp": fit_exp}


def rmse(a, b):
    return float(np.sqrt(np.mean((np.asarray(a) - np.asarray(b)) ** 2)))
