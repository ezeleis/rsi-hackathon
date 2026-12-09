"""Bootstrap intervals, KL divergence and logprob helpers."""

from __future__ import annotations

import math

import numpy as np

_CHUNK_CELLS = 4_000_000


def _as_vector(values, name: str = "values") -> np.ndarray:
    arr = np.asarray(values, dtype=float).ravel()
    if arr.size == 0:
        raise ValueError(f"{name} must not be empty")
    return arr


def _resampled_stats(arr: np.ndarray, n_boot: int, rng: np.random.Generator, stat) -> np.ndarray:
    n = arr.size
    out = np.empty(n_boot, dtype=float)
    step = max(1, _CHUNK_CELLS // n)
    for start in range(0, n_boot, step):
        count = min(step, n_boot - start)
        sample = arr[rng.integers(0, n, size=(count, n))]
        try:
            chunk = np.asarray(stat(sample, axis=1), dtype=float)
        except TypeError:
            chunk = np.array([stat(row) for row in sample], dtype=float)
        out[start:start + count] = chunk
    return out


def _interval(point: float, boots: np.ndarray, alpha: float) -> tuple[float, float, float]:
    lo, hi = np.quantile(boots, [alpha / 2, 1 - alpha / 2])
    return float(point), float(lo), float(hi)


def bootstrap_ci(values, *, n_boot: int = 10000, alpha: float = 0.05, seed: int = 0,
                 stat=np.mean) -> tuple[float, float, float]:
    """Percentile bootstrap. Returns (point, lo, hi); a single value returns (v, v, v)."""
    arr = _as_vector(values)
    rng = np.random.default_rng(seed)
    return _interval(stat(arr), _resampled_stats(arr, n_boot, rng, stat), alpha)


def bootstrap_diff_ci(a, b, *, paired: bool = False, n_boot: int = 10000, alpha: float = 0.05,
                      seed: int = 0) -> tuple[float, float, float]:
    """Percentile bootstrap of mean(a) - mean(b). Paired resamples item-wise differences."""
    va, vb = _as_vector(a, "a"), _as_vector(b, "b")
    point = float(np.mean(va) - np.mean(vb))
    rng = np.random.default_rng(seed)
    if paired:
        if va.size != vb.size:
            raise ValueError(f"paired samples differ in length: {va.size} != {vb.size}")
        boots = _resampled_stats(va - vb, n_boot, rng, np.mean)
    else:
        boots = _resampled_stats(va, n_boot, rng, np.mean) - _resampled_stats(vb, n_boot, rng, np.mean)
    return _interval(point, boots, alpha)


def _normalised(dist, name: str) -> np.ndarray:
    arr = np.asarray(dist, dtype=float).ravel()
    total = arr.sum() if arr.size else 0.0
    if arr.size == 0 or not np.all(np.isfinite(arr)) or np.any(arr < 0) or total <= 0:
        raise ValueError(f"{name} must be non-negative, finite and sum to a positive value")
    return arr / total


def kl_divergence(p, q, *, eps: float = 1e-9) -> float:
    """KL(p || q) in nats. Inputs are normalised; q is floored at eps so the result stays finite."""
    if len(p) != len(q):
        raise ValueError(f"length mismatch: {len(p)} != {len(q)}")
    pn, qn = _normalised(p, "p"), _normalised(q, "q")
    qn = np.clip(qn, eps, None)
    qn = qn / qn.sum()
    mask = pn > 0
    return max(0.0, float(np.sum(pn[mask] * np.log(pn[mask] / qn[mask]))))


def mean_kl(ps, qs) -> float:
    """Mean of per-probe KL(p || q)."""
    if len(ps) != len(qs):
        raise ValueError(f"probe count mismatch: {len(ps)} != {len(qs)}")
    if len(ps) == 0:
        raise ValueError("no probes")
    return float(np.mean([kl_divergence(p, q) for p, q in zip(ps, qs)]))


def _fold(text: str) -> str:
    return text.strip().casefold()


def option_probs(top_logprobs: list[dict], options: dict[str, list[str]]) -> dict[str, float]:
    """Probability of each option at ONE token position, renormalised over the options."""
    mass = {}
    for name, forms in options.items():
        wanted = {_fold(form) for form in forms}
        mass[name] = sum(math.exp(entry["logprob"]) for entry in top_logprobs if _fold(entry["token"]) in wanted)
    total = sum(mass.values())
    if total <= 0:
        raise ValueError("none of the options appear in top_logprobs")
    return {name: value / total for name, value in mass.items()}


def half_life(rounds: list[float], values: list[float]) -> float | None:
    """First linearly interpolated x where value <= values[0] / 2; None if never."""
    if len(rounds) != len(values):
        raise ValueError(f"length mismatch: {len(rounds)} != {len(values)}")
    if not values:
        return None
    target = values[0] / 2
    for i, value in enumerate(values):
        if value <= target:
            if i == 0:
                return float(rounds[0])
            x0, x1, v0 = rounds[i - 1], rounds[i], values[i - 1]
            return float(x0 + (v0 - target) / (v0 - value) * (x1 - x0))
    return None


def logistic_crossing(xs: list[float], ps: list[float]) -> float | None:
    """x where p = 0.5 for p = sigmoid(a + b*x) fitted by least squares on the logit; None if degenerate."""
    if len(xs) != len(ps):
        raise ValueError(f"length mismatch: {len(xs)} != {len(ps)}")
    if len(xs) < 2:
        return None
    x = np.asarray(xs, dtype=float)
    p = np.clip(np.asarray(ps, dtype=float), 1e-4, 1 - 1e-4)
    y = np.log(p / (1 - p))
    dx = x - x.mean()
    sxx = float(np.sum(dx * dx))
    if not math.isfinite(sxx) or sxx == 0:
        return None
    b = float(np.sum(dx * (y - y.mean()))) / sxx
    if not math.isfinite(b) or b == 0:
        return None
    a = float(y.mean()) - b * float(x.mean())
    crossing = -a / b
    return crossing if math.isfinite(crossing) else None
