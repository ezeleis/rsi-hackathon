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


_TOKEN_MARKERS = "\u2581\u0120"  # sentencepiece and BPE word-start markers
_LEADING = "(\"'"
_TRAILING = ".,:)\"'"


def _fold(text: str) -> str:
    """The comparison form of a token or of a listed surface form.

    Strips whitespace, leading tokenizer markers, a leading ``(`` or quote and trailing
    ``. , : ) " '``, then case-folds: ``"\u2581(a)."`` and ``" A"`` both become ``"a"``.
    """
    text = text.strip().lstrip(_TOKEN_MARKERS).strip()
    text = text.lstrip(_LEADING).rstrip(_TRAILING)
    return text.strip().casefold()


def _option_masses(top_logprobs: list[dict], options: dict[str, list[str]]) -> dict[str, float]:
    """Un-renormalised probability per option. Unusable entries are skipped."""
    owner: dict[str, str] = {}
    for name, forms in options.items():
        for form in forms:
            folded = _fold(form)
            if not folded:
                continue
            if owner.setdefault(folded, name) != name:
                raise ValueError(
                    f"surface form {form!r} is listed under two options: {owner[folded]!r} and {name!r}"
                )
    mass = {name: 0.0 for name in options}
    for entry in top_logprobs:
        if not isinstance(entry, dict):
            continue
        token, logprob = entry.get("token"), entry.get("logprob")
        if not isinstance(token, str):
            continue
        if isinstance(logprob, bool) or not isinstance(logprob, (int, float)) or math.isnan(logprob):
            continue
        name = owner.get(_fold(token))
        if name is not None:
            mass[name] += math.exp(logprob)
    return mass


def option_probs(top_logprobs: list[dict], options: dict[str, list[str]]) -> dict[str, float]:
    """Probability of each option at ONE token position, renormalised over the options.

    Tokens and listed forms are compared after ``_fold``. A form listed under two options
    raises ``ValueError``; entries without a ``token`` or a numeric ``logprob`` are skipped.
    Use ``option_mass`` to see how much probability the options held before renormalising.
    """
    mass = _option_masses(top_logprobs, options)
    total = sum(mass.values())
    if total <= 0:
        raise ValueError("none of the options appear in top_logprobs")
    return {name: value / total for name, value in mass.items()}


def option_mass(top_logprobs: list[dict], options: dict[str, list[str]]) -> float:
    """Total un-renormalised probability that fell on the listed options at ONE position.

    A small value means the options were barely present among the top tokens, so the
    renormalised ``option_probs`` at that position rest on little mass and should be flagged.
    """
    return float(sum(_option_masses(top_logprobs, options).values()))


def half_life(rounds: list[float], values: list[float]) -> float | None:
    """First linearly interpolated x where value <= values[0] / 2; None if never.

    None as well when ``values[0] <= 0`` (half of nothing is not a decay) or any value is NaN.
    """
    if len(rounds) != len(values):
        raise ValueError(f"length mismatch: {len(rounds)} != {len(values)}")
    if len(values) == 0:
        return None
    if any(math.isnan(value) for value in values) or values[0] <= 0:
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
    """x where p = 0.5 for p = sigmoid(a + b*x) fitted by least squares on the logit.

    None if the fit is degenerate or any input is NaN. The result is NOT limited to the
    sampled range: when every p lies on one side of 0.5 the crossing is extrapolated beyond
    min(xs)..max(xs). Callers must censor such values themselves.
    """
    if len(xs) != len(ps):
        raise ValueError(f"length mismatch: {len(xs)} != {len(ps)}")
    if len(xs) < 2:
        return None
    x = np.asarray(xs, dtype=float)
    p = np.asarray(ps, dtype=float)
    if np.isnan(x).any() or np.isnan(p).any():
        return None
    p = np.clip(p, 1e-4, 1 - 1e-4)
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
