"""Split conformal prediction and online ACI set predictors."""

from __future__ import annotations

import math
from collections import deque
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field

import numpy as np


def scores_to_probs(score_dict: Mapping[str, float], temperature: float = 2.2) -> dict[str, float]:
    """Map non-negative component scores to normalized probability weights."""
    if not score_dict:
        raise ValueError("score_dict must contain at least one candidate service.")
    svcs = sorted(score_dict.keys())
    raw = np.array([math.log1p(max(float(score_dict[s]), 0.0)) for s in svcs], dtype=float)
    max_r = float(np.max(raw))
    iqr_r = float(np.percentile(raw, 75) - np.percentile(raw, 25))
    scale = max(iqr_r, float(np.std(raw)), 1e-6)
    logits = np.clip(temperature * (raw - max_r) / scale, -60.0, 0.0)
    exp_l = np.exp(logits)
    probs = exp_l / float(np.sum(exp_l))
    return dict(zip(svcs, (float(p) for p in probs), strict=True))


def ordered_candidates(probs: Mapping[str, float]) -> list[tuple[str, float]]:
    """Sort candidates by descending probability with lexicographic tie-breaking."""
    return sorted(probs.items(), key=lambda kv: (-float(kv[1]), kv[0]))


def predict_top_k(probs: Mapping[str, float], k: int = 1) -> list[str]:
    if k < 1:
        raise ValueError("k must be >= 1.")
    return [svc for svc, _ in ordered_candidates(probs)[:k]]


def predict_uncalibrated_softmax(probs: Mapping[str, float], alpha: float = 0.10) -> list[str]:
    """Accumulate highest-probability candidates until mass reaches 1 - alpha."""
    if not (0.0 < alpha < 1.0):
        raise ValueError("alpha must be in (0, 1).")
    target_mass = 1.0 - alpha
    cum = 0.0
    chosen: list[str] = []
    for svc, p in ordered_candidates(probs):
        chosen.append(svc)
        cum += float(p)
        if cum >= target_mass:
            break
    return chosen


def conformal_quantile(scores: Sequence[float] | np.ndarray, alpha: float) -> float:
    """Order statistic ceil((n + 1) * (1 - alpha)) / n of calibration nonconformity scores."""
    if not (0.0 < alpha < 1.0):
        raise ValueError("alpha must be in (0, 1).")
    arr = np.asarray(scores, dtype=float)
    n = len(arr)
    if n == 0:
        raise ValueError("Calibration scores cannot be empty.")
    rank_idx = math.ceil((n + 1) * (1.0 - alpha))
    if rank_idx > n:
        return math.inf
    return float(np.quantile(arr, rank_idx / n, method="higher"))


def lac_nonconformity(probs: Mapping[str, float], true_service: str) -> float:
    return float(1.0 - float(probs.get(true_service, 0.0)))


def lac_predict_set(
    probs: Mapping[str, float],
    q_hat: float,
    ensure_nonempty: bool = True,
) -> list[str]:
    ordered = ordered_candidates(probs)
    if math.isinf(q_hat) and q_hat > 0:
        return [svc for svc, _ in ordered]
    chosen = [svc for svc, p in ordered if (1.0 - float(p)) <= q_hat + 1e-12]
    if not chosen and ensure_nonempty and ordered:
        chosen = [ordered[0][0]]
    return chosen


def raps_nonconformity(
    probs: Mapping[str, float],
    true_service: str,
    k_reg: int = 2,
    lambda_reg: float = 0.02,
    u: float = 1.0,
) -> float:
    """RAPS score (Angelopoulos et al., 2021); u=1.0 gives the deterministic upper envelope."""
    ordered = ordered_candidates(probs)
    cum_before = 0.0
    for idx, (svc, p) in enumerate(ordered, start=1):
        if svc == true_service:
            reg = lambda_reg * max(0, idx - k_reg)
            return float(cum_before + u * float(p) + reg)
        cum_before += float(p)
    return float(1.0 + lambda_reg * max(0, len(ordered) + 1 - k_reg))


def raps_predict_set(
    probs: Mapping[str, float],
    q_hat: float,
    k_reg: int = 2,
    lambda_reg: float = 0.02,
    u: float = 1.0,
    ensure_nonempty: bool = True,
) -> list[str]:
    ordered = ordered_candidates(probs)
    if math.isinf(q_hat) and q_hat > 0:
        return [svc for svc, _ in ordered]
    chosen: list[str] = []
    cum_before = 0.0
    for idx, (svc, p) in enumerate(ordered, start=1):
        reg = lambda_reg * max(0, idx - k_reg)
        if cum_before + u * float(p) + reg <= q_hat + 1e-12:
            chosen.append(svc)
        cum_before += float(p)
    if not chosen and ensure_nonempty and ordered:
        chosen = [ordered[0][0]]
    return chosen


@dataclass
class SplitConformalCalibrator:
    """Split conformal calibrator for LAC and RAPS nonconformity scores."""

    alpha: float = 0.10
    method: str = "lac"
    k_reg: int = 2
    lambda_reg: float = 0.02
    q_hat: float = 1.0
    calibration_scores: list[float] = field(default_factory=list)

    def fit(
        self,
        probs_list: Sequence[Mapping[str, float]],
        true_services: Sequence[str],
    ) -> SplitConformalCalibrator:
        if len(probs_list) != len(true_services) or len(probs_list) == 0:
            raise ValueError("probs_list and true_services must be non-empty and match in length.")
        method_norm = self.method.lower()
        if method_norm == "lac":
            scores = [lac_nonconformity(p, y) for p, y in zip(probs_list, true_services, strict=True)]
        elif method_norm == "raps":
            scores = [
                raps_nonconformity(p, y, k_reg=self.k_reg, lambda_reg=self.lambda_reg, u=1.0)
                for p, y in zip(probs_list, true_services, strict=True)
            ]
        else:
            raise ValueError(f"Unsupported method {self.method!r}; expected 'lac' or 'raps'.")
        self.calibration_scores = sorted(float(s) for s in scores)
        self.q_hat = conformal_quantile(self.calibration_scores, self.alpha)
        return self

    def predict_set(self, probs: Mapping[str, float], ensure_nonempty: bool = True) -> list[str]:
        method_norm = self.method.lower()
        if method_norm == "lac":
            return lac_predict_set(probs, self.q_hat, ensure_nonempty=ensure_nonempty)
        if method_norm == "raps":
            return raps_predict_set(
                probs,
                self.q_hat,
                k_reg=self.k_reg,
                lambda_reg=self.lambda_reg,
                u=1.0,
                ensure_nonempty=ensure_nonempty,
            )
        raise ValueError(f"Unsupported method {self.method!r}")

    def to_dict(self) -> dict[str, object]:
        return {
            "alpha": self.alpha,
            "method": self.method,
            "k_reg": self.k_reg,
            "lambda_reg": self.lambda_reg,
            "q_hat": None if math.isinf(self.q_hat) else self.q_hat,
            "q_hat_is_inf": math.isinf(self.q_hat),
            "n_calibration": len(self.calibration_scores),
            "calibration_scores": self.calibration_scores,
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, object]) -> SplitConformalCalibrator:
        q_is_inf = bool(payload.get("q_hat_is_inf", False))
        raw_q = payload.get("q_hat")
        q_val = math.inf if (q_is_inf or raw_q is None) else float(str(raw_q))
        raw_scores = payload.get("calibration_scores", [])
        cal_scores = [float(x) for x in raw_scores] if isinstance(raw_scores, list) else []
        return cls(
            alpha=float(str(payload["alpha"])),
            method=str(payload.get("method", "lac")),
            k_reg=int(str(payload.get("k_reg", 2))),
            lambda_reg=float(str(payload.get("lambda_reg", 0.02))),
            q_hat=q_val,
            calibration_scores=cal_scores,
        )


@dataclass
class OnlineACIConformal:
    """Online Adaptive Conformal Inference (Gibbs & Candes, 2021) with optional feedback delay."""

    calibration_scores: Sequence[float]
    alpha: float = 0.10
    gamma: float = 0.035
    method: str = "lac"
    k_reg: int = 2
    lambda_reg: float = 0.02
    ensure_nonempty: bool = True
    feedback_delay: int = 0
    alpha_t: float = field(init=False)
    _sorted_scores: np.ndarray = field(init=False, repr=False)
    _pending_errors: deque[float] = field(init=False, repr=False)

    def __post_init__(self) -> None:
        if not (0.0 < self.alpha < 1.0):
            raise ValueError("alpha must be in (0, 1).")
        if self.gamma <= 0.0:
            raise ValueError("gamma must be > 0.")
        if self.feedback_delay < 0:
            raise ValueError("feedback_delay must be >= 0.")
        if len(self.calibration_scores) == 0:
            raise ValueError("calibration_scores cannot be empty.")
        self.alpha_t = float(self.alpha)
        self._sorted_scores = np.sort(np.asarray(self.calibration_scores, dtype=float))
        self._pending_errors = deque()

    def current_threshold(self) -> float:
        if self.alpha_t <= 0.0:
            return math.inf
        if self.alpha_t >= 1.0:
            return -math.inf
        n = len(self._sorted_scores)
        s_max = float(self._sorted_scores[-1])
        if self.alpha_t < 1.0 / (n + 1):
            frac = 1.0 - self.alpha_t * (n + 1)
            upper_anchor = max(s_max, 0.992) if self.method.lower() == "lac" else (s_max + 0.25)
            return float(s_max + frac * (upper_anchor - s_max))
        rank_idx = math.ceil((n + 1) * (1.0 - self.alpha_t))
        if rank_idx <= 0:
            return -math.inf
        return float(self._sorted_scores[min(rank_idx, n) - 1])

    def predict_set(self, probs: Mapping[str, float]) -> list[str]:
        ordered = ordered_candidates(probs)
        q_t = self.current_threshold()
        if math.isinf(q_t) and q_t > 0:
            return [svc for svc, _ in ordered]
        if math.isinf(q_t) and q_t < 0:
            return [ordered[0][0]] if (self.ensure_nonempty and ordered) else []
        if self.method.lower() == "lac":
            return lac_predict_set(probs, q_t, ensure_nonempty=self.ensure_nonempty)
        if self.method.lower() == "raps":
            return raps_predict_set(
                probs,
                q_t,
                k_reg=self.k_reg,
                lambda_reg=self.lambda_reg,
                u=1.0,
                ensure_nonempty=self.ensure_nonempty,
            )
        raise ValueError(f"Unsupported method {self.method!r}")

    def step(self, probs: Mapping[str, float], true_service: str) -> tuple[list[str], bool, float]:
        pred_set = self.predict_set(probs)
        covered = true_service in pred_set
        self._pending_errors.append(0.0 if covered else 1.0)
        if len(self._pending_errors) > self.feedback_delay:
            resolved_err = self._pending_errors.popleft()
            next_alpha = self.alpha_t + self.gamma * (self.alpha - resolved_err)
            if self.ensure_nonempty:
                next_alpha = min(next_alpha, 1.0 + self.gamma * self.alpha)
            self.alpha_t = float(next_alpha)
        return pred_set, covered, self.alpha_t
