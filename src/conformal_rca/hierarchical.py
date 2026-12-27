"""Modality-stratified Mondrian CP and Hierarchical Service x Fault-Mechanism CRC."""

from __future__ import annotations

import math
from collections import deque
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field

import numpy as np

from .conformal import (
    conformal_quantile,
    lac_nonconformity,
    lac_predict_set,
    raps_nonconformity,
    raps_predict_set,
)
from .multimodal import FAULT_FAMILIES


@dataclass
class ModalityMondrianCalibrator:
    """Modality-stratified Split Conformal calibrator.

    Maintains separate calibration score distributions per observation modality
    mask m in {"M", "M+L", "M+T", "M+L+T"} to guarantee finite-sample conditional
    coverage P(Y in C(X) | M(X) = m) >= 1 - alpha.
    """

    alpha: float = 0.10
    method: str = "lac"
    k_reg: int = 2
    lambda_reg: float = 0.02
    strict_unseen: bool = True
    stratum_scores: dict[str, list[float]] = field(default_factory=dict)
    stratum_q_hats: dict[str, float] = field(default_factory=dict)
    global_q_hat: float = 1.0

    def fit(
        self,
        probs_list: Sequence[Mapping[str, float]],
        true_services: Sequence[str],
        modality_masks: Sequence[str],
    ) -> ModalityMondrianCalibrator:
        if not (len(probs_list) == len(true_services) == len(modality_masks)) or len(probs_list) == 0:
            raise ValueError("probs_list, true_services, and modality_masks must be non-empty and match.")

        method_norm = self.method.lower()
        grouped: dict[str, list[float]] = {}
        all_scores: list[float] = []

        for probs, y, mask in zip(probs_list, true_services, modality_masks, strict=True):
            if method_norm == "lac":
                sc = lac_nonconformity(probs, y)
            elif method_norm == "raps":
                sc = raps_nonconformity(probs, y, k_reg=self.k_reg, lambda_reg=self.lambda_reg, u=1.0)
            else:
                raise ValueError(f"Unsupported method {self.method!r}; expected 'lac' or 'raps'.")
            grouped.setdefault(str(mask), []).append(float(sc))
            all_scores.append(float(sc))

        self.stratum_scores = {m: sorted(vals) for m, vals in grouped.items()}
        self.stratum_q_hats = {
            m: conformal_quantile(vals, self.alpha) for m, vals in self.stratum_scores.items()
        }
        self.global_q_hat = conformal_quantile(all_scores, self.alpha)
        return self

    def threshold_for(self, modality_mask: str) -> float:
        if modality_mask in self.stratum_q_hats:
            return self.stratum_q_hats[modality_mask]
        return math.inf if self.strict_unseen else self.global_q_hat

    def predict_set(
        self,
        probs: Mapping[str, float],
        modality_mask: str,
        ensure_nonempty: bool = True,
    ) -> list[str]:
        q_hat = self.threshold_for(modality_mask)
        method_norm = self.method.lower()
        if method_norm == "lac":
            return lac_predict_set(probs, q_hat, ensure_nonempty=ensure_nonempty)
        if method_norm == "raps":
            return raps_predict_set(
                probs,
                q_hat,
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
            "strict_unseen": self.strict_unseen,
            "global_q_hat": None if math.isinf(self.global_q_hat) else self.global_q_hat,
            "stratum_q_hats": {m: (None if math.isinf(q) else q) for m, q in self.stratum_q_hats.items()},
            "stratum_counts": {m: len(v) for m, v in self.stratum_scores.items()},
            "stratum_scores": self.stratum_scores,
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, object]) -> ModalityMondrianCalibrator:
        raw_global = payload.get("global_q_hat")
        global_q = math.inf if raw_global is None else float(str(raw_global))
        raw_strata = payload.get("stratum_q_hats", {})
        stratum_q: dict[str, float] = {}
        if isinstance(raw_strata, Mapping):
            for k, v in raw_strata.items():
                stratum_q[str(k)] = math.inf if v is None else float(str(v))
        raw_scores = payload.get("stratum_scores", {})
        stratum_sc: dict[str, list[float]] = {}
        if isinstance(raw_scores, Mapping):
            for k, v in raw_scores.items():
                if isinstance(v, list):
                    stratum_sc[str(k)] = [float(x) for x in v]
        return cls(
            alpha=float(str(payload["alpha"])),
            method=str(payload.get("method", "lac")),
            k_reg=int(str(payload.get("k_reg", 2))),
            lambda_reg=float(str(payload.get("lambda_reg", 0.02))),
            strict_unseen=bool(payload.get("strict_unseen", True)),
            stratum_scores=stratum_sc,
            stratum_q_hats=stratum_q,
            global_q_hat=global_q,
        )


def compute_joint_probs(
    service_probs: Mapping[str, float],
    family_probs: Mapping[str, Mapping[str, float]],
    families: Sequence[str] = FAULT_FAMILIES,
) -> dict[tuple[str, str], float]:
    """Compute normalized joint probabilities p(s, c | X) = p(s | X) * p(c | X, s)."""
    joint: dict[tuple[str, str], float] = {}
    total = 0.0
    for svc, ps in service_probs.items():
        fp = family_probs.get(svc, {})
        uniform = 1.0 / max(len(families), 1)
        for fam in families:
            val = float(ps) * float(fp.get(fam, uniform))
            joint[(svc, fam)] = val
            total += val
    if total > 0.0:
        for k in joint:
            joint[k] /= total
    return joint


def hierarchical_predict_set(
    service_probs: Mapping[str, float],
    family_probs: Mapping[str, Mapping[str, float]],
    lam: float,
    ensure_nonempty: bool = True,
) -> tuple[list[str], list[tuple[str, str]]]:
    """Return (projected service set S_lam, joint (service, family) set H_lam)."""
    joint = compute_joint_probs(service_probs, family_probs)
    ordered = sorted(joint.items(), key=lambda kv: (-kv[1], kv[0][0], kv[0][1]))
    if lam >= 1.0 - 1e-12:
        h_set = [pair for pair, _ in ordered]
    else:
        h_set = [pair for pair, p in ordered if (1.0 - float(p)) <= lam + 1e-12]
        if not h_set and ensure_nonempty and ordered:
            h_set = [ordered[0][0]]

    # Parent-child projection consistency: S_lam = proj_S(H_lam)
    ordered_svcs = sorted(service_probs.items(), key=lambda kv: (-kv[1], kv[0]))
    svc_order = {s: idx for idx, (s, _) in enumerate(ordered_svcs)}
    s_set = sorted({s for s, _ in h_set}, key=lambda s: svc_order.get(s, 10**6))
    return s_set, h_set


def hierarchical_loss(
    service_set: Sequence[str] | set[str],
    joint_set: Sequence[tuple[str, str]] | set[tuple[str, str]],
    true_service: str,
    true_family: str,
    w_svc: float = 0.6,
    w_joint: float = 0.4,
) -> float:
    """Bounded monotone hierarchical loss in [0, 1]."""
    svc_miss = 0.0 if true_service in service_set else 1.0
    joint_miss = 0.0 if (true_service, true_family) in joint_set else 1.0
    return float(w_svc * svc_miss + w_joint * joint_miss)


@dataclass
class HierarchicalRiskCalibrator:
    """Conformal Risk Control on Service x Fault-Mechanism hierarchy."""

    alpha: float = 0.10
    w_svc: float = 0.6
    w_joint: float = 0.4
    lambda_hat: float = 1.0
    # Stores sorted (critical_lambda, delta_loss_at_lambda) or raw calibration critical thresholds
    svc_thresholds: list[float] = field(default_factory=list)
    joint_thresholds: list[float] = field(default_factory=list)

    def __post_init__(self) -> None:
        if not (0.0 < self.alpha < 1.0):
            raise ValueError("alpha must be in (0, 1).")
        if abs((self.w_svc + self.w_joint) - 1.0) > 1e-6 or self.w_svc < 0.0 or self.w_joint < 0.0:
            raise ValueError("w_svc and w_joint must be non-negative and sum to 1.")

    def fit(
        self,
        service_probs_list: Sequence[Mapping[str, float]],
        family_probs_list: Sequence[Mapping[str, Mapping[str, float]]],
        true_services: Sequence[str],
        true_families: Sequence[str],
    ) -> HierarchicalRiskCalibrator:
        n = len(service_probs_list)
        if not (n == len(family_probs_list) == len(true_services) == len(true_families)) or n == 0:
            raise ValueError("All calibration sequences must be non-empty and match in length.")

        svc_crit: list[float] = []
        joint_crit: list[float] = []
        for sp, fp, ys, yf in zip(
            service_probs_list, family_probs_list, true_services, true_families, strict=True
        ):
            joint = compute_joint_probs(sp, fp)
            # Match hierarchical_predict_set tie-breaking exactly: (-prob, service, family)
            ordered = sorted(joint.items(), key=lambda kv: (-kv[1], kv[0][0], kv[0][1]))
            top_pair = ordered[0][0]
            if top_pair == (ys, yf):
                j_lam = 0.0
                s_lam = 0.0
            else:
                j_lam = 1.0 - float(joint.get((ys, yf), 0.0))
                # ys enters S_lam as soon as ANY (ys, c) enters H_lam
                best_s_prob = max((float(joint.get((ys, fam), 0.0)) for fam in FAULT_FAMILIES), default=0.0)
                s_lam = 0.0 if top_pair[0] == ys else (1.0 - best_s_prob)
            svc_crit.append(float(np.clip(s_lam, 0.0, 1.0)))
            joint_crit.append(float(np.clip(j_lam, 0.0, 1.0)))

        self.svc_thresholds = svc_crit
        self.joint_thresholds = joint_crit
        self.lambda_hat = self.solve_lambda(self.alpha)
        return self

    def solve_lambda(self, target_alpha: float) -> float:
        """Find inf{lam in [0, 1] : (n/(n+1)) R_hat(lam) + 1/(n+1) <= target_alpha}."""
        n = len(self.svc_thresholds)
        if n == 0:
            return 1.0
        if target_alpha <= 1.0 / (n + 1):
            return 1.0
        if target_alpha >= 1.0:
            return 0.0

        svc_arr = np.asarray(self.svc_thresholds, dtype=float)
        joint_arr = np.asarray(self.joint_thresholds, dtype=float)
        candidates = np.unique(np.concatenate([svc_arr, joint_arr, np.array([0.0, 1.0])]))
        candidates.sort()

        for lam in candidates:
            r_hat = float(
                np.mean(self.w_svc * (svc_arr > lam + 1e-12) + self.w_joint * (joint_arr > lam + 1e-12))
            )
            bound = (n / (n + 1.0)) * r_hat + (1.0 / (n + 1.0))
            if bound <= target_alpha + 1e-12:
                return float(lam)
        return 1.0

    def predict(
        self,
        service_probs: Mapping[str, float],
        family_probs: Mapping[str, Mapping[str, float]],
        ensure_nonempty: bool = True,
    ) -> tuple[list[str], list[tuple[str, str]]]:
        return hierarchical_predict_set(
            service_probs,
            family_probs,
            lam=self.lambda_hat,
            ensure_nonempty=ensure_nonempty,
        )

    def to_dict(self) -> dict[str, object]:
        return {
            "alpha": self.alpha,
            "w_svc": self.w_svc,
            "w_joint": self.w_joint,
            "lambda_hat": self.lambda_hat,
            "n_calibration": len(self.svc_thresholds),
            "svc_thresholds": self.svc_thresholds,
            "joint_thresholds": self.joint_thresholds,
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, object]) -> HierarchicalRiskCalibrator:
        raw_svc = payload.get("svc_thresholds", [])
        raw_joint = payload.get("joint_thresholds", [])
        return cls(
            alpha=float(str(payload["alpha"])),
            w_svc=float(str(payload.get("w_svc", 0.6))),
            w_joint=float(str(payload.get("w_joint", 0.4))),
            lambda_hat=float(str(payload.get("lambda_hat", 1.0))),
            svc_thresholds=[float(x) for x in raw_svc] if isinstance(raw_svc, list) else [],
            joint_thresholds=[float(x) for x in raw_joint] if isinstance(raw_joint, list) else [],
        )


@dataclass
class OnlineHierarchicalACI:
    """Online Risk-Controlling ACI for Service x Fault-Mechanism hierarchy."""

    calibrator: HierarchicalRiskCalibrator
    alpha: float = 0.10
    gamma: float = 0.04
    feedback_delay: int = 0
    alpha_t: float = field(init=False)
    _pending_losses: deque[float] = field(init=False, repr=False)

    def __post_init__(self) -> None:
        if not (0.0 < self.alpha < 1.0):
            raise ValueError("alpha must be in (0, 1).")
        if self.gamma <= 0.0:
            raise ValueError("gamma must be > 0.")
        self.alpha_t = float(self.alpha)
        self._pending_losses = deque()

    def current_lambda(self) -> float:
        return self.calibrator.solve_lambda(self.alpha_t)

    def predict(
        self,
        service_probs: Mapping[str, float],
        family_probs: Mapping[str, Mapping[str, float]],
    ) -> tuple[list[str], list[tuple[str, str]]]:
        lam = self.current_lambda()
        return hierarchical_predict_set(service_probs, family_probs, lam=lam, ensure_nonempty=True)

    def step(
        self,
        service_probs: Mapping[str, float],
        family_probs: Mapping[str, Mapping[str, float]],
        true_service: str,
        true_family: str,
    ) -> tuple[list[str], list[tuple[str, str]], float, float]:
        s_set, h_set = self.predict(service_probs, family_probs)
        loss = hierarchical_loss(
            s_set,
            h_set,
            true_service,
            true_family,
            w_svc=self.calibrator.w_svc,
            w_joint=self.calibrator.w_joint,
        )
        self._pending_losses.append(loss)
        if len(self._pending_losses) > self.feedback_delay:
            resolved_loss = self._pending_losses.popleft()
            self.alpha_t = float(
                min(self.alpha_t + self.gamma * (self.alpha - resolved_loss), 1.0 + self.gamma * self.alpha)
            )
        return s_set, h_set, loss, self.alpha_t
