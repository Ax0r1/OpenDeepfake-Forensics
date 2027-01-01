"""One-class bona-fide member on the 439-d extra front end (audio).

Strengthening step 2027-01-01 (see
``benchmarks/strengthening_2027_01_01.json``): a second one-class
member, fitted on bona-fide train speech only, complementing the
shipped phys one-class member. Bona-fide-only scaler + PCA-32 +
diagonal GMM (k=4); the raw score is the negative mean
log-likelihood per dimension (higher = spoof-like), standardised in
fusion by leave-one-attack-out (LOAO) out-of-fold statistics exactly
like ``phys_oc_gmm``. It is a raw score, not a logit and not proof.

Selection was by train LOAO + dev only (36 one-class candidates over
six front ends); the shipped fusion weight is 0.10, the smallest
weight within 0.0005 LOAO AUC of the grid maximum and with the best
LOAO EER (robust shrinkage, not the argmax weight). Legacy
checkpoints without ``extra_oc`` keep working unchanged.
"""
from __future__ import annotations

import base64
import math

EXTRA_OC_DIM = 439
EXTRA_OC_PCA_DIM = 32
EXTRA_OC_K = 4
EXTRA_OC_WEIGHT = 0.10


def fit_extra_oc(x_bona, pca_dim=EXTRA_OC_PCA_DIM, k=EXTRA_OC_K):
    """Fit on bona-fide raw extra rows only; return checkpoint dict.

    Deterministic: GMM means initialise from PC1 quantiles of the
    bona-fide embeddings, then diagonal-covariance EM. No spoof row
    influences the scaler, PCA or GMM.
    """
    import numpy as np

    x_bona = np.asarray(x_bona, dtype=np.float64)
    if x_bona.ndim != 2 or x_bona.shape[1] != EXTRA_OC_DIM:
        raise ValueError(f"expected (n, {EXTRA_OC_DIM}) bona-fide rows")
    if len(x_bona) < 100:
        raise ValueError("too few bona-fide rows to fit extra one-class member")
    mu = x_bona.mean(0)
    sd = x_bona.std(0) + 1e-9
    z = np.clip((x_bona - mu) / sd, -6, 6)
    center = z.mean(0)
    _, _, vt = np.linalg.svd(z - center, full_matrices=False)
    comps = vt[:pca_dim]
    emb = (z - center) @ comps.T
    order = np.argsort(emb[:, 0])
    idx = (np.linspace(0, len(emb) - 1, k + 2)[1:-1].astype(int)
           if k > 1 else np.array([len(emb) // 2]))
    means = emb[order[idx]].copy()
    variances = np.tile(emb.var(0) + 0.05, (k, 1))
    weights = np.full(k, 1.0 / k)
    for _ in range(100):
        ll = (-0.5 * (((emb[:, None, :] - means[None]) ** 2)
                      / variances[None]
                      + np.log(variances)[None]).sum(2)
              + np.log(weights)[None])
        mx = ll.max(1, keepdims=True)
        resp = np.exp(ll - mx)
        resp /= resp.sum(1, keepdims=True)
        nk = resp.sum(0) + 1e-9
        weights = nk / len(emb)
        means = (resp.T @ emb) / nk[:, None]
        variances = np.maximum(
            (resp[:, :, None]
             * (emb[:, None, :] - means[None]) ** 2).sum(0) / nk[:, None],
            0.02)
    return {
        "kind": "bona-fide-only scaler + PCA32 + diagonal GMM k=4 on the "
                "439-d extra vector; score=-mean loglik/dim, "
                "higher = spoof-like",
        "extra_dim": EXTRA_OC_DIM,
        "pca_dim": int(pca_dim),
        "mu": [round(float(v), 6) for v in mu],
        "sd": [round(float(v), 6) for v in sd],
        "center": [round(float(v), 6) for v in center],
        "components_b64_f16": base64.b64encode(
            comps.astype("<f2").tobytes()).decode(),
        "components_shape": [int(pca_dim), EXTRA_OC_DIM],
        "gmm_means": [[round(float(v), 6) for v in row] for row in means],
        "gmm_vars": [[round(float(v), 6) for v in row] for row in variances],
        "gmm_weights": [round(float(v), 6) for v in weights],
    }


def valid_extra_oc(oc):
    """Structural validation mirroring the phys_oc checkpoint guard."""
    return (
        isinstance(oc, dict)
        and oc.get("pca_dim") == EXTRA_OC_PCA_DIM
        and oc.get("extra_dim") == EXTRA_OC_DIM
        and list(oc.get("components_shape") or [])
        == [EXTRA_OC_PCA_DIM, EXTRA_OC_DIM]
        and len(oc.get("mu") or []) == EXTRA_OC_DIM
        and len(oc.get("sd") or []) == EXTRA_OC_DIM
        and len(oc.get("center") or []) == EXTRA_OC_DIM
        and len(oc.get("gmm_means") or []) == EXTRA_OC_K
        and len(oc.get("gmm_vars") or []) == EXTRA_OC_K
        and len(oc.get("gmm_weights") or []) == EXTRA_OC_K
        and all(len(r) == EXTRA_OC_PCA_DIM for r in oc.get("gmm_means") or [])
        and all(len(r) == EXTRA_OC_PCA_DIM for r in oc.get("gmm_vars") or [])
        and bool(oc.get("components_b64_f16")))


def extra_oc_score(oc, extra):
    """Raw one-class score for one 439-d extra vector (higher = spoof-like)."""
    import numpy as np

    z = np.clip((np.asarray(extra, dtype=np.float64) - np.array(oc["mu"]))
                / np.array(oc["sd"]), -6, 6)
    z = z - np.array(oc["center"])
    comps = np.frombuffer(base64.b64decode(oc["components_b64_f16"]),
                          dtype="<f2").astype(np.float64).reshape(
                              oc["components_shape"])
    emb = comps @ z
    means = np.array(oc["gmm_means"], dtype=np.float64)
    variances = np.array(oc["gmm_vars"], dtype=np.float64)
    weights = np.array(oc["gmm_weights"], dtype=np.float64)
    diff = emb[None, :] - means
    log_comp = (np.log(weights + 1e-12)
                - 0.5 * (np.log(2 * np.pi * variances).sum(axis=1)
                         + (diff ** 2 / variances).sum(axis=1)))
    mx = float(log_comp.max())
    loglik = mx + math.log(float(np.exp(log_comp - mx).sum()))
    return float(-loglik / emb.shape[0])
