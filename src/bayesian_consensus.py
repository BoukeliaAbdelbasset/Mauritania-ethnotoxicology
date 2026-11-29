"""Phase III — Audited Bayesian Consensus Models, Identifiability Checks, PPC, and Exact EM-MAP."""

from __future__ import annotations
import numpy as np
from scipy import stats
from scipy.special import expit


def compute_rhat(chains: np.ndarray) -> np.ndarray:
    n_ch, n_dr, _ = chains.shape
    c_means = chains.mean(axis=1)
    c_vars = chains.var(axis=1, ddof=1)
    W = c_vars.mean(axis=0)
    B = n_dr * c_means.var(axis=0, ddof=1)
    var_hat = ((n_dr - 1.0) / n_dr) * W + (1.0 / n_dr) * B
    return np.sqrt(np.where(W > 0, var_hat / W, 1.0))


def compute_ess_bulk(chains: np.ndarray) -> np.ndarray:
    """Multi-chain Effective Sample Size using Geyer's initial positive sequence via FFT."""
    n_ch, n_dr, n_p = chains.shape
    ess_out = np.zeros(n_p)
    n_fft = 1 << (2 * n_dr - 1).bit_length()
    for k in range(n_p):
        x = chains[:, :, k]
        xc = x - x.mean(axis=1, keepdims=True)
        W = x.var(axis=1, ddof=1).mean()
        B = n_dr * x.mean(axis=1).var(ddof=1)
        var_hat = ((n_dr - 1.0) / n_dr) * W + (1.0 / n_dr) * B
        if var_hat <= 1e-15:
            ess_out[k] = n_ch * n_dr
            continue
        ac_sum = np.zeros(n_dr)
        for ch in range(n_ch):
            f = np.fft.rfft(xc[ch], n=n_fft)
            ac_sum += np.fft.irfft(f * np.conjugate(f), n=n_fft)[:n_dr] / n_dr
        rho = 1.0 - (W - ac_sum / n_ch) / var_hat
        rho[0] = 1.0
        tau = -1.0
        for t in range(0, n_dr - 1, 2):
            pair = rho[t] + rho[t + 1]
            if pair <= 0:
                break
            tau += 2.0 * pair
        ess_out[k] = (n_ch * n_dr) / max(tau, 1.0)
    return ess_out


def fit_cct_gibbs(
    Y: np.ndarray,
    alpha_c: float = 2.0,
    beta_c: float = 2.0,
    alpha_t: float = 1.0,
    beta_t: float = 2.0,
    c_low: float = 0.5,
    g_vec: np.ndarray | None = None,
    n_chains: int = 4,
    n_tune: int = 1000,
    n_draws: int = 2000,
    seed: int = 42,
) -> dict:
    """Exact data-augmented blocked Gibbs sampler for Y_ij ~ Bernoulli(c_i * theta_j + (1 - c_i) * g_i)."""
    rng = np.random.default_rng(seed)
    N, M = Y.shape
    g_arr = np.full((N, 1), float(Y.mean())) if g_vec is None else np.asarray(g_vec).reshape(N, 1)
    c_chains = np.zeros((n_chains, n_draws, N))
    t_chains = np.zeros((n_chains, n_draws, M))
    for ch in range(n_chains):
        c = rng.uniform(max(c_low + 0.05, 0.2), 0.88, size=N)
        t = np.clip(Y.mean(axis=0), 0.02, 0.98)
        for it in range(n_tune + n_draws):
            p_cons = c[:, None] * np.where(Y == 1, t[None, :], 1.0 - t[None, :])
            p_base = (1.0 - c[:, None]) * np.where(Y == 1, g_arr, 1.0 - g_arr)
            Z = (rng.random((N, M)) < (p_cons / (p_cons + p_base))).astype(int)
            t = rng.beta(alpha_t + np.sum(Z * Y, axis=0), beta_t + np.sum(Z * (1 - Y), axis=0))
            a_post = alpha_c + np.sum(Z, axis=1)
            b_post = beta_c + np.sum(1 - Z, axis=1)
            if c_low > 0.0:
                cdf_lo = stats.beta.cdf(c_low, a_post, b_post)
                u = np.clip(rng.uniform(cdf_lo, 1.0), 1e-12, 1.0 - 1e-12)
                c = np.clip(stats.beta.ppf(u, a_post, b_post), c_low, 1.0 - 1e-9)
            else:
                c = np.clip(rng.beta(a_post, b_post), 1e-9, 1.0 - 1e-9)
            if it >= n_tune:
                c_chains[ch, it - n_tune] = c
                t_chains[ch, it - n_tune] = t
    c_flat = c_chains.reshape(-1, N)
    t_flat = t_chains.reshape(-1, M)
    rhat_c, rhat_t = compute_rhat(c_chains), compute_rhat(t_chains)
    ess_c, ess_t = compute_ess_bulk(c_chains), compute_ess_bulk(t_chains)
    return {
        "c_chains": c_chains, "t_chains": t_chains,
        "c_mean": c_flat.mean(axis=0), "c_sd": c_flat.std(axis=0),
        "t_mean": t_flat.mean(axis=0), "t_sd": t_flat.std(axis=0),
        "t_lo": np.percentile(t_flat, 2.5, axis=0), "t_hi": np.percentile(t_flat, 97.5, axis=0),
        "rhat_c": rhat_c, "rhat_t": rhat_t, "max_rhat": float(max(rhat_c.max(), rhat_t.max())),
        "ess_c": ess_c, "ess_t": ess_t, "min_ess_c": float(ess_c.min()), "min_ess_t": float(ess_t.min()),
    }


def fit_cct_marginal_mh(
    Y: np.ndarray, alpha_c: float = 2.0, beta_c: float = 2.0, alpha_t: float = 1.0, beta_t: float = 2.0,
    c_low: float = 0.5, n_chains: int = 2, n_tune: int = 1500, n_draws: int = 2500, seed: int = 101
) -> dict:
    """Independent Marginalized Metropolis-within-Gibbs (no latent Z) to verify Gibbs target posterior exactness."""
    rng = np.random.default_rng(seed)
    N, M = Y.shape
    g0 = float(Y.mean())
    c_chains = np.zeros((n_chains, n_draws, N))
    t_chains = np.zeros((n_chains, n_draws, M))
    for ch in range(n_chains):
        c = rng.uniform(0.6, 0.85, size=N)
        t = np.clip(Y.mean(axis=0), 0.03, 0.97)
        for it in range(n_tune + n_draws):
            c_prop = c + rng.normal(0, 0.08, size=N)
            vc = (c_prop >= c_low) & (c_prop <= 1.0 - 1e-6)
            c_try = np.where(vc, c_prop, c)
            pc = np.clip(c[:, None] * t[None, :] + (1.0 - c[:, None]) * g0, 1e-12, 1 - 1e-12)
            pn = np.clip(c_try[:, None] * t[None, :] + (1.0 - c_try[:, None]) * g0, 1e-12, 1 - 1e-12)
            lc = np.sum(Y * np.log(pc) + (1 - Y) * np.log(1 - pc), axis=1) + (alpha_c - 1) * np.log(c) + (beta_c - 1) * np.log(1 - c)
            ln = np.sum(Y * np.log(pn) + (1 - Y) * np.log(1 - pn), axis=1) + (alpha_c - 1) * np.log(c_try) + (beta_c - 1) * np.log(1 - c_try)
            c = np.where(vc & (np.log(rng.random(N)) < (ln - lc)), c_try, c)

            t_prop = t + rng.normal(0, 0.06, size=M)
            vt = (t_prop > 1e-6) & (t_prop < 1.0 - 1e-6)
            t_try = np.where(vt, t_prop, t)
            pc = np.clip(c[:, None] * t[None, :] + (1.0 - c[:, None]) * g0, 1e-12, 1 - 1e-12)
            pn = np.clip(c[:, None] * t_try[None, :] + (1.0 - c[:, None]) * g0, 1e-12, 1 - 1e-12)
            lc = np.sum(Y * np.log(pc) + (1 - Y) * np.log(1 - pc), axis=0) + (alpha_t - 1) * np.log(t) + (beta_t - 1) * np.log(1 - t)
            ln = np.sum(Y * np.log(pn) + (1 - Y) * np.log(1 - pn), axis=0) + (alpha_t - 1) * np.log(t_try) + (beta_t - 1) * np.log(1 - t_try)
            t = np.where(vt & (np.log(rng.random(M)) < (ln - lc)), t_try, t)
            if it >= n_tune:
                c_chains[ch, it - n_tune] = c
                t_chains[ch, it - n_tune] = t
    return {
        "c_mean": c_chains.reshape(-1, N).mean(axis=0),
        "t_mean": t_chains.reshape(-1, M).mean(axis=0),
        "max_rhat": float(max(compute_rhat(c_chains).max(), compute_rhat(t_chains).max())),
    }


def fit_rasch_propensity(Y: np.ndarray, n_chains: int = 4, n_tune: int = 1000, n_draws: int = 2000, seed: int = 42) -> dict:
    """Hierarchical Logistic Free-List Propensity Model: logit(p_ij) = alpha_i + beta_j (sum-to-zero centered alpha)."""
    rng = np.random.default_rng(seed)
    N, M = Y.shape
    a_chains = np.zeros((n_chains, n_draws, N))
    b_chains = np.zeros((n_chains, n_draws, M))
    p_chains = np.zeros((n_chains, n_draws, M))
    for ch in range(n_chains):
        a = rng.normal(0, 0.3, size=N)
        b = np.log(np.clip(Y.mean(axis=0), 0.02, 0.98) / (1 - np.clip(Y.mean(axis=0), 0.02, 0.98)))
        for it in range(n_tune + n_draws):
            ap = a + rng.normal(0, 0.35, size=N)
            lpc, lpn = a[:, None] + b[None, :], ap[:, None] + b[None, :]
            lc = np.sum(Y * lpc - np.logaddexp(0, lpc), axis=1) - 0.5 * a ** 2
            ln = np.sum(Y * lpn - np.logaddexp(0, lpn), axis=1) - 0.5 * ap ** 2
            a = np.where(np.log(rng.random(N)) < (ln - lc), ap, a)
            sh = a.mean()
            a, b = a - sh, b + sh

            bp = b + rng.normal(0, 0.30, size=M)
            lpc, lpn = a[:, None] + b[None, :], a[:, None] + bp[None, :]
            lc = np.sum(Y * lpc - np.logaddexp(0, lpc), axis=0) - 0.5 * (b / 3.0) ** 2
            ln = np.sum(Y * lpn - np.logaddexp(0, lpn), axis=0) - 0.5 * (bp / 3.0) ** 2
            b = np.where(np.log(rng.random(M)) < (ln - lc), bp, b)
            if it >= n_tune:
                a_chains[ch, it - n_tune] = a
                b_chains[ch, it - n_tune] = b
                p_chains[ch, it - n_tune] = expit(b)
    p_flat = p_chains.reshape(-1, M)
    rhat_a, rhat_b = compute_rhat(a_chains), compute_rhat(b_chains)
    ess_a, ess_b = compute_ess_bulk(a_chains), compute_ess_bulk(b_chains)
    return {
        "a_chains": a_chains, "b_chains": b_chains,
        "a_mean": a_chains.reshape(-1, N).mean(axis=0),
        "b_mean": b_chains.reshape(-1, M).mean(axis=0),
        "p_mean": p_flat.mean(axis=0),
        "p_lo": np.percentile(p_flat, 2.5, axis=0),
        "p_hi": np.percentile(p_flat, 97.5, axis=0),
        "max_rhat": float(max(rhat_a.max(), rhat_b.max())),
        "min_ess_a": float(ess_a.min()), "min_ess_b": float(ess_b.min()),
    }


def fit_cct_em_exact_map(
    Y: np.ndarray, alpha_c: float = 2.0, beta_c: float = 2.0, alpha_t: float = 1.0, beta_t: float = 2.0,
    c_low: float = 0.5, n_iter: int = 80, tol: float = 1e-7
) -> tuple[np.ndarray, np.ndarray, list[float]]:
    """Exact Penalized EM maximizing log p(Y|c,theta) + log p(c) + log p(theta) with monotone convergence."""
    N, M = Y.shape
    g0 = max(float(Y.mean()), 1e-6)
    c = np.full(N, 0.72, dtype=float)
    t = np.clip(Y.mean(axis=0).astype(float), 0.01, 0.99)

    def log_post(cv, tv):
        p = np.clip(cv[:, None] * tv[None, :] + (1.0 - cv[:, None]) * g0, 1e-12, 1.0 - 1e-12)
        ll = np.sum(Y * np.log(p) + (1.0 - Y) * np.log(1.0 - p))
        lpc = np.sum((alpha_c - 1.0) * np.log(cv) + (beta_c - 1.0) * np.log(1.0 - cv))
        lpt = np.sum((alpha_t - 1.0) * np.log(np.clip(tv, 1e-12, 1.0)) + (beta_t - 1.0) * np.log(np.clip(1.0 - tv, 1e-12, 1.0)))
        return float(ll + lpc + lpt)

    trace = [log_post(c, t)]
    for _ in range(n_iter):
        pc = c[:, None] * np.where(Y == 1, t[None, :], 1.0 - t[None, :])
        pb = (1.0 - c[:, None]) * np.where(Y == 1, g0, 1.0 - g0)
        ez = pc / (pc + pb + 1e-15)
        t = np.clip(((alpha_t - 1.0) + np.sum(ez * Y, axis=0)) / ((alpha_t + beta_t - 2.0) + np.sum(ez, axis=0)), 1e-6, 1.0 - 1e-6)
        c = np.clip(((alpha_c - 1.0) + np.sum(ez, axis=1)) / ((alpha_c + beta_c - 2.0) + M), c_low, 1.0 - 1e-6)
        lp = log_post(c, t)
        trace.append(lp)
        if abs(trace[-1] - trace[-2]) < tol:
            break
    return c, t, trace


def posterior_predictive_checks(Y: np.ndarray, m1: dict, m4: dict, n_ppc: int = 500, seed: int = 42) -> dict:
    rng = np.random.default_rng(seed)
    N, M = Y.shape
    g0 = float(Y.mean())
    c_s, t_s = m1["c_chains"].reshape(-1, N), m1["t_chains"].reshape(-1, M)
    a_s, b_s = m4["a_chains"].reshape(-1, N), m4["b_chains"].reshape(-1, M)
    idx = rng.choice(len(c_s), size=n_ppc, replace=False)

    def summarize(reps):
        tot = np.array([r.sum() for r in reps])
        rsd = np.array([r.sum(axis=1).std(ddof=1) for r in reps])
        rmx = np.array([r.sum(axis=1).max() for r in reps])
        return {
            "total_mean": round(float(tot.mean()), 2),
            "total_95_lo": int(np.percentile(tot, 2.5)),
            "total_95_hi": int(np.percentile(tot, 97.5)),
            "total_ppp": round(float(np.mean(tot >= Y.sum())), 4),
            "listlen_sd_mean": round(float(rsd.mean()), 3),
            "listlen_sd_ppp": round(float(np.mean(rsd >= Y.sum(axis=1).std(ddof=1))), 4),
            "listlen_max_mean": round(float(rmx.mean()), 2),
            "listlen_max_ppp": round(float(np.mean(rmx >= Y.sum(axis=1).max())), 4),
        }

    reps_m1 = [(rng.random((N, M)) < (c_s[k][:, None] * t_s[k][None, :] + (1.0 - c_s[k][:, None]) * g0)).astype(int) for k in idx]
    reps_m4 = [(rng.random((N, M)) < expit(a_s[k][:, None] + b_s[k][None, :])).astype(int) for k in idx]
    return {
        "observed": {"total": int(Y.sum()), "listlen_sd": round(float(Y.sum(axis=1).std(ddof=1)), 3), "listlen_max": int(Y.sum(axis=1).max())},
        "M1_CCT": summarize(reps_m1),
        "M4_Rasch": summarize(reps_m4),
    }
