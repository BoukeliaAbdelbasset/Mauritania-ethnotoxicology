"""Phases IV–VII — Symptom Information Theory, Tripartite Label-Permutation + FDR, Nestedness & Empirical Risk-Collapse."""

from __future__ import annotations
import numpy as np
import pandas as pd
from sklearn.metrics import normalized_mutual_info_score
from statsmodels.stats.multitest import multipletests


def compute_symptom_info_tables(df: pd.DataFrame, n_total_species: int, min_reports: int = 4) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """Compute Shannon entropy H(s), within-sign concentration C_sign, flora-wide exclusivity S_flora, and excluded signs."""
    sym_df = df[df["symptom"].notna()].copy()
    vc = sym_df["symptom"].value_counts()
    inc_rows, exc_rows = [], []
    for sym, cnt in vc.items():
        sub = sym_df[sym_df["symptom"] == sym]
        p_vec = sub["species"].value_counts(normalize=True).values
        H = float(-np.sum(p_vec * np.log2(p_vec)))
        H = 0.0 if abs(H) < 1e-12 else H
        K_s = int(len(p_vec))
        c_sign = 1.0 if K_s == 1 else float(1.0 - H / np.log2(K_s))
        s_flora = float(1.0 - H / np.log2(n_total_species))
        rec = {
            "Clinical_Sign": sym, "Toxidrome": str(sub["toxidrome"].iloc[0]),
            "Reports_n": int(cnt), "Cited_Taxa_Ks": K_s,
            "Entropy_bits": round(H, 4),
            "Within_Sign_Concentration_Csign": round(c_sign, 4),
            "Flora_Wide_Exclusivity_Sflora": round(s_flora, 4),
        }
        if cnt >= min_reports:
            inc_rows.append(rec)
        else:
            exc_rows.append(rec)

    inc_df = pd.DataFrame(inc_rows).sort_values(["Within_Sign_Concentration_Csign", "Reports_n"], ascending=[False, False]).reset_index(drop=True)
    exc_df = pd.DataFrame(exc_rows).sort_values(["Reports_n", "Clinical_Sign"], ascending=[False, True]).reset_index(drop=True)

    sym_spec = sym_df[sym_df["toxidrome"] != "Unspecified"]
    nmi_audit = {
        "total_sign_records": int(len(sym_df)),
        "included_records_ge4": int(inc_df["Reports_n"].sum()),
        "excluded_records_lt4": int(exc_df["Reports_n"].sum()),
        "excluded_unique_signs": int(len(exc_df)),
        "nmi_geometric_all380": round(float(normalized_mutual_info_score(sym_df["toxidrome"], sym_df["species"], average_method="geometric")), 4),
        "nmi_arithmetic_all380": round(float(normalized_mutual_info_score(sym_df["toxidrome"], sym_df["species"], average_method="arithmetic")), 4),
        "nmi_geometric_specified341": round(float(normalized_mutual_info_score(sym_spec["toxidrome"], sym_spec["species"], average_method="geometric")), 4),
        "nmi_arithmetic_specified341": round(float(normalized_mutual_info_score(sym_spec["toxidrome"], sym_spec["species"], average_method="arithmetic")), 4),
    }
    return inc_df, exc_df, nmi_audit


def compute_icf_table(df: pd.DataFrame) -> pd.DataFrame:
    sym_df = df[df["symptom"].notna()].copy()
    rows = []
    for tox, grp in sym_df.groupby("toxidrome"):
        nur = int(len(grp))
        nt = int(grp["species"].nunique())
        icf = (nur - nt) / (nur - 1) if nur > 1 else np.nan
        rows.append({"Toxidrome": tox, "Reports_Nur": nur, "Taxa_Nt": nt, "ICF": round(float(icf), 4)})
    return pd.DataFrame(rows).sort_values("ICF", ascending=False).reset_index(drop=True)


def run_marginal_label_permutation_tripartite(
    tri_df: pd.DataFrame, col_o: str, col_h: str, col_t: str, n_perm: int = 5000, seed: int = 42
) -> pd.DataFrame:
    """Marginal-preserving label-permutation null model with empirical p-values & BH-FDR correction."""
    rng = np.random.default_rng(seed)
    obs_counts = tri_df.groupby([col_o, col_h, col_t]).size()
    o_arr, h_arr, t_arr = tri_df[col_o].values, tri_df[col_h].values, tri_df[col_t].values
    keys = list(obs_counts.index)
    perm_mat = {k: np.zeros(n_perm, dtype=int) for k in keys}
    for p in range(n_perm):
        op, tp = rng.permutation(o_arr), rng.permutation(t_arr)
        cd = {}
        for oo, hh, tt in zip(op, h_arr, tp):
            k = (oo, hh, tt)
            if k in perm_mat:
                cd[k] = cd.get(k, 0) + 1
        for k, v in cd.items():
            perm_mat[k][p] = v

    rows = []
    for k in keys:
        ov = int(obs_counts[k])
        arr = perm_mat[k]
        pm, ps = float(arr.mean()), float(arr.std(ddof=1))
        lo, hi = float(np.percentile(arr, 2.5)), float(np.percentile(arr, 97.5))
        zero_var = ps < 1e-12
        z = (ov - pm) / ps if not zero_var else np.nan
        p_hi = (np.sum(arr >= ov) + 1) / (n_perm + 1)
        p_lo = (np.sum(arr <= ov) + 1) / (n_perm + 1)
        p_two = min(1.0, 2.0 * min(p_hi, p_lo))
        rows.append({
            "Organ": k[0], "Host_Group": k[1], "Toxidrome": k[2],
            "Motif": f"{k[0]} → {k[1]} → {k[2]}",
            "Observed": ov, "Null_Mean": round(pm, 2), "Null_SD": round(ps, 2),
            "Null_95_Lo": round(lo, 1), "Null_95_Hi": round(hi, 1),
            "Enrichment_Ratio": round(ov / pm, 2) if pm > 0 else np.nan,
            "Z_score": round(z, 2) if not np.isnan(z) else np.nan,
            "P_emp_two_sided": round(p_two, 5),
            "Zero_Var_Null": zero_var,
        })
    res = pd.DataFrame(rows).sort_values(["Observed", "Z_score"], ascending=[False, False]).reset_index(drop=True)
    _, q_all, _, _ = multipletests(res["P_emp_two_sided"], method="fdr_bh")
    res["BH_FDR_q_all"] = np.round(q_all, 5)
    mask5 = res["Observed"] >= 5
    res["BH_FDR_q_ge5"] = np.nan
    if mask5.any():
        _, q5, _, _ = multipletests(res.loc[mask5, "P_emp_two_sided"], method="fdr_bh")
        res.loc[mask5, "BH_FDR_q_ge5"] = np.round(q5, 5)
    return res


def compute_nodf(M: np.ndarray, strict_almeida_neto: bool = False) -> float:
    M = np.asarray(M, dtype=int)
    M = M[np.argsort(-M.sum(axis=1)), :][:, np.argsort(-M.sum(axis=0))]
    nr, nc = M.shape
    rs, cs = M.sum(axis=1), M.sum(axis=0)
    ov, valid = 0.0, 0
    for i in range(nr):
        for j in range(i + 1, nr):
            if rs[i] > rs[j] and rs[j] > 0:
                ov += (np.sum((M[i] == 1) & (M[j] == 1)) / rs[j]) * 100.0
                valid += 1
    for i in range(nc):
        for j in range(i + 1, nc):
            if cs[i] > cs[j] and cs[j] > 0:
                ov += (np.sum((M[:, i] == 1) & (M[:, j] == 1)) / cs[j]) * 100.0
                valid += 1
    denom = (nr * (nr - 1) / 2.0 + nc * (nc - 1) / 2.0) if strict_almeida_neto else valid
    return float(ov / denom) if denom > 0 else 0.0


def evaluate_nestedness_bascompte(M: np.ndarray, n_perm: int = 1000, seed: int = 42) -> dict:
    """Bascompte et al. (2003) Null Model 2: P_ij = 0.5 * (k_i/C + d_j/R)."""
    M = np.asarray(M, dtype=int)
    nr, nc = M.shape
    rs, cs = M.sum(axis=1), M.sum(axis=0)
    row_tied = sum(1 for i in range(nr) for j in range(i + 1, nr) if rs[i] == rs[j])
    col_tied = sum(1 for i in range(nc) for j in range(i + 1, nc) if cs[i] == cs[j])
    P = 0.5 * (rs[:, None] / nc + cs[None, :] / nr)
    rng = np.random.default_rng(seed)
    nt_null, st_null = np.zeros(n_perm), np.zeros(n_perm)
    for p in range(n_perm):
        Mr = (rng.random((nr, nc)) < P).astype(int)
        nt_null[p] = compute_nodf(Mr, strict_almeida_neto=False)
        st_null[p] = compute_nodf(Mr, strict_almeida_neto=True)

    obs_nt = compute_nodf(M, strict_almeida_neto=False)
    obs_st = compute_nodf(M, strict_almeida_neto=True)

    def pack(obs_v, arr):
        return {
            "observed": round(obs_v, 2),
            "null_mean": round(float(arr.mean()), 2),
            "null_sd": round(float(arr.std(ddof=1)), 2),
            "null_95_lo": round(float(np.percentile(arr, 2.5)), 2),
            "null_95_hi": round(float(np.percentile(arr, 97.5)), 2),
            "z_score": round(float((obs_v - arr.mean()) / arr.std(ddof=1)), 2),
            "p_emp_one_sided": round(float((np.sum(arr >= obs_v) + 1) / (n_perm + 1)), 4),
        }

    return {
        "n_species": nr, "n_hosts": nc, "n_links": int(M.sum()),
        "row_pairs_total": nr * (nr - 1) // 2, "row_pairs_tied": row_tied,
        "col_pairs_total": nc * (nc - 1) // 2, "col_pairs_tied": col_tied,
        "nontied_nodf": pack(obs_nt, nt_null),
        "strict_almeida_neto_nodf": pack(obs_st, st_null),
    }


def simulate_risk_collapse_empirical(mat_bin: pd.DataFrame, n_perm: int = 2000, seed: int = 42) -> dict:
    """Empirical generalist-first vs 2,000 random-removal permutations with 95% envelope."""
    degrees = mat_bin.sum(axis=1).values
    tot_links = int(degrees.sum())
    x_frac = np.linspace(0.0, 1.0, len(degrees) + 1)
    deg_desc = np.sort(degrees)[::-1]
    rem_targeted = (tot_links - np.concatenate([[0], np.cumsum(deg_desc)])) / tot_links
    auc_targeted = float(np.trapz(rem_targeted, x_frac))

    rng = np.random.default_rng(seed)
    rand_curves = np.zeros((n_perm, len(degrees) + 1))
    rand_aucs = np.zeros(n_perm)
    for k in range(n_perm):
        dp = rng.permutation(degrees)
        rc = (tot_links - np.concatenate([[0], np.cumsum(dp)])) / tot_links
        rand_curves[k] = rc
        rand_aucs[k] = float(np.trapz(rc, x_frac))

    return {
        "x_frac": x_frac,
        "rem_targeted": rem_targeted,
        "rem_rand_mean": rand_curves.mean(axis=0),
        "rem_rand_lo": np.percentile(rand_curves, 2.5, axis=0),
        "rem_rand_hi": np.percentile(rand_curves, 97.5, axis=0),
        "auc_targeted": round(auc_targeted, 4),
        "auc_rand_mean": round(float(rand_aucs.mean()), 4),
        "auc_rand_sd": round(float(rand_aucs.std(ddof=1)), 4),
        "auc_rand_95_lo": round(float(np.percentile(rand_aucs, 2.5)), 4),
        "auc_rand_95_hi": round(float(np.percentile(rand_aucs, 97.5)), 4),
        "auc_diff": round(float(auc_targeted - rand_aucs.mean()), 4),
        "p_emp_one_sided": round(float((np.sum(rand_aucs <= auc_targeted) + 1) / (n_perm + 1)), 5),
        "theoretical_expected_random_auc": 0.5000,
        "n_perm": n_perm,
    }
