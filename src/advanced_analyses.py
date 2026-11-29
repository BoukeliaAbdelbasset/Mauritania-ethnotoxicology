"""Extended Geospatial, Ecological, Network, and Multivariate Clinical Analyses (Modules A–G2).

Reproduces key extended metrics directly from Base_MB_2023_ang.xlsx and
literature_evidence_redesigned.csv using deterministic random seed 42 (pure NumPy/SciPy/pandas).
"""

from __future__ import annotations
import json
import os
import sys
import numpy as np
import pandas as pd
from scipy import stats
from scipy.special import gammaln
from scipy.spatial.distance import pdist, squareform

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from data_audit import load_audited_survey


def compute_rarefaction_chao2(Y_mat: np.ndarray, label: str) -> dict:
    """Compute S_obs, Q1, Q2, Chao2, Jack1, and Chao-Jost (2012) sample coverage."""
    T, S = Y_mat.shape
    inc = Y_mat.sum(axis=0)
    S_obs = int((inc > 0).sum())
    Q1 = int((inc == 1).sum())
    Q2 = int((inc == 2).sum())
    U = int(inc.sum())
    if Q2 > 0:
        chao2_use = S_obs + ((T - 1) / T) * (Q1 ** 2 / (2.0 * Q2))
    else:
        chao2_use = S_obs + ((T - 1) / T) * (Q1 * (Q1 - 1) / 2.0) if Q1 > 0 else float(S_obs)
    jack1 = S_obs + Q1 * ((T - 1) / T)
    if U > 0:
        denom = (T - 1) * Q1 + 2 * Q2
        c_hat = 1.0 - (Q1 / U) * (((T - 1) * Q1) / denom if denom > 0 else 0.0)
    else:
        c_hat = 0.0
    return {
        "Stratum": label,
        "n_herders": int(T),
        "total_citations": int(U),
        "S_obs": S_obs,
        "Q1_uniques": Q1,
        "Q2_duplicates": Q2,
        "Chao2": round(float(chao2_use), 2),
        "Jack1": round(float(jack1), 2),
        "Sample_Coverage_ChaoJost_pct": round(float(c_hat * 100.0), 2),
    }


def compute_baselga_beta(set_a: set, set_b: set) -> dict:
    """Baselga (2010) pairwise Sorensen beta-diversity partitioning."""
    a = len(set_a & set_b)
    b = len(set_a - set_b)
    c = len(set_b - set_a)
    beta_sor = (b + c) / (2 * a + b + c) if (2 * a + b + c) > 0 else 0.0
    beta_sim = min(b, c) / (a + min(b, c)) if (a + min(b, c)) > 0 else 0.0
    beta_sne = beta_sor - beta_sim
    return {
        "Shared_a": a,
        "Only_R1_b": b,
        "Only_R2_c": c,
        "BetaSOR": round(beta_sor, 4),
        "BetaSIM": round(beta_sim, 4),
        "BetaSNE": round(beta_sne, 4),
        "Turnover_Share_pct": round(100.0 * beta_sim / beta_sor, 2) if beta_sor > 0 else 0.0,
    }


def run_permanova(dist_mat: np.ndarray, groups: np.ndarray, n_perm: int = 1000, seed: int = 42) -> dict:
    """One-way PERMANOVA (Anderson, 2001) on a symmetric dissimilarity matrix."""
    rng = np.random.default_rng(seed)
    N = len(groups)
    D2 = dist_mat ** 2
    SS_T = D2.sum() / (2.0 * N)
    uniq = np.unique(groups)
    g_cnt = len(uniq)

    def calc_F(g_arr):
        SS_W = 0.0
        for g in uniq:
            idx = np.where(g_arr == g)[0]
            SS_W += D2[np.ix_(idx, idx)].sum() / (2.0 * len(idx))
        SS_A = SS_T - SS_W
        F = (SS_A / (g_cnt - 1)) / (SS_W / (N - g_cnt))
        R2 = SS_A / SS_T
        return F, R2

    F_obs, R2_obs = calc_F(groups)
    ge_cnt = 1
    for _ in range(n_perm):
        F_p, _ = calc_F(rng.permutation(groups))
        if F_p >= F_obs - 1e-12:
            ge_cnt += 1
    return {
        "pseudo_F": round(float(F_obs), 4),
        "R2": round(float(R2_obs), 4),
        "p_perm": round(float(ge_cnt / (n_perm + 1)), 4),
        "n_perm": n_perm,
    }


def compute_poisson_glm_hc3(informants: pd.DataFrame, citations: pd.DataFrame) -> dict:
    """Exact IRLS Poisson GLM with HC3 sandwich robust standard errors (pure NumPy/SciPy)."""
    inf = informants.copy()
    sp_cnt = citations.groupby("informant_id")["species"].nunique()
    inf["n_species"] = inf["informant_id"].map(sp_cnt).fillna(0).astype(float)
    inf["Region_clean"] = inf["Region"].str.strip().replace({"Taganit": "Tagant"})
    inf["Age_10yr"] = inf["Age"].astype(float) / 10.0

    def map_edu(x):
        s = str(x).strip().lower()
        if "koran" in s or "coran" in s:
            return "Koranic"
        if "illit" in s or "analph" in s:
            return "Illiterate"
        return "Formal"

    inf["Edu_group"] = inf["Education level"].apply(map_edu)
    inf["Gender_clean"] = inf["Gender"].str.strip()
    inf["Ethnic_clean"] = inf["Ethnic group"].str.strip()

    y = inf["n_species"].values
    X_df = pd.DataFrame({
        "Intercept": 1.0,
        "Age_10yr": inf["Age_10yr"].values,
        "Gender_Woman": (inf["Gender_clean"] == "Woman").astype(float).values,
        "Edu_Formal": (inf["Edu_group"] == "Formal").astype(float).values,
        "Edu_Illiterate": (inf["Edu_group"] == "Illiterate").astype(float).values,
        "Region_Brakna": (inf["Region_clean"] == "Brakna").astype(float).values,
        "Region_Trarza": (inf["Region_clean"] == "Trarza").astype(float).values,
        "Ethnic_MaureNoir_Peulh": (inf["Ethnic_clean"] != "Maure blanc").astype(float).values,
    })
    X = X_df.values
    n, p = X.shape
    beta = np.zeros(p)
    beta[0] = np.log(y.mean())
    for _ in range(50):
        eta = X @ beta
        mu = np.exp(eta)
        W = np.diag(mu)
        H = X.T @ W @ X
        grad = X.T @ (y - mu)
        step = np.linalg.solve(H, grad)
        beta += step
        if np.max(np.abs(step)) < 1e-10:
            break

    mu = np.exp(X @ beta)
    W = np.diag(mu)
    H_inv = np.linalg.inv(X.T @ W @ X)
    # Hat matrix diagonals for HC3
    h_diag = np.sum((X @ H_inv) * (X * mu[:, None]), axis=1)
    resid = (y - mu) / np.maximum(1.0 - h_diag, 1e-8)
    meat = X.T @ np.diag(resid ** 2) @ X
    cov_hc3 = H_inv @ meat @ H_inv
    se_hc3 = np.sqrt(np.diag(cov_hc3))
    z_vals = beta / se_hc3
    p_vals = 2.0 * (1.0 - stats.norm.cdf(np.abs(z_vals)))
    pearson_chi2 = float(np.sum(((y - mu) ** 2) / mu))
    pearson_disp = pearson_chi2 / (n - p)
    ll = float(np.sum(y * np.log(mu) - mu - gammaln(y + 1.0)))
    aic = 2 * p - 2 * ll

    terms = {}
    for i, col in enumerate(X_df.columns):
        terms[col] = {
            "IRR": round(float(np.exp(beta[i])), 4),
            "CI_lo": round(float(np.exp(beta[i] - 1.96 * se_hc3[i])), 4),
            "CI_hi": round(float(np.exp(beta[i] + 1.96 * se_hc3[i])), 4),
            "p_HC3": round(float(p_vals[i]), 4),
        }
    return {
        "AIC": round(float(aic), 2),
        "pearson_chi2_df": round(float(pearson_disp), 4),
        "terms": terms,
    }


def compute_bluthgen_H2(mat: np.ndarray) -> float:
    """Quantitative complementary specialization H2' (Bluthgen et al., 2006)."""
    total = mat.sum()
    if total <= 0:
        return 0.0
    P = mat / total
    p_nz = P[P > 0]
    H2 = -float(np.sum(p_nz * np.log(p_nz)))
    row_m = P.sum(axis=1, keepdims=True)
    col_m = P.sum(axis=0, keepdims=True)
    E = row_m @ col_m
    e_nz = E[E > 0]
    H2_max = -float(np.sum(e_nz * np.log(e_nz)))
    r_rem = mat.sum(axis=1).astype(float).copy()
    c_rem = mat.sum(axis=0).astype(float).copy()
    M_min = np.zeros_like(mat, dtype=float)
    for i in np.argsort(-r_rem):
        for j in np.argsort(-c_rem):
            alloc = min(r_rem[i], c_rem[j])
            if alloc > 0:
                M_min[i, j] = alloc
                r_rem[i] -= alloc
                c_rem[j] -= alloc
    P_min = M_min / total
    pm_nz = P_min[P_min > 0]
    H2_min = -float(np.sum(pm_nz * np.log(pm_nz)))
    if H2_max <= H2_min:
        return 0.0
    return float(np.clip((H2_max - H2) / (H2_max - H2_min), 0.0, 1.0))


def compute_surveillance_quadrants(master_df: pd.DataFrame) -> dict:
    """Partition all 41 species into the 4 operational surveillance tracks (theta=0.08, K=0.70)."""
    def assign_q(row):
        hi_s = row["Bayesian_Salience_M1"] >= 0.08
        hi_k = row["K_5tier"] >= 0.70
        if hi_s and hi_k:
            return "Q1: Immediate Veterinary Action"
        if hi_s and not hi_k:
            return "Q2: Urgent Phytochemical & Field Research"
        if not hi_s and hi_k:
            return "Q4: Known Hazards Rarely Cited Locally"
        return "Q3: Low-Frequency Watchlist"

    dfq = master_df.copy()
    dfq["Quadrant"] = dfq.apply(assign_q, axis=1)
    tot_cit = int(dfq["Citations_n"].sum())
    summary = {}
    for q, grp in dfq.groupby("Quadrant"):
        summary[q] = {
            "species_n": int(len(grp)),
            "citations_n": int(grp["Citations_n"].sum()),
            "citations_pct": round(100.0 * grp["Citations_n"].sum() / tot_cit, 2),
            "mean_vrpi": round(float(grp["VRPI_5tier"].mean()), 3),
        }
    return summary


def run_advanced_verification(raw_xlsx: str, master_table_csv: str, out_json: str) -> dict:
    """Run core reproducibility checks across Extended Modules B–G2."""
    df, informants, citations = load_audited_survey(raw_xlsx)
    master_df = pd.read_csv(master_table_csv)
    species_order = citations["species"].value_counts().index.tolist()
    n_inf = len(informants)
    Y_df = (pd.crosstab(citations["informant_id"], citations["species"]) > 0).astype(int).reindex(
        index=range(1, n_inf + 1), columns=species_order, fill_value=0
    )
    reg_map = informants.set_index("informant_id")["Region"].str.strip().replace({"Taganit": "Tagant"})

    rarefaction = [compute_rarefaction_chao2(Y_df.values, "All Regions (Pooled)")]
    for reg in ["Tagant", "Brakna", "Trarza"]:
        ids = reg_map[reg_map == reg].index
        rarefaction.append(compute_rarefaction_chao2(Y_df.loc[ids].values, reg))

    reg_sets = {
        reg: set(citations[citations["informant_id"].isin(reg_map[reg_map == reg].index)]["species"])
        for reg in ["Tagant", "Brakna", "Trarza"]
    }
    baselga = {
        "Tagant_vs_Brakna": compute_baselga_beta(reg_sets["Tagant"], reg_sets["Brakna"]),
        "Brakna_vs_Trarza": compute_baselga_beta(reg_sets["Brakna"], reg_sets["Trarza"]),
        "Tagant_vs_Trarza": compute_baselga_beta(reg_sets["Tagant"], reg_sets["Trarza"]),
    }

    dist_sor = squareform(pdist(Y_df.values, metric="dice"))
    perm_sor = run_permanova(dist_sor, reg_map.reindex(Y_df.index).values, n_perm=1000, seed=42)
    glm_res = compute_poisson_glm_hc3(informants, citations)

    ph_mat = pd.crosstab(df.loc[df["host"].notna(), "species"], df.loc[df["host"].notna(), "host"]).values
    pt_mat = pd.crosstab(df.loc[df["toxidrome"].notna(), "species"], df.loc[df["toxidrome"].notna(), "toxidrome"]).values
    po_mat = pd.crosstab(df.loc[df["organ"].notna(), "species"], df.loc[df["organ"].notna(), "organ"]).values

    quads = compute_surveillance_quadrants(master_df)

    res = {
        "seed": 42,
        "rarefaction": rarefaction,
        "baselga_beta": baselga,
        "permanova_sorensen_1000": perm_sor,
        "poisson_glm_hc3": glm_res,
        "bipartite_H2_prime": {
            "Plant_x_Host": round(compute_bluthgen_H2(ph_mat), 4),
            "Plant_x_Toxidrome": round(compute_bluthgen_H2(pt_mat), 4),
            "Plant_x_Organ": round(compute_bluthgen_H2(po_mat), 4),
        },
        "surveillance_quadrants": quads,
    }
    os.makedirs(os.path.dirname(out_json), exist_ok=True)
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(res, f, indent=2)
    return res


if __name__ == "__main__":
    repo_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    out = run_advanced_verification(
        raw_xlsx=os.path.join(repo_root, "data", "Base_MB_2023_ang.xlsx"),
        master_table_csv=os.path.join(repo_root, "tables", "Table1_and_S1_Master_All_41_Species.csv"),
        out_json=os.path.join(repo_root, "outputs", "extended", "extended_repro_verification.json"),
    )
    print("Extended analyses verified:", json.dumps(out["bipartite_H2_prime"]), "| Quadrants:", len(out["surveillance_quadrants"]))
