"""Phase VIII — Redesigned Exploratory VRPI with Disaggregated Evidence, Exact MAP EM Bootstrap & Multi-Scheme Sensitivity."""

from __future__ import annotations
import numpy as np
import pandas as pd
from scipy import stats
from bayesian_consensus import fit_cct_em_exact_map


def compute_vrpi_reconstructed(
    df: pd.DataFrame,
    Y: np.ndarray,
    species_order: list[str],
    citations_count_map: dict[str, int],
    theta_map: dict[str, float],
    lit_df: pd.DataFrame,
    max_hosts_per_sp: int,
    n_informants: int,
    n_boot: int = 1000,
    seed: int = 42,
) -> tuple[pd.DataFrame, dict]:
    lit_lk = lit_df.set_index("Species").to_dict(orient="index")
    max_theta = max(theta_map.values())

    rows = []
    for sp in species_order:
        sgrp = df[df["species"] == sp]
        c_val = theta_map[sp] / max_theta
        obs = sgrp["obs_clean"].dropna()
        n_death = int((obs == "Death").sum())
        n_obs = int(len(obs))
        l_val = n_death / n_obs if n_obs > 0 else 0.0

        toxs = sgrp["toxidrome"].dropna()
        n_sym = int(len(toxs))
        spec_toxs = toxs[toxs != "Unspecified"]
        if len(spec_toxs) > 0:
            vc = spec_toxs.value_counts()
            dom_tox, n_dom = str(vc.index[0]), int(vc.iloc[0])
            f_val = n_dom / n_sym
        else:
            dom_tox, n_dom, f_val = "Unspecified (F=0)", 0, 0.0

        h_cnt = int(sgrp["host"].dropna().nunique())
        h_val = h_cnt / max_hosts_per_sp
        le = lit_lk[sp]
        k5 = float(le["K_5tier"])
        k_str = float(le["K_livestock_strict"])
        k_leg = float(le["K_legacy_3tier"])

        vrpi_5 = 0.30 * c_val + 0.25 * l_val + 0.20 * f_val + 0.15 * h_val + 0.10 * k5
        rows.append({
            "Species": sp,
            "Consensus_C": round(c_val, 4),
            "Fatal_Outcomes_n": n_death,
            "Outcome_Denom": n_obs,
            "Fatal_Outcome_Fraction_L": round(l_val, 4),
            "Dominant_Specified_Toxidrome": dom_tox,
            "Dom_Spec_n": n_dom,
            "Symptom_Denom": n_sym,
            "Specified_Fidelity_F": round(f_val, 4),
            "Host_Count": h_cnt,
            "Max_Host_Breadth": max_hosts_per_sp,
            "Host_Breadth_H": round(h_val, 4),
            "Evidence_Class": le["Evidence_Class"],
            "K_5tier": k5,
            "K_livestock_strict": k_str,
            "K_legacy_3tier": k_leg,
            "VRPI_5tier": round(vrpi_5, 4),
            "VRPI_strict": round(0.30 * c_val + 0.25 * l_val + 0.20 * f_val + 0.15 * h_val + 0.10 * k_str, 4),
            "VRPI_legacy": round(0.30 * c_val + 0.25 * l_val + 0.20 * f_val + 0.15 * h_val + 0.10 * k_leg, 4),
            "VRPI_equal": round(0.20 * (c_val + l_val + f_val + h_val + k5), 4),
            "VRPI_evidence_heavy": round(0.20 * c_val + 0.20 * l_val + 0.15 * f_val + 0.15 * h_val + 0.30 * k5, 4),
            "VRPI_survey_only": round(0.35 * c_val + 0.30 * l_val + 0.20 * f_val + 0.15 * h_val, 4),
        })
    vdf = pd.DataFrame(rows)

    # Informant-level 1,000-resample bootstrap using exact penalized MAP EM
    inf_records = {}
    for inf_id, grp in df.groupby("informant_id"):
        sp_dict = {}
        for sp, sgrp in grp.groupby("species"):
            sp_dict[sp] = (
                sgrp["obs_clean"].dropna().tolist(),
                sgrp["toxidrome"].dropna().tolist(),
                set(sgrp["host"].dropna().tolist()),
            )
        inf_records[int(inf_id)] = sp_dict

    n_sp = len(species_order)
    multi_mask = np.array([citations_count_map[sp] >= 2 for sp in species_order], dtype=bool)
    multi_idx = np.where(multi_mask)[0]
    k5_vec = np.array([float(lit_lk[sp]["K_5tier"]) for sp in species_order])

    rng = np.random.default_rng(seed)
    boot_r41 = np.zeros((n_boot, n_sp))
    boot_rmc = np.full((n_boot, n_sp), np.nan)
    boot_scores = np.zeros((n_boot, n_sp))

    for b in range(n_boot):
        idx_inf = rng.integers(0, n_informants, size=n_informants)
        _, t_b, _ = fit_cct_em_exact_map(Y[idx_inf, :], n_iter=20, tol=1e-5)
        c_b = t_b / (t_b.max() if t_b.max() > 0 else 1.0)

        d_cnt = {sp: 0 for sp in species_order}
        o_cnt = {sp: 0 for sp in species_order}
        ts_cnt = {sp: {} for sp in species_order}
        tt_cnt = {sp: 0 for sp in species_order}
        h_sets = {sp: set() for sp in species_order}
        for r_i in idx_inf:
            iid = int(r_i) + 1
            for sp, (os_, ts_, hs_) in inf_records[iid].items():
                o_cnt[sp] += len(os_)
                d_cnt[sp] += sum(1 for o in os_ if o == "Death")
                tt_cnt[sp] += len(ts_)
                for t in ts_:
                    if t != "Unspecified":
                        ts_cnt[sp][t] = ts_cnt[sp].get(t, 0) + 1
                h_sets[sp].update(hs_)

        sc = np.zeros(n_sp)
        for j, sp in enumerate(species_order):
            lb = d_cnt[sp] / o_cnt[sp] if o_cnt[sp] > 0 else 0.0
            fb = (max(ts_cnt[sp].values()) / tt_cnt[sp]) if (tt_cnt[sp] > 0 and ts_cnt[sp]) else 0.0
            hb = len(h_sets[sp]) / max_hosts_per_sp
            sc[j] = 0.30 * c_b[j] + 0.25 * lb + 0.20 * fb + 0.15 * hb + 0.10 * k5_vec[j]
        boot_scores[b] = sc

        ord41 = np.argsort(-sc)
        r41 = np.empty(n_sp)
        r41[ord41] = np.arange(1, n_sp + 1)
        boot_r41[b] = r41

        ordm = np.argsort(-sc[multi_idx])
        rm = np.empty(len(multi_idx))
        rm[ordm] = np.arange(1, len(multi_idx) + 1)
        boot_rmc[b, multi_idx] = rm

    vdf["VRPI_5tier_Boot_Lo"] = np.percentile(boot_scores, 2.5, axis=0).round(4)
    vdf["VRPI_5tier_Boot_Hi"] = np.percentile(boot_scores, 97.5, axis=0).round(4)
    vdf["Boot_Rank_All41_Lo"] = np.percentile(boot_r41, 2.5, axis=0).round().astype(int)
    vdf["Boot_Rank_All41_Hi"] = np.percentile(boot_r41, 97.5, axis=0).round().astype(int)
    vdf["Boot_Rank_MultiCit_Lo"] = [int(np.round(np.percentile(boot_rmc[:, j], 2.5))) if multi_mask[j] else np.nan for j in range(n_sp)]
    vdf["Boot_Rank_MultiCit_Hi"] = [int(np.round(np.percentile(boot_rmc[:, j], 97.5))) if multi_mask[j] else np.nan for j in range(n_sp)]

    # Multi-scheme sensitivity summary across the 22 multi-citation species
    mc = vdf[multi_mask].copy()
    base = mc["VRPI_5tier"].values
    sens = {}
    for col in ["VRPI_5tier", "VRPI_strict", "VRPI_legacy", "VRPI_equal", "VRPI_evidence_heavy", "VRPI_survey_only"]:
        rho = float(stats.spearmanr(base, mc[col].values)[0])
        top5 = mc.sort_values(col, ascending=False)["Species"].head(5).tolist()
        sens[col] = {"spearman_rho_vs_5tier": round(rho, 4), "top5": top5}
    return vdf, sens
