"""Master Reproducible Pipeline for Mauritanian Livestock Ethno-Toxicology (seed=42).

Runs both the core ethnobotanical/Bayesian/network/VRPI pipeline (Steps 1–7) and
the extended geospatial/ecological/multivariate verification module (Step 8).
"""

from __future__ import annotations
import json
import os
import sys
import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from data_audit import load_audited_survey, compute_fiv_table
from bayesian_consensus import (
    fit_cct_gibbs, fit_cct_marginal_mh, fit_rasch_propensity,
    fit_cct_em_exact_map, posterior_predictive_checks,
)
from network_and_info import (
    compute_symptom_info_tables, compute_icf_table,
    run_marginal_label_permutation_tripartite,
    evaluate_nestedness_bascompte, simulate_risk_collapse_empirical,
)
from vrpi_reconstructed import compute_vrpi_reconstructed
from generate_figures import generate_all_figures
from advanced_analyses import run_advanced_verification


def main():
    repo_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    raw_xlsx = os.path.join(repo_root, "data", "Base_MB_2023_ang.xlsx")
    lit_csv = os.path.join(repo_root, "data", "literature_evidence_redesigned.csv")
    out_core = os.path.join(repo_root, "outputs", "core")
    out_ext = os.path.join(repo_root, "outputs", "extended")
    fig_dir = os.path.join(repo_root, "figures", "main")
    tab_dir = os.path.join(repo_root, "tables")
    for d in (out_core, out_ext, fig_dir, tab_dir):
        os.makedirs(d, exist_ok=True)

    print("[1/8] Loading raw survey workbook & disaggregated 41-species literature database...")
    df, informants, citations = load_audited_survey(raw_xlsx)
    lit_df = pd.read_csv(lit_csv, encoding="utf-8")
    n_inf, n_cit = len(informants), len(citations)
    species_order = citations["species"].value_counts().index.tolist()
    n_sp = len(species_order)

    sp_per_inf = citations.groupby("informant_id")["species"].nunique()
    informants["n_species"] = informants["informant_id"].map(sp_per_inf).fillna(0).astype(int)
    r_age, p_age = stats.pearsonr(informants["Age"], informants["n_species"])
    rho_age, prho_age = stats.spearmanr(informants["Age"], informants["n_species"])

    fiv_21 = compute_fiv_table(citations, "family_21", n_inf)
    fiv_22 = compute_fiv_table(citations, "family_22", n_inf)
    fiv_21.to_csv(os.path.join(tab_dir, "Table2_FIV_21_APGIV_Families.csv"), index=False)
    fiv_22.to_csv(os.path.join(out_core, "Table2b_FIV_22_Traditional_Families.csv"), index=False)

    print("[2/8] Running Bayesian consensus suite (M1 Gibbs, M1 Marginal MH, M2–M5, Exact EM-MAP)...")
    Y_df = (pd.crosstab(citations["informant_id"], citations["species"]) > 0).astype(int).reindex(
        index=range(1, n_inf + 1), columns=species_order, fill_value=0
    )
    Y = Y_df.values
    raw_fc = Y.mean(axis=0)
    m1 = fit_cct_gibbs(Y, alpha_c=2, beta_c=2, alpha_t=1, beta_t=2, c_low=0.5, seed=42)
    m1_mh = fit_cct_marginal_mh(Y, alpha_c=2, beta_c=2, alpha_t=1, beta_t=2, c_low=0.5, seed=101)
    m2 = fit_cct_gibbs(Y, alpha_c=2, beta_c=2, alpha_t=1, beta_t=1, c_low=0.5, seed=42)
    m3 = fit_cct_gibbs(Y, alpha_c=2, beta_c=2, alpha_t=1, beta_t=2, c_low=0.0, seed=42)
    g_inf = np.clip((Y.sum(axis=1) + 0.5) / (n_sp + 1.0), 0.01, 0.99)
    m5 = fit_cct_gibbs(Y, alpha_c=2, beta_c=2, alpha_t=1, beta_t=2, c_low=0.5, g_vec=g_inf, seed=42)
    m4 = fit_rasch_propensity(Y, seed=42)
    c_em, t_em, lp_trace = fit_cct_em_exact_map(Y, n_iter=80, tol=1e-7)
    ppc = posterior_predictive_checks(Y, m1, m4, n_ppc=500, seed=42)

    bayes_comp = pd.DataFrame({
        "Species": species_order,
        "Citations_n": Y.sum(axis=0),
        "Raw_FC": np.round(raw_fc, 4),
        "M1_Salience": np.round(m1["t_mean"], 4),
        "M1_CrI_Lo": np.round(m1["t_lo"], 4),
        "M1_CrI_Hi": np.round(m1["t_hi"], 4),
        "M1_MarginalMH": np.round(m1_mh["t_mean"], 4),
        "M2_UniformPrior": np.round(m2["t_mean"], 4),
        "M3_UntruncatedC": np.round(m3["t_mean"], 4),
        "M4_Rasch_Prob": np.round(m4["p_mean"], 4),
        "M4_Rasch_Lo": np.round(m4["p_lo"], 4),
        "M4_Rasch_Hi": np.round(m4["p_hi"], 4),
        "M5_InfBaseline": np.round(m5["t_mean"], 4),
        "Exact_EM_MAP": np.round(t_em, 4),
    })
    bayes_comp.to_csv(os.path.join(out_core, "Bayesian_Model_Comparison_41Species.csv"), index=False)

    print("[3/8] Computing symptom information theory (380 = 357 + 23) & ICF...")
    sym_inc, sym_exc, nmi_audit = compute_symptom_info_tables(df, n_sp, min_reports=4)
    sym_inc.to_csv(os.path.join(tab_dir, "Table3_Symptom_Concentration_Exclusivity.csv"), index=False)
    sym_exc.to_csv(os.path.join(out_core, "Symptom_Signs_Excluded_Below4.csv"), index=False)
    icf_df = compute_icf_table(df)
    icf_df.to_csv(os.path.join(out_core, "Table_Toxidrome_ICF.csv"), index=False)

    print("[4/8] Running tripartite marginal-preserving label-permutation tests (5,000 perms + BH-FDR)...")
    tri_364_df = df.groupby("citation_id").agg(
        organ=("organ", "first"), host_foregut2=("host_foregut2", "first"), toxidrome=("toxidrome", "first")
    ).dropna()
    tri_364_res = run_marginal_label_permutation_tripartite(tri_364_df, "organ", "host_foregut2", "toxidrome", n_perm=5000, seed=42)
    tri_364_res.to_csv(os.path.join(out_core, "Tripartite_Motifs_Primary364_BH_FDR.csv"), index=False)

    df_ff = df.copy()
    df_ff["organ_ff"] = df_ff.groupby("citation_id")["organ"].ffill()
    df_ff["tox_ff"] = df_ff.groupby("citation_id")["toxidrome"].ffill()
    tri_393_df = df_ff.dropna(subset=["organ_ff", "host_foregut2", "tox_ff"])[
        ["citation_id", "organ_ff", "host_foregut2", "tox_ff"]
    ].drop_duplicates()
    tri_393_res = run_marginal_label_permutation_tripartite(tri_393_df, "organ_ff", "host_foregut2", "tox_ff", n_perm=5000, seed=42)
    tri_393_res.to_csv(os.path.join(out_core, "Tripartite_Motifs_Expanded393_BH_FDR.csv"), index=False)

    tri_bio3_df = df_ff.dropna(subset=["organ_ff", "host_bio3", "tox_ff"])[
        ["citation_id", "organ_ff", "host_bio3", "tox_ff"]
    ].drop_duplicates()
    tri_bio3_res = run_marginal_label_permutation_tripartite(tri_bio3_df, "organ_ff", "host_bio3", "tox_ff", n_perm=5000, seed=42)
    tri_bio3_res.to_csv(os.path.join(out_core, "Tripartite_Motifs_Bio3Class607_BH_FDR.csv"), index=False)

    print("[5/8] Evaluating 41x7 nestedness (Bascompte Null 2) & empirical 2,000-perm risk-collapse...")
    ph_df = df[df["host"].notna()].copy()
    mat_bin = (pd.crosstab(ph_df["species"], ph_df["host"]) > 0).astype(int).reindex(index=species_order, fill_value=0)
    nest = evaluate_nestedness_bascompte(mat_bin.values, n_perm=1000, seed=42)
    rc = simulate_risk_collapse_empirical(mat_bin, n_perm=2000, seed=42)

    print("[6/8] Computing redesigned exploratory VRPI (5-tier evidence, 1,000 EM-MAP bootstraps)...")
    theta_map = dict(zip(species_order, m1["t_mean"]))
    cit_cnt_map = citations["species"].value_counts().to_dict()
    vrpi_df, vrpi_sens = compute_vrpi_reconstructed(
        df=df, Y=Y, species_order=species_order, citations_count_map=cit_cnt_map,
        theta_map=theta_map, lit_df=lit_df, max_hosts_per_sp=int(mat_bin.sum(axis=1).max()),
        n_informants=n_inf, n_boot=1000, seed=42
    )

    meta_sp = (
        citations.groupby("species")
        .agg(
            Full_Scientific_Name_Raw=("sci_full", "first"),
            Family_APGIV=("family_21", "first"),
            Family_Traditional=("family_22", "first"),
            Vernacular_Names_Raw=("vern_raw", lambda x: ", ".join(sorted(set(x)))),
            Origin_Raw=("Origin", lambda x: ", ".join(sorted(set(x.dropna().astype(str).str.strip())))),
            Citations_n=("informant_id", "count"),
        )
        .reset_index()
        .rename(columns={"species": "Species"})
    )
    meta_sp["FC_pct"] = (meta_sp["Citations_n"] / n_inf * 100.0).round(2)
    meta_sp["Bayesian_Salience_M1"] = meta_sp["Species"].map(dict(zip(species_order, m1["t_mean"]))).round(4)
    meta_sp["Salience_M1_CrI_Lo"] = meta_sp["Species"].map(dict(zip(species_order, m1["t_lo"]))).round(4)
    meta_sp["Salience_M1_CrI_Hi"] = meta_sp["Species"].map(dict(zip(species_order, m1["t_hi"]))).round(4)
    meta_sp["Rasch_Prob_M4"] = meta_sp["Species"].map(dict(zip(species_order, m4["p_mean"]))).round(4)

    master_df = meta_sp.merge(vrpi_df, on="Species").merge(
        lit_df[["Species", "Audited_Reference", "Identified_Compounds", "Primary_vs_Review_Type"]], on="Species"
    ).sort_values(["Citations_n", "VRPI_5tier"], ascending=[False, False]).reset_index(drop=True)
    master_df.insert(0, "FC_Rank", np.arange(1, n_sp + 1))
    master_df["VRPI_5tier_Rank_All41"] = master_df["VRPI_5tier"].rank(ascending=False, method="min").astype(int)

    master_table_csv = os.path.join(tab_dir, "Table1_and_S1_Master_All_41_Species.csv")
    master_df.to_csv(master_table_csv, index=False)
    t4 = master_df[master_df["Citations_n"] >= 2].sort_values("VRPI_5tier", ascending=False).reset_index(drop=True)
    t4.insert(0, "MultiCit_VRPI_Rank", np.arange(1, len(t4) + 1))
    t4.to_csv(os.path.join(tab_dir, "Table4_VRPI_MultiCitation_22Species.csv"), index=False)

    print("[7/8] Generating main figures (Figs. 1–12 and Fig. S1) in PNG (300 DPI), PDF, and SVG...")
    fig_manifest = generate_all_figures(
        fig_dir, df, informants, citations, fiv_21, master_df, m1, m4, ppc,
        sym_inc, icf_df, tri_364_res, mat_bin, nest, rc, r_age, p_age
    )

    h_vc = ph_df["host"].value_counts()
    n_true_rum = int(ph_df["host_bio3"].eq("True ruminant").sum())
    n_camelid = int(ph_df["host_bio3"].eq("Camelid").sum())
    n_other = int(ph_df["host_bio3"].eq("Other host").sum())
    lp_diffs = np.diff(lp_trace)

    master_summary = {
        "python_seed": 42,
        "survey": {
            "n_informants": n_inf, "men_n": int((informants["Gender"] == "Man").sum()), "women_n": int((informants["Gender"] == "Woman").sum()),
            "tagant_n": int((informants["Region"].str.strip() == "Taganit").sum()),
            "brakna_n": int((informants["Region"].str.strip() == "Brakna").sum()),
            "trarza_n": int((informants["Region"].str.strip() == "Trarza").sum()),
            "age_min": int(informants["Age"].min()), "age_max": int(informants["Age"].max()),
            "age_mean": round(float(informants["Age"].mean()), 2), "age_sd": round(float(informants["Age"].std(ddof=1)), 2),
            "minor_count_lt18": int((informants["Age"] < 18).sum()),
            "age_vs_species_pearson_r": round(float(r_age), 4), "age_vs_species_pearson_p": round(float(p_age), 4),
            "age_vs_species_spearman_rho": round(float(rho_age), 4), "age_vs_species_spearman_p": round(float(prho_age), 4),
            "n_species": n_sp, "n_families_apgiv": int(len(fiv_21)), "n_families_trad": int(len(fiv_22)),
            "n_citations": n_cit, "mean_sp_per_herder": round(float(sp_per_inf.mean()), 2), "sd_sp_per_herder": round(float(sp_per_inf.std(ddof=1)), 2),
            "fabaceae_fiv_pct": float(fiv_21.loc[fiv_21["Family"] == "Fabaceae", "FIV_pct"].iloc[0]),
        },
        "hosts_biological": {
            "total_records": int(len(ph_df)),
            "true_ruminants_n": n_true_rum, "true_ruminants_pct": round(n_true_rum / len(ph_df) * 100, 2),
            "camelids_n": n_camelid, "camelids_pct": round(n_camelid / len(ph_df) * 100, 2),
            "foregut_combined_n": n_true_rum + n_camelid, "foregut_combined_pct": round((n_true_rum + n_camelid) / len(ph_df) * 100, 2),
            "other_hosts_n": n_other, "other_hosts_pct": round(n_other / len(ph_df) * 100, 2),
            "by_host": {k: int(v) for k, v in h_vc.items()},
        },
        "bayesian_audit": {
            "m1_max_rhat": round(m1["max_rhat"], 4), "m1_min_ess_c": round(m1["min_ess_c"], 1), "m1_min_ess_t": round(m1["min_ess_t"], 1),
            "m1_mean_alignment_c": round(float(m1["c_mean"].mean()), 3),
            "m1_gibbs_vs_marginal_mh_r_theta": round(float(stats.pearsonr(m1["t_mean"], m1_mh["t_mean"])[0]), 6),
            "m1_gibbs_vs_marginal_mh_maxdiff_theta": round(float(np.max(np.abs(m1["t_mean"] - m1_mh["t_mean"]))), 5),
            "m1_vs_raw_fc_spearman": round(float(stats.spearmanr(m1["t_mean"], raw_fc)[0]), 4),
            "m1_vs_m2_uniform_spearman": round(float(stats.spearmanr(m1["t_mean"], m2["t_mean"])[0]), 4),
            "m1_vs_m3_untrunc_spearman": round(float(stats.spearmanr(m1["t_mean"], m3["t_mean"])[0]), 4),
            "m1_vs_m4_rasch_spearman": round(float(stats.spearmanr(m1["t_mean"], m4["p_mean"])[0]), 4),
            "m1_vs_m5_ginf_spearman": round(float(stats.spearmanr(m1["t_mean"], m5["t_mean"])[0]), 4),
            "m4_max_rhat": round(m4["max_rhat"], 4), "m4_min_ess_b": round(m4["min_ess_b"], 1),
            "m1_c_vs_indigofera_r": round(float(stats.pearsonr(m1["c_mean"], Y[:, 0])[0]), 4),
            "m1_c_vs_listlen_r": round(float(stats.pearsonr(m1["c_mean"], Y.sum(axis=1))[0]), 4),
            "em_map_iterations": len(lp_trace) - 1,
            "em_map_monotone_nondecreasing": bool(np.all(lp_diffs >= -1e-9)),
            "em_map_r_vs_gibbs": round(float(stats.pearsonr(t_em, m1["t_mean"])[0]), 6),
            "ppc": ppc,
        },
        "symptom_info_audit": nmi_audit,
        "tripartite_fdr_significant_primary364": tri_364_res[tri_364_res["BH_FDR_q_ge5"] < 0.05]["Motif"].tolist(),
        "tripartite_fdr_significant_expanded393": tri_393_res[tri_393_res["BH_FDR_q_ge5"] < 0.05]["Motif"].tolist(),
        "tripartite_fdr_significant_bio3class607": tri_bio3_res[tri_bio3_res["BH_FDR_q_ge5"] < 0.05]["Motif"].tolist(),
        "nestedness": nest,
        "risk_collapse": {k: v for k, v in rc.items() if not isinstance(v, np.ndarray)},
        "vrpi_sensitivity": vrpi_sens,
        "figure_manifest": fig_manifest,
    }
    with open(os.path.join(out_core, "master_audit_metrics.json"), "w", encoding="utf-8") as f:
        json.dump(master_summary, f, indent=2)

    print("[8/8] Running extended ecological, network, and surveillance quadrant verification...")
    run_advanced_verification(
        raw_xlsx=raw_xlsx,
        master_table_csv=master_table_csv,
        out_json=os.path.join(out_ext, "extended_repro_verification.json"),
    )
    print("FULL PIPELINE COMPLETE.")


if __name__ == "__main__":
    main()
