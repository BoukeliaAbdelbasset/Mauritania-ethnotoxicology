"""Scientific Correctness & Reproducibility Verification Suite (12 Test Groups).

Verifies all core metrics (Groups 1–8) and extended geospatial/ecological/network/
multivariate clinical analyses (Groups 9–12).
"""

import json
import os
import pandas as pd

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT_CORE = os.path.join(REPO, "outputs", "core")
OUT_EXT = os.path.join(REPO, "outputs", "extended")
FIG_MAIN = os.path.join(REPO, "figures", "main")
FIG_EXT = os.path.join(REPO, "figures", "extended")
TAB = os.path.join(REPO, "tables")


def run_all_tests():
    with open(os.path.join(OUT_CORE, "master_audit_metrics.json"), encoding="utf-8") as f:
        m = json.load(f)

    # 1. Schema & Survey Integrity
    s = m["survey"]
    assert s["n_informants"] == 106
    assert s["tagant_n"] + s["brakna_n"] + s["trarza_n"] == 106
    assert s["men_n"] + s["women_n"] == 106
    assert s["age_min"] == 15 and s["age_max"] == 75 and s["minor_count_lt18"] == 1
    assert s["n_species"] == 41 and s["n_families_apgiv"] == 21 and s["n_citations"] == 364
    assert s["fabaceae_fiv_pct"] == 100.0

    # 2. Biological Host Classification
    h = m["hosts_biological"]
    assert h["total_records"] == 1118
    assert h["true_ruminants_n"] == 869 and abs(h["true_ruminants_pct"] - 77.73) < 0.01
    assert h["camelids_n"] == 239 and abs(h["camelids_pct"] - 21.38) < 0.01
    assert h["other_hosts_n"] == 10 and abs(h["other_hosts_pct"] - 0.89) < 0.01
    assert h["true_ruminants_n"] + h["camelids_n"] + h["other_hosts_n"] == 1118

    # 3. Bayesian Model Diagnostics & Exactness
    b = m["bayesian_audit"]
    assert b["m1_max_rhat"] < 1.02 and b["m1_min_ess_c"] > 400 and b["m1_min_ess_t"] > 1000
    assert b["m1_gibbs_vs_marginal_mh_r_theta"] > 0.999
    assert b["m1_gibbs_vs_marginal_mh_maxdiff_theta"] < 0.01
    assert b["em_map_monotone_nondecreasing"] is True
    assert b["em_map_r_vs_gibbs"] > 0.998
    assert b["ppc"]["M4_Rasch"]["total_95_lo"] <= 364 <= b["ppc"]["M4_Rasch"]["total_95_hi"]

    # 4. Symptom Information Theory 380 = 357 + 23 Exact Accounting
    si = m["symptom_info_audit"]
    assert si["total_sign_records"] == 380
    assert si["included_records_ge4"] == 357 and si["excluded_records_lt4"] == 23
    t3 = pd.read_csv(os.path.join(TAB, "Table3_Symptom_Concentration_Exclusivity.csv"))
    assert len(t3) == 9 and t3["Reports_n"].sum() == 357 and (t3["Entropy_bits"] >= 0).all()

    # 5. Tripartite BH-FDR Enforcement
    assert len(m["tripartite_fdr_significant_primary364"]) == 3
    assert len(m["tripartite_fdr_significant_expanded393"]) == 3

    # 6. Nestedness & Empirical Risk-Collapse
    ne = m["nestedness"]
    assert ne["n_species"] == 41 and ne["n_hosts"] == 7 and ne["n_links"] == 131
    assert ne["row_pairs_tied"] == 223 and ne["col_pairs_tied"] == 1
    rc = m["risk_collapse"]
    assert rc["n_perm"] == 2000 and abs(rc["auc_targeted"] - 0.3942) < 0.001
    assert 0.49 <= rc["auc_rand_mean"] <= 0.51 and rc["p_emp_one_sided"] <= 0.001

    # 7. Disaggregated Literature Evidence & VRPI Decomposition
    lit = pd.read_csv(os.path.join(REPO, "data", "literature_evidence_redesigned.csv"))
    assert len(lit) == 41 and lit["Survey_Citations_n"].sum() == 364
    assert lit.loc[lit["Species"] == "Caralluma dalzielii", "Evidence_Class"].iloc[0] == "C_Experimental_Rodent_Only"
    assert lit.loc[lit["Species"] == "Aristida funiculata", "Evidence_Class"].iloc[0] == "M_Mechanical_Hazard_Only"
    assert not lit["Audited_Reference"].str.contains("Michael et al|Ayinke|Bensakhria", case=False).any()

    t1 = pd.read_csv(os.path.join(TAB, "Table1_and_S1_Master_All_41_Species.csv"))
    assert len(t1) == 41 and t1["Citations_n"].sum() == 364
    recalc = (
        0.30 * t1["Consensus_C"]
        + 0.25 * t1["Fatal_Outcome_Fraction_L"]
        + 0.20 * t1["Specified_Fidelity_F"]
        + 0.15 * t1["Host_Breadth_H"]
        + 0.10 * t1["K_5tier"]
    )
    assert (recalc - t1["VRPI_5tier"]).abs().max() < 0.001
    assert t1.loc[t1["Species"] == "Adenium obesum", "Specified_Fidelity_F"].iloc[0] == 0.0

    # 8. Core Figure Completeness (13 figures x 3 formats)
    for ext in ("png", "pdf", "svg"):
        cnt = len([f for f in os.listdir(FIG_MAIN) if f.endswith(f".{ext}")])
        assert cnt == 13, f"Expected 13 main .{ext} figures, found {cnt}"

    # 9. Extended Module A–D: Geospatial, Rarefaction, Beta-Diversity, IndVal, Poisson GLM
    with open(os.path.join(OUT_EXT, "step1_advanced_metrics.json"), encoding="utf-8") as f:
        s1 = json.load(f)
    assert s1["localities_total"] == 15 and s1["localities_gps_verified"] == 11
    assert s1["herders_gps_verified"] + s1["herders_unindexed"] == 106
    assert abs(s1["rarefaction"][0]["Sample_Coverage_ChaoJost_pct"] - 94.81) < 0.05
    assert len(s1["indval_fdr_sig"]) == 5
    assert s1["permanova_sorensen"]["p_perm"] <= 0.001

    # 10. Extended Module E–F: Bipartite Specialization H2'/Q & Clinical Risk Profiling
    with open(os.path.join(OUT_EXT, "step2_phase1_metrics.json"), encoding="utf-8") as f:
        s2p1 = json.load(f)
    h2_vals = [x["H2_prime_obs"] for x in s2p1["bipartite_networks"]]
    assert h2_vals[0] < h2_vals[1] < h2_vals[2], "Expected hierarchical H2' gradient Host < Toxidrome < Organ"
    sig_clin = [x for x in s2p1["clinical_fatality_tests"] if x["BH_FDR_q"] < 0.05]
    assert len(sig_clin) == 6

    # 11. Extended Module G1–G2: MCA & Surveillance Quadrant Matrix
    with open(os.path.join(OUT_EXT, "step2_phase2_metrics.json"), encoding="utf-8") as f:
        s2p2 = json.load(f)
    assert s2p2["mca"]["n_complete_records"] == 379
    assert abs(s2p2["mca"]["dim12_greenacre_cum_pct"] - 71.73) < 0.1
    q_tot_sp = sum(x["Species_n"] for x in s2p2["surveillance_quadrants"])
    q_tot_cit = sum(x["Citations_n"] for x in s2p2["surveillance_quadrants"])
    assert q_tot_sp == 41 and q_tot_cit == 364

    # 12. Extended Figure Completeness (8 figures: FigM1–FigM8 in PNG & PDF)
    for ext in ("png", "pdf"):
        cnt = len([f for f in os.listdir(FIG_EXT) if f.endswith(f".{ext}")])
        assert cnt == 8, f"Expected 8 extended .{ext} figures, found {cnt}"

    print("ALL 12 SCIENTIFIC VERIFICATION TEST GROUPS PASSED (ZERO FAILURES).")


if __name__ == "__main__":
    run_all_tests()
