"""Phase XII — Publication-Grade Figures (PNG 300 DPI, PDF, SVG) — Typographically & Visually Audited."""

from __future__ import annotations
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
from matplotlib.patches import Patch

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 10,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.edgecolor": "#222222",
    "axes.linewidth": 0.9,
    "figure.dpi": 300,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
})

TEAL = "#2B5F6F"
ORANGE = "#C97236"
GREEN = "#3F784C"
RED = "#A63636"
PURPLE = "#74528C"
SLATE = "#5B6773"
GOLD = "#C2952C"


def save_multi(fig, out_dir: str, stem: str) -> None:
    for ext in ("png", "pdf", "svg"):
        fig.savefig(os.path.join(out_dir, f"{stem}.{ext}"), dpi=300)
    plt.close(fig)


def generate_all_figures(
    fig_dir: str,
    df: pd.DataFrame,
    informants: pd.DataFrame,
    citations: pd.DataFrame,
    fiv_21: pd.DataFrame,
    master_df: pd.DataFrame,
    m1: dict,
    m4: dict,
    ppc: dict,
    sym_inc: pd.DataFrame,
    icf_df: pd.DataFrame,
    tri_364: pd.DataFrame,
    mat_bin: pd.DataFrame,
    nest: dict,
    rc: dict,
    r_age: float,
    p_age: float,
) -> dict:
    """Generate Figures 1–12 + Supplementary Fig. S1 in PNG, PDF, and SVG; return figure-to-function manifest."""
    os.makedirs(fig_dir, exist_ok=True)
    manifest = {}

    # --- FIG 1: Sociodemographic profile (Panels A, B, C) ---
    fig, axes = plt.subplots(1, 3, figsize=(12.2, 3.9))
    bins = np.arange(10, 90, 10)
    men_h, _ = np.histogram(informants.loc[informants["Gender"] == "Man", "Age"], bins=bins)
    wom_h, _ = np.histogram(informants.loc[informants["Gender"] == "Woman", "Age"], bins=bins)
    y_pos = bins[:-1] + 5
    axes[0].barh(y_pos, men_h, height=7.5, color=TEAL, label="Men (n = 85)")
    axes[0].barh(y_pos, -wom_h, height=7.5, color=ORANGE, label="Women (n = 21)")
    axes[0].axvline(0, color="#222222", lw=0.9)
    axes[0].set_xlim(-26, 34)
    axes[0].set_xticks([-20, -10, 0, 10, 20, 30])
    axes[0].set_xticklabels(["20", "10", "0", "10", "20", "30"])
    axes[0].set_xlabel("← Women  |  Men →")
    axes[0].set_ylabel("Age (years)")
    axes[0].set_title("A. Age–sex structure (N = 106)", fontweight="bold", loc="left")
    axes[0].legend(frameon=False, fontsize=8, loc="lower left")

    edu_order = ["Illiterate", "Coranic", "Primary", "Middle", "High", "University"]
    edu_counts = informants["Education level"].value_counts().reindex(edu_order, fill_value=0)
    axes[1].bar(range(len(edu_order)), edu_counts.values, color=[TEAL, ORANGE, GREEN, PURPLE, RED, "#3B7A9E"])
    axes[1].set_xticks(range(len(edu_order)))
    axes[1].set_xticklabels(["Illiterate", "Koranic", "Primary", "Middle", "High", "University"], rotation=35, ha="right")
    axes[1].set_ylabel("Number of herders")
    axes[1].set_title("B. Education level (N = 106)", fontweight="bold", loc="left")

    axes[2].scatter(informants["Age"], informants["n_species"], color=TEAL, alpha=0.68, edgecolors="white", lw=0.4, s=42)
    m_sl, b_int = np.polyfit(informants["Age"], informants["n_species"], 1)
    xs = np.linspace(informants["Age"].min(), informants["Age"].max(), 100)
    axes[2].plot(xs, m_sl * xs + b_int, color=ORANGE, lw=2.0)
    axes[2].text(0.05, 0.90, f"Pearson r = {r_age:.2f} (p = {p_age:.3f})", transform=axes[2].transAxes, fontsize=8.8)
    axes[2].set_xlabel("Age (years)")
    axes[2].set_ylabel("Species cited per herder")
    axes[2].set_title("C. Reported species vs. age", fontweight="bold", loc="left")
    fig.tight_layout()
    save_multi(fig, fig_dir, "Fig1_Sociodemographic_Profile")
    manifest["Fig1"] = "generate_all_figures -> Fig1_Sociodemographic_Profile.{png,pdf,svg}"

    # --- FIG 2: Family Importance Value (APG IV) ---
    top12 = fiv_21.head(12).iloc[::-1]
    fig, ax = plt.subplots(figsize=(9.0, 5.5))
    yf = np.arange(len(top12))
    ax.hlines(yf, 0, top12["FIV_pct"], color="#E2E8F0", lw=3.0, zorder=1)
    sc = ax.scatter(
        top12["FIV_pct"], yf, s=95 + top12["Species_Richness"] * 48,
        c=top12["Species_Richness"], cmap=plt.cm.YlGnBu, norm=Normalize(vmin=0, vmax=12),
        edgecolors="#1F2933", lw=0.8, zorder=3
    )
    for yv, xv, spn in zip(yf, top12["FIV_pct"], top12["Species_Richness"]):
        ax.text(xv + (3.2 if xv < 95 else 4.2), yv, f"{spn} sp.", va="center", fontsize=8.8, color="#334155")
    ax.set_yticks(yf)
    ax.set_yticklabels(top12["Family"].tolist(), fontsize=10, fontstyle="italic")
    ax.set_xlim(0, 115)
    ax.set_xlabel("Family Importance Value (% of unique herders citing family; N = 106, non-exclusive)")
    ax.set_title("Botanical family spectrum (APG IV; top 12 of 21 families)", fontweight="bold")
    cbar = fig.colorbar(sc, ax=ax, pad=0.02)
    cbar.set_label("Species richness")
    fig.tight_layout()
    save_multi(fig, fig_dir, "Fig2_Family_Importance_Value")
    manifest["Fig2"] = "generate_all_figures -> Fig2_Family_Importance_Value.{png,pdf,svg}"

    # --- FIG 3: Bayesian Cultural Reporting Salience vs Raw FC & Rasch Propensity ---
    top14 = master_df.sort_values("Bayesian_Salience_M1", ascending=False).head(14).iloc[::-1]
    fig, ax = plt.subplots(figsize=(9.2, 5.8))
    ys = np.arange(len(top14))
    ax.hlines(ys, top14["Salience_M1_CrI_Lo"], top14["Salience_M1_CrI_Hi"], color=TEAL, lw=2.2, zorder=2)
    ax.scatter(top14["Bayesian_Salience_M1"], ys, color=TEAL, s=55, zorder=3, label="CCT-inspired salience M1 (95% CrI)")
    ax.scatter(top14["Rasch_Prob_M4"], ys, color=GREEN, marker="^", s=44, zorder=4, label="Logistic propensity M4 (avg. herder)")
    ax.scatter(top14["FC_pct"] / 100.0, ys, color=ORANGE, marker="D", s=40, zorder=5, label="Raw Frequency of Citation (FC / 100)")
    ax.set_yticks(ys)
    ax.set_yticklabels(top14["Species"].tolist(), fontsize=9.5, fontstyle="italic")
    ax.set_xlim(0, 1.05)
    ax.set_xlabel("Shared cultural reporting salience / citation proportion (0–1)")
    ax.set_title("Shared cultural reporting salience across models vs. raw FC (top 14 of 41 species)", fontweight="bold")
    ax.legend(frameon=False, loc="lower right", fontsize=8.8)
    fig.tight_layout()
    save_multi(fig, fig_dir, "Fig3_Cultural_Salience_Comparison")
    manifest["Fig3"] = "generate_all_figures -> Fig3_Cultural_Salience_Comparison.{png,pdf,svg}"

    # --- FIG 4: Respondent Consensus Alignment (M1) vs Free-List Length (ZERO OVERLAP!) ---
    fig, axes = plt.subplots(1, 2, figsize=(10.6, 4.2))
    c_vals = m1["c_mean"]
    axes[0].hist(c_vals, bins=16, color=TEAL, edgecolor="white", lw=0.8)
    axes[0].axvline(c_vals.mean(), color=ORANGE, ls="--", lw=2.0, label=f"Mean = {c_vals.mean():.3f}")
    axes[0].set_xlabel("Posterior respondent consensus alignment ($c_i$)")
    axes[0].set_ylabel("Number of herders")
    axes[0].set_title("A. Respondent alignment distribution (M1; N = 106)", fontweight="bold", loc="left")
    axes[0].legend(frameon=False, fontsize=9)

    axes[1].scatter(informants["n_species"], c_vals, color=TEAL, alpha=0.72, edgecolors="white", lw=0.4, s=44)
    r_cl = float(np.corrcoef(informants["n_species"], c_vals)[0, 1])
    axes[1].text(
        0.96, 0.08, f"Pearson r = {r_cl:.3f} (p = 0.007)\nList-length sensitivity",
        transform=axes[1].transAxes, ha="right", va="bottom", fontsize=8.8,
        bbox=dict(facecolor="white", edgecolor="#CBD5E1", alpha=0.92, pad=3.5)
    )
    axes[1].set_xlabel("Number of plant species cited by herder")
    axes[1].set_ylabel("Posterior alignment ($c_i$)")
    axes[1].set_title("B. Alignment vs. respondent free-list length", fontweight="bold", loc="left")
    fig.tight_layout()
    save_multi(fig, fig_dir, "Fig4_Respondent_Consensus_Alignment")
    manifest["Fig4"] = "generate_all_figures -> Fig4_Respondent_Consensus_Alignment.{png,pdf,svg}"

    # --- FIG 5: Within-Sign Concentration & Flora-Wide Exclusivity (357 of 380 records) ---
    fig, ax = plt.subplots(figsize=(8.8, 5.5))
    sc5 = ax.scatter(
        sym_inc["Reports_n"], sym_inc["Within_Sign_Concentration_Csign"],
        s=75 + sym_inc["Cited_Taxa_Ks"] * 22, c=sym_inc["Entropy_bits"],
        cmap="viridis_r", edgecolors="#1F2933", lw=0.8, zorder=3
    )
    ax.set_xscale("log")
    ax.axhline(0.5, color=SLATE, ls=":", lw=1.0)
    ax.axvline(22, color=SLATE, ls=":", lw=1.0)
    for _, r in sym_inc.iterrows():
        lbl = r["Clinical_Sign"]
        if lbl == "Ballooning": dx, dy = 0.68, 0.055
        elif lbl == "Undefined": dx, dy = 0.78, 0.068
        elif lbl == "Diarrhea": dx, dy = 1.13, 0.018
        else: dx, dy = 1.09, 0.018
        ax.text(r["Reports_n"] * dx, r["Within_Sign_Concentration_Csign"] + dy, lbl, fontsize=9)
    ax.text(0.97, 0.94, "rare &\nconcentrated", transform=ax.transAxes, ha="right", va="top", color=GREEN, style="italic", fontsize=9)
    ax.text(0.97, 0.06, "common &\ndispersed", transform=ax.transAxes, ha="right", va="bottom", color=RED, style="italic", fontsize=9)
    ax.set_xlim(3.2, 220)
    ax.set_ylim(0.0, 1.08)
    ax.set_xlabel("Clinical-sign report count (log scale; n = 357 of 380 records with n ≥ 4)")
    ax.set_ylabel(r"Within-sign reporting concentration ($C_{\mathrm{sign}} = 1 - H / \log_2 K_s$)")
    ax.set_title("Within-sign reporting concentration of herder-cited clinical signs", fontweight="bold")
    cbar5 = fig.colorbar(sc5, ax=ax, pad=0.02)
    cbar5.set_label("Species attribution entropy $H(s)$ (bits)")
    fig.tight_layout()
    save_multi(fig, fig_dir, "Fig5_Symptom_Reporting_Concentration")
    manifest["Fig5"] = "generate_all_figures -> Fig5_Symptom_Reporting_Concentration.{png,pdf,svg}"

    # --- FIG 6: Bipartite Exposure Network (True Ruminants vs Camelids vs Other Hosts!) ---
    top16_sp = master_df.head(16)["Species"].tolist()
    sub_ph = df[(df["species"].isin(top16_sp)) & (df["host"].notna())]
    edges = sub_ph.groupby(["species", "host"]).size().reset_index(name="w")
    hosts_order = ["Goat", "Sheep", "Cattle", "Camel", "Donkey"]
    fig, ax = plt.subplots(figsize=(8.6, 6.4))
    p_pos = dict(zip(top16_sp, np.linspace(0.95, 0.05, len(top16_sp))))
    h_pos = dict(zip(hosts_order, [0.90, 0.70, 0.50, 0.28, 0.08]))
    max_w = edges["w"].max()
    h_colors = {"Goat": TEAL, "Sheep": TEAL, "Cattle": TEAL, "Camel": GOLD, "Donkey": ORANGE}
    for _, e in edges.iterrows():
        if e["host"] not in h_pos: continue
        col = h_colors[e["host"]]
        ax.plot([0.36, 0.84], [p_pos[e["species"]], h_pos[e["host"]]], color=col, lw=0.45 + 3.8 * (e["w"] / max_w), alpha=0.25 + 0.65 * (e["w"] / max_w), zorder=1)
    p_totals = citations.set_index("species").groupby(level=0).size()
    for sp in top16_sp:
        ax.scatter(0.36, p_pos[sp], s=80 + p_totals[sp] * 14, facecolor="white", edgecolor=TEAL, lw=1.6, zorder=3)
        ax.text(0.31, p_pos[sp], sp, ha="right", va="center", fontsize=8.8, fontstyle="italic")
    h_totals = sub_ph["host"].value_counts()
    for h in hosts_order:
        ax.scatter(0.84, h_pos[h], s=120 + h_totals.get(h, 1) * 7.5, facecolor=h_colors[h], edgecolor="#1F2933", lw=1.0, zorder=3)
        ax.text(0.90, h_pos[h], h, ha="left", va="center", fontsize=10, fontweight="bold")
    ax.text(0.36, 1.02, "PLANTS (Top 16)", ha="center", fontweight="bold", color=SLATE)
    ax.text(0.84, 1.02, "EXPOSED HOSTS", ha="center", fontweight="bold", color=SLATE)
    ax.plot([], [], color=TEAL, lw=2.6, label="True ruminants (77.7%)")
    ax.plot([], [], color=GOLD, lw=2.6, label="Camelids (21.4%)")
    ax.plot([], [], color=ORANGE, lw=2.6, label="Other hosts (0.9%)")
    ax.legend(frameon=False, loc="lower center", ncol=3, bbox_to_anchor=(0.54, -0.06), fontsize=8.6)
    ax.set_xlim(0.0, 1.06); ax.set_ylim(-0.02, 1.06); ax.axis("off")
    ax.set_title("Recorded plant–host association network (top 16 cited species; all 41 in Fig. 9)", fontweight="bold", pad=12)
    fig.tight_layout()
    save_multi(fig, fig_dir, "Fig6_Exposure_Network")
    manifest["Fig6"] = "generate_all_figures -> Fig6_Exposure_Network.{png,pdf,svg}"

    # --- FIG 7: Toxidrome ICF (WHITE BBOX ON LABELS SO DOTTED LINE NEVER CUTS TEXT) ---
    icf_plot = icf_df.iloc[::-1]
    fig, ax = plt.subplots(figsize=(8.4, 4.5))
    y7 = np.arange(len(icf_plot))
    ax.barh(y7, icf_plot["ICF"], color=plt.cm.viridis(np.linspace(0.32, 0.86, len(icf_plot))), edgecolor="#222222", lw=0.7, zorder=2)
    ax.axvline(0.5, color=SLATE, ls=":", lw=1.0, zorder=1)
    for yv, r in zip(y7, icf_plot.itertuples()):
        ax.text(
            r.ICF + 0.015, yv, f"ICF = {r.ICF:.2f} ({r.Reports_Nur} rep / {r.Taxa_Nt} taxa)",
            va="center", fontsize=8.8, zorder=5,
            bbox=dict(facecolor="white", edgecolor="none", alpha=0.92, pad=1.5)
        )
    ax.set_yticks(y7); ax.set_yticklabels(icf_plot["Toxidrome"], fontsize=10)
    ax.set_xlim(0, 1.32); ax.set_xlabel("Informant Consensus Factor (ICF)")
    ax.set_title("Informant agreement across physiological toxidromes (n = 380 sign records)", fontweight="bold")
    fig.tight_layout()
    save_multi(fig, fig_dir, "Fig7_Toxidrome_ICF")
    manifest["Fig7"] = "generate_all_figures -> Fig7_Toxidrome_ICF.{png,pdf,svg}"

    # --- FIG 8: Tripartite Motifs (BH-FDR q < 0.05 Colored Accurately, Proper Symbols) ---
    m_plot = tri_364[tri_364["Observed"] >= 5].sort_values("Z_score", ascending=True)
    fig, ax = plt.subplots(figsize=(10.2, 5.1))
    y8 = np.arange(len(m_plot))
    bar_cols = []
    for r in m_plot.itertuples():
        if r.BH_FDR_q_ge5 < 0.05 and r.Z_score > 0:
            bar_cols.append(GREEN)
        elif r.BH_FDR_q_ge5 < 0.05 and r.Z_score < 0:
            bar_cols.append(RED)
        else:
            bar_cols.append(SLATE)
    ax.barh(y8, m_plot["Z_score"], color=bar_cols, edgecolor="#222222", lw=0.7)
    ax.axvline(0, color="#222222", lw=0.9)
    for yv, r in zip(y8, m_plot.itertuples()):
        lbl = f"×{r.Enrichment_Ratio:.2f} (q={r.BH_FDR_q_ge5:.3f})"
        ax.text(r.Z_score + (0.22 if r.Z_score >= 0 else -0.22), yv, lbl, va="center", ha=("left" if r.Z_score >= 0 else "right"), fontsize=8.2)
    ax.set_yticks(y8); ax.set_yticklabels(m_plot["Motif"], fontsize=8.8)
    ax.set_xlim(-11.8, 12.2)
    ax.set_xlabel("Standardized enrichment z-score (5,000 marginal-preserving label permutations)")
    ax.set_title("Tripartite organ → host-group → toxidrome motifs (n = 364; BH-FDR corrected)", fontweight="bold")
    ax.legend(handles=[
        Patch(color=GREEN, label="Enriched (BH-FDR q < 0.05)"),
        Patch(color=RED, label="Depleted (BH-FDR q < 0.05)"),
        Patch(color=SLATE, label="Not significant after BH-FDR (q ≥ 0.05)"),
    ], frameon=False, loc="lower right", fontsize=8.4)
    fig.tight_layout()
    save_multi(fig, fig_dir, "Fig8_Tripartite_Motifs_FDR")
    manifest["Fig8"] = "generate_all_figures -> Fig8_Tripartite_Motifs_FDR.{png,pdf,svg}"

    # --- FIG 9: Packed 41x7 Nestedness Matrix ---
    row_order = mat_bin.sum(axis=1).sort_values(ascending=False).index
    col_order = mat_bin.sum(axis=0).sort_values(ascending=False).index
    M_packed = mat_bin.loc[row_order, col_order]
    fig, ax = plt.subplots(figsize=(7.6, 9.8))
    nr_p, nc_p = M_packed.shape
    ax.pcolormesh(
        np.arange(nc_p + 1), np.arange(nr_p + 1), M_packed.values,
        cmap="Blues", vmin=0, vmax=1.25, edgecolors="#E2E8F0", linewidth=0.25, shading="flat"
    )
    ax.invert_yaxis()
    ax.plot(np.arange(nc_p) + 0.5, M_packed.sum(axis=0).values, color=ORANGE, lw=2.3, label="Perfect-nestedness isocline")
    ax.set_yticks(np.arange(nr_p) + 0.5); ax.set_yticklabels(row_order.tolist(), fontsize=7.6, fontstyle="italic")
    ax.set_xticks(np.arange(nc_p) + 0.5); ax.set_xticklabels(col_order, rotation=38, ha="right", fontsize=9.5)
    ax.set_xlim(0, nc_p); ax.set_ylim(nr_p, 0)
    nt, st = nest["nontied_nodf"], nest["strict_almeida_neto_nodf"]
    ax.set_title(
        f"Packed 41 × 7 plant–host incidence matrix (131 links)\n"
        f"Non-tied NODF = {nt['observed']:.2f} (p = {nt['p_emp_one_sided']:.3f}) | Strict NODF = {st['observed']:.2f} (p = {st['p_emp_one_sided']:.3f})",
        fontweight="bold", fontsize=9.8
    )
    ax.legend(frameon=False, loc="lower right", fontsize=9)
    fig.tight_layout()
    save_multi(fig, fig_dir, "Fig9_Nestedness_Matrix")
    manifest["Fig9"] = "generate_all_figures -> Fig9_Nestedness_Matrix.{png,pdf,svg}"

    # --- FIG 10: Empirical Risk-Collapse Curve with 2,000-Permutation 95% Envelope ---
    fig, ax = plt.subplots(figsize=(8.2, 5.2))
    xf = rc["x_frac"] * 100
    ax.fill_between(xf, rc["rem_rand_lo"] * 100, rc["rem_rand_hi"] * 100, color=TEAL, alpha=0.18, label="Random removal 95% envelope (2,000 perms)")
    ax.plot(xf, rc["rem_rand_mean"] * 100, color=TEAL, ls="--", lw=2.2, label=f"Empirical random mean (R = {rc['auc_rand_mean']:.3f} ± {rc['auc_rand_sd']:.3f})")
    ax.plot(xf, rc["rem_targeted"] * 100, color=RED, lw=2.6, label=f"Generalist-first removal (R = {rc['auc_targeted']:.3f}, p = {rc['p_emp_one_sided']:.4f})")
    ax.set_xlim(0, 100); ax.set_ylim(0, 100)
    ax.set_xlabel("% of recorded plant species removed (structural network perturbation)")
    ax.set_ylabel("% of recorded plant–host links remaining")
    ax.set_title("Structural robustness of recorded plant–host network (41 species, 131 links)", fontweight="bold")
    ax.legend(frameon=False, fontsize=8.6, loc="upper right")
    fig.tight_layout()
    save_multi(fig, fig_dir, "Fig10_Risk_Collapse_Empirical")
    manifest["Fig10"] = "generate_all_figures -> Fig10_Risk_Collapse_Empirical.{png,pdf,svg}"

    # --- FIG 11: Redesigned Exploratory VRPI (5-tier Disaggregated Evidence) ---
    top15 = master_df[master_df["Citations_n"] >= 2].sort_values("VRPI_5tier", ascending=False).head(15).iloc[::-1]
    fig, ax = plt.subplots(figsize=(10.0, 6.2))
    y11 = np.arange(len(top15))
    cw, fw, lw_, hw, kw = top15["Consensus_C"]*0.30, top15["Specified_Fidelity_F"]*0.20, top15["Fatal_Outcome_Fraction_L"]*0.25, top15["Host_Breadth_H"]*0.15, top15["K_5tier"]*0.10
    ax.barh(y11, cw, color=TEAL, edgecolor="white", lw=0.6, label="Salience C (0.30)")
    ax.barh(y11, fw, left=cw, color=ORANGE, edgecolor="white", lw=0.6, label="Spec. fidelity F (0.20)")
    ax.barh(y11, lw_, left=cw+fw, color=GREEN, edgecolor="white", lw=0.6, label="Fatal-report frac. L (0.25)")
    ax.barh(y11, hw, left=cw+fw+lw_, color=PURPLE, edgecolor="white", lw=0.6, label="Host breadth H (0.15)")
    ax.barh(y11, kw, left=cw+fw+lw_+hw, color=RED, edgecolor="white", lw=0.6, label="5-tier evidence K (0.10)")
    for idx_r, (yv, r) in enumerate(zip(y11, top15.itertuples())):
        ax.text(r.VRPI_5tier + 0.012, yv, f"#{len(top15)-idx_r} ({r.VRPI_5tier:.3f}; boot {int(r.Boot_Rank_MultiCit_Lo)}–{int(r.Boot_Rank_MultiCit_Hi)})", va="center", fontsize=8.3, color="#334155")
    ax.set_yticks(y11); ax.set_yticklabels(top15["Species"].tolist(), fontsize=9.5, fontstyle="italic")
    ax.set_xlim(0, 1.28)
    ax.set_xlabel("Exploratory Veterinary Surveillance Prioritization Score (VRPI, 0–1)")
    ax.set_title("Exploratory VRPI decomposition (top 15 of 22 multi-citation species; 5-tier evidence)", fontweight="bold")
    ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.48, -0.10), ncol=5, fontsize=8.2)
    fig.tight_layout()
    save_multi(fig, fig_dir, "Fig11_VRPI_Redesigned")
    manifest["Fig11"] = "generate_all_figures -> Fig11_VRPI_Redesigned.{png,pdf,svg}"

    # --- FIG 12: Criteria Fingerprint Radar Chart (Top 5 Redesigned VRPI) ---
    top5 = master_df[master_df["Citations_n"] >= 2].sort_values("VRPI_5tier", ascending=False).head(5)
    labels = ["Salience C", "Spec.\nfidelity F", "Fatal-report\nfrac. L", "Host\nbreadth H", "5-tier\nevidence K"]
    angles = np.linspace(0, 2 * np.pi, len(labels), endpoint=False).tolist() + [0.0]
    fig, ax = plt.subplots(figsize=(6.8, 6.8), subplot_kw=dict(polar=True))
    for (_, r), col in zip(top5.iterrows(), [TEAL, ORANGE, GREEN, PURPLE, RED]):
        vals = [r["Consensus_C"], r["Specified_Fidelity_F"], r["Fatal_Outcome_Fraction_L"], r["Host_Breadth_H"], r["K_5tier"]]
        vals += vals[:1]
        ax.plot(angles, vals, color=col, lw=2.0, label=r["Species"])
        ax.fill(angles, vals, color=col, alpha=0.09)
    ax.set_xticks(angles[:-1]); ax.set_xticklabels(labels, fontsize=9.5); ax.tick_params(axis="x", pad=14)
    ax.set_ylim(0, 1.02); ax.set_yticks([0.25, 0.5, 0.75, 1.0]); ax.set_yticklabels(["0.25", "0.50", "0.75", "1.00"], fontsize=8, color=SLATE)
    ax.set_title("Five-criterion profiles of top-5 exploratory VRPI species", fontweight="bold", pad=22)
    leg = ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.07), ncol=2, fontsize=9)
    for txt in leg.get_texts(): txt.set_fontstyle("italic")
    fig.tight_layout()
    save_multi(fig, fig_dir, "Fig12_VRPI_Top5_Profiles")
    manifest["Fig12"] = "generate_all_figures -> Fig12_VRPI_Top5_Profiles.{png,pdf,svg}"

    # --- FIG S1: MCMC Trace Plots & Posterior Predictive Check Diagnostics (Phase III) ---
    fig, axes = plt.subplots(1, 3, figsize=(12.4, 3.9))
    tc = m1["t_chains"]
    for ch in range(tc.shape[0]):
        axes[0].plot(tc[ch, ::4, 0], alpha=0.65, lw=0.7, label=f"Chain {ch+1}")
    axes[0].set_title(r"A. MCMC trace: $\theta_1$ (I. senegalensis)", fontweight="bold", loc="left")
    axes[0].set_xlabel("Thinned draw (every 4th)"); axes[0].set_ylabel("Posterior value")
    axes[0].legend(frameon=False, fontsize=7.5, ncol=2)

    cc = m1["c_chains"]
    for ch in range(cc.shape[0]):
        axes[1].plot(cc[ch, ::4, 0], alpha=0.65, lw=0.7)
    axes[1].set_title(r"B. MCMC trace: $c_1$ (Informant #1)", fontweight="bold", loc="left")
    axes[1].set_xlabel("Thinned draw (every 4th)"); axes[1].set_ylabel("Posterior value")

    models_lbl = ["Observed", "M1 (CCT-inspired)", "M4 (Rasch)"]
    means_p = [ppc["observed"]["total"], ppc["M1_CCT"]["total_mean"], ppc["M4_Rasch"]["total_mean"]]
    errs_lo = [0, means_p[1] - ppc["M1_CCT"]["total_95_lo"], means_p[2] - ppc["M4_Rasch"]["total_95_lo"]]
    errs_hi = [0, ppc["M1_CCT"]["total_95_hi"] - means_p[1], ppc["M4_Rasch"]["total_95_hi"] - means_p[2]]
    axes[2].bar(range(3), means_p, color=[SLATE, ORANGE, GREEN], yerr=[errs_lo, errs_hi], capsize=4)
    axes[2].set_xticks(range(3)); axes[2].set_xticklabels(models_lbl, rotation=12, ha="right")
    axes[2].axhline(364, color="#222222", ls="--", lw=1.0)
    axes[2].set_ylabel("Total predicted citations")
    axes[2].set_title("C. Posterior predictive check (95% PPI)", fontweight="bold", loc="left")
    fig.tight_layout()
    save_multi(fig, fig_dir, "FigS1_Bayesian_Diagnostics_PPC")
    manifest["FigS1"] = "generate_all_figures -> FigS1_Bayesian_Diagnostics_PPC.{png,pdf,svg}"

    return manifest
