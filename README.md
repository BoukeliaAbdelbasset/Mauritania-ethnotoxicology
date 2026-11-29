# Mauritanian Livestock Ethno-Toxicology — Reproducible Analysis Repository

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-brightgreen.svg)](requirements.txt)


> **Ethnoveterinary reports of plants perceived as harmful to livestock in Mauritania: A community-based survey and evidence-informed prioritization**  
> Mariem Cheikh Ahmed, Latifa Khattabi, Abdelbasset Boukelia, Ndongo Diouf, Mohamed Lemine Babe, Abdellahi El Ghassem, Aliou Ba, Ahmedou Soule, and Ahmedou M. Vadel Salihi

Repository: `https://github.com/BoukeliaAbdelbasset/Mauritania-ethnotoxicology`

---

## Repository Structure

```text
Mauritania-ethnotoxicology/
├── data/
│   ├── Base_MB_2023_ang.xlsx                 # Field survey workbook (106 herders, 364 citations, 41 species)
│   └── literature_evidence_redesigned.csv    # Disaggregated 6-class toxicological evidence matrix (all 41 species)
├── src/
│   ├── data_audit.py                         # Raw workbook ingestion, taxonomic/APG IV curation, biological host taxonomy
│   ├── bayesian_consensus.py                 # 4-chain blocked Gibbs (M1), Marginalized MH, M2–M5, Exact EM-MAP, PPC
│   ├── network_and_info.py                   # Symptom entropy/NMI, ICF, tripartite permutation + BH-FDR, NODF, empirical risk-collapse
│   ├── vrpi_reconstructed.py                 # Exploratory VRPI, 1,000 EM-MAP bootstraps, 6-scheme weight sensitivity
│   ├── generate_figures.py                   # Publication-grade Figs. 1–12 & Fig. S1 (300 DPI PNG, PDF, SVG)
│   ├── advanced_analyses.py                  # Extended Modules B–G2 (Rarefaction/Chao2, Baselga beta-div, PERMANOVA, Poisson GLM HC3, H2', Quadrants)
│   └── run_all.py                            # End-to-end deterministic pipeline (seed = 42)
├── tests/
│   └── test_acceptance_suite.py              # 12 automated scientific & numerical verification test groups
├── outputs/
│   ├── core/                                 # master_audit_metrics.json & core analytical CSVs
│   └── extended/                             # step1/step2 JSONs & Tables S1A–S1E, S2A–S2J
├── tables/                                   # Frozen manuscript Tables 1–4 & complete Supplementary Material workbooks
├── figures/
│   ├── main/                                 # Figs. 1–12 & Fig. S1 (PNG, PDF, SVG)
│   └── extended/                             # Figs. M1–M8 (PNG, PDF, SVG)
├── requirements.txt
├── CITATION.cff
└── LICENSE
```

## Quick Start & Reproducibility

```bash
pip install -r requirements.txt
python3 src/run_all.py
python3 tests/test_acceptance_suite.py
```

All stochastic computations (MCMC chains, posterior predictive checks, 5,000-replicate tripartite label permutations, 1,000-replicate Bascompte Null Model 2 nestedness, 2,000-replicate empirical risk-collapse curves, 1,000-replicate exact EM-MAP bootstraps, and PERMANOVA) use deterministic random seed `42`.

## Key Analytical Highlights

1. **Biological Host Taxonomy**: Disaggregates `1,118` informant–plant–host association records into true ruminants (`77.73%`, 869/1,118), camelids (`21.38%`, 239/1,118; combined foregut-fermenting livestock `99.11%`), and other hosts (`0.89%`, 10/1,118).
2. **Bayesian Agreement & Free-List Propensity Audit**: Cross-verifies 4-chain blocked Gibbs (`M1`, max R-hat = `1.0064`) against marginalized Metropolis-within-Gibbs (`r = 0.99997`) and discloses posterior predictive calibration (`M1` mean `423.2` [379, 464] vs. logistic propensity `M4` mean `374.9` [336, 416] vs. observed `364`).
3. **Extended Ecological & Multivariate Profiling (Modules A–G2)**: Adds Chao2/Mao Tau rarefaction (`94.81%` Chao–Jost coverage), Baselga beta-diversity & PERMANOVA (`R² = 19.09%`, `p = 0.0002`), Dufrêne–Legendre IndVal, multivariable HC3 Poisson GLM (resolving bivariate age confounding: `p = 0.272`), Blüthgen `H2'` / Barber `Q` specialization gradient, clinical fatality profiling (`n = 379` aligned clinical outcome records), Multiple Correspondence Analysis (`71.73%` Greenacre-adjusted inertia), and the 41-species Evidence-Gap Surveillance Quadrant Matrix (`57.42%` of citations in unconfirmed Quadrant II).

## Ethics & Data Privacy Notice

Before pushing participant-level survey rows publicly, verify institutional ethics clearance and participant data-sharing consent. Because small rural localities combined with demographic quasi-identifiers (`Locality`, `Ethnic group`, `Age`, `Gender`, `Education level`) could carry indirect re-identification risk, releasing a de-identified or aggregated species-by-informant matrix publicly (with full raw rows available under controlled access) is recommended unless explicit open-sharing consent was obtained.

## License

Code and documentation are released under the [MIT License](LICENSE).
