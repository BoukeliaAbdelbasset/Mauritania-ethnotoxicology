"""Phase II — Reproducible Data Loading, Taxonomic Standardization & Biological Host Audit."""

from __future__ import annotations
import numpy as np
import pandas as pd

TOXIDROME_MAP = {
    "Ballooning": "Digestive", "Diarrhea": "Digestive", "Sore mouth": "Digestive",
    "Constipation": "Digestive", "Hypersalivation": "Digestive", "Bloody diarrhea": "Digestive",
    "Loss of appetite": "Digestive",
    "Undefined": "Unspecified",
    "Blind": "Neurological", "Madness": "Neurological", "Diziness": "Neurological",
    "Tremor": "Neurological", "Fainting": "Neurological", "Paralysis": "Neurological",
    "Weight loss": "General", "Rheumatism": "General", "Fever": "General", "Weakness": "General",
    "Sterility": "Reproductive", "Abortion": "Reproductive",
    "Yellowing": "Hepato-renal", "Urinary retention": "Hepato-renal",
    "Yellowing eyes": "Hepato-renal", "Yellow of the spleen": "Hepato-renal",
    "Swelling of the liver": "Hepato-renal", "Swelling of the spleen": "Hepato-renal",
}

HOST_MAP = {
    "Caprin": "Goat", "Ovin": "Sheep", "Bovin": "Cattle", "Camelin": "Camel",
    "Donkey": "Donkey", "Ane": "Donkey", "Dog": "Dog", "Hyena": "Hyena",
}

ORGAN_MAP = {
    "Whole plant": "Whole plant", "Flower": "Flower", "flower": "Flower",
    "Sheet": "Leaf", "Fruit": "Fruit", "Stem": "Stem",
}

FAMILY_FIX_TRADITIONAL = {
    "Zygophyllceae": "Zygophyllaceae",
    "Boragynaceae": "Boraginaceae",
    "Capparidaceae": "Capparaceae",
}

FAMILY_FIX_APGIV = {
    **FAMILY_FIX_TRADITIONAL,
    "Asclepiadaceae": "Apocynaceae",
}


def clean_full_scientific_name(name: str) -> str:
    """Fix known typographical and UTF-8 mojibake artifacts while preserving raw authority strings."""
    cleaned = name.replace("Ricinus comminus", "Ricinus communis")
    cleaned = cleaned.replace("N.E.Br.Â", "N.E.Br.")
    cleaned = cleaned.replace("GonÃ§.", "Gonç.")
    cleaned = cleaned.replace("Â", "")
    return cleaned.strip()


def clean_binomial(name: str) -> str:
    return " ".join(clean_full_scientific_name(name).split()[:2])


def load_audited_survey(excel_path: str) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Load raw workbook (sheet Feuil1) with full preservation of original fields and explicit host taxonomy."""
    xls = pd.ExcelFile(excel_path)
    if "Feuil1" not in xls.sheet_names:
        raise ValueError(f"Expected sheet 'Feuil1', found {xls.sheet_names}")
    df_raw = pd.read_excel(excel_path, sheet_name="Feuil1")
    df = df_raw.copy()
    df["informant_id"] = df["Number"].ffill().astype(int)
    df["citation_id"] = df["Scientific name"].notna().cumsum()
    df["sci_raw"] = df["Scientific name"].ffill().astype(str).str.strip()
    df["fam_raw"] = df["Family"].ffill().astype(str).str.strip()
    df["vern_raw"] = df["Vernacular name"].ffill().astype(str).str.strip()

    df["sci_full"] = df["sci_raw"].apply(clean_full_scientific_name)
    df["species"] = df["sci_raw"].apply(clean_binomial)
    df["family_22"] = df["fam_raw"].replace(FAMILY_FIX_TRADITIONAL)
    df["family_21"] = df["fam_raw"].replace(FAMILY_FIX_APGIV)

    df["host_raw"] = df["Exposed animal"].astype(str).str.strip().where(df["Exposed animal"].notna())
    df["host"] = df["host_raw"].map(HOST_MAP)
    # Biological distinction: True Ruminants (Ruminantia) vs Camelids (Tylopoda) vs Other Hosts
    df["host_bio3"] = df["host"].apply(
        lambda h: "True ruminant" if h in {"Goat", "Sheep", "Cattle"}
        else ("Camelid" if h == "Camel" else ("Other host" if pd.notna(h) else np.nan))
    )
    df["host_foregut2"] = df["host"].apply(
        lambda h: "Foregut-fermenting" if h in {"Goat", "Sheep", "Cattle", "Camel"}
        else ("Other host" if pd.notna(h) else np.nan)
    )

    df["organ_raw"] = df["Toxic parts"].astype(str).str.strip().where(df["Toxic parts"].notna())
    df["organ"] = df["organ_raw"].map(ORGAN_MAP)
    df["symptom"] = df["Symptoms of poisoning"].astype(str).str.strip().where(df["Symptoms of poisoning"].notna())
    df["toxidrome"] = df["symptom"].map(TOXIDROME_MAP)
    df["obs_clean"] = df["Observations"].astype(str).str.strip().where(df["Observations"].notna())

    informants = df_raw[df_raw["Number"].notna()].copy()
    informants["informant_id"] = informants["Number"].astype(int)
    citations = df[df["Scientific name"].notna()].copy()

    # Built-in schema assertions
    assert len(informants) == 106, f"Expected 106 informants, got {len(informants)}"
    assert len(citations) == 364, f"Expected 364 citations, got {len(citations)}"
    assert citations["species"].nunique() == 41, "Expected 41 curated species"
    assert citations["family_21"].nunique() == 21, "Expected 21 APG IV families"
    assert df["host"].notna().sum() == 1118, "Expected 1,118 host-exposure associations"
    assert df["symptom"].notna().sum() == 380, "Expected 380 clinical-sign records"
    assert df.loc[df["symptom"].notna(), "toxidrome"].notna().all(), "Unmapped clinical sign detected"
    return df, informants, citations


def compute_fiv_table(citations: pd.DataFrame, family_col: str, n_informants: int) -> pd.DataFrame:
    """Informant-based Family Importance Value: FIV_f = (FC_f / N) * 100 (non-exclusive)."""
    rows = []
    for fam, grp in citations.groupby(family_col):
        n_uniq = int(grp["informant_id"].nunique())
        rows.append({
            "Family": fam,
            "Species_Richness": int(grp["species"].nunique()),
            "Total_Citations": int(len(grp)),
            "Unique_Informants_FCf": n_uniq,
            "FIV_pct": round(n_uniq / n_informants * 100.0, 2),
        })
    return (
        pd.DataFrame(rows)
        .sort_values(["FIV_pct", "Species_Richness", "Family"], ascending=[False, False, True])
        .reset_index(drop=True)
    )
