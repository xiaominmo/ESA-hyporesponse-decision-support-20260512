"""
ESA CDSS Inference Engine
=========================
Core prediction engine that integrates:
  - XGBoost risk prediction model
  - K-Means phenotype classification
  - SHAP-based explainability
  - Multi-tier decision recommendation engine
"""

import os
import json
import joblib
import shap
import numpy as np
import pandas as pd
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from .config import (
    MODEL_PATH, CLUSTER_META_PATH, SUBTYPE_NAMES, SUBTYPE_SHORT_NAMES,
    SUBTYPE_DESCRIPTIONS, SUBTYPE_CHECKLISTS, FEATURE_LABELS, SHAP_HIDE,
    RISK_THRESHOLDS, RISK_COLORS, RISK_DESCRIPTIONS,
)
from xgboost import XGBClassifier

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _fval(v) -> float:
    """Convert value to float, returning NaN on failure."""
    try:
        return float(v)
    except (TypeError, ValueError):
        return np.nan


# ---------------------------------------------------------------------------
# Asset loading (version-independent: no sklearn pickle dependency)
# ---------------------------------------------------------------------------

ASSETS_DIR = Path(__file__).resolve().parent.parent / "assets"
XGB_MODEL_PATH = ASSETS_DIR / "xgb_model.json"
PREPROCESSOR_CONFIG_PATH = ASSETS_DIR / "preprocessor_config.json"


class CDSSAssets:
    """Lazy-loading singleton for all model assets."""

    _instance = None

    def __new__(cls):
        if cls._instance is None:
            cls._instance = super().__new__(cls)
            cls._instance._loaded = False
        return cls._instance

    def load(self):
        if self._loaded:
            return

        # --- Load XGBoost model (native JSON format, sklearn-independent) ---
        if not XGB_MODEL_PATH.exists():
            raise FileNotFoundError(f"XGBoost model not found: {XGB_MODEL_PATH}")
        self.xgb_model = XGBClassifier()
        self.xgb_model.load_model(str(XGB_MODEL_PATH))

        # --- Load preprocessor config (JSON, no sklearn pickle) ---
        if not PREPROCESSOR_CONFIG_PATH.exists():
            raise FileNotFoundError(f"Preprocessor config not found: {PREPROCESSOR_CONFIG_PATH}")
        with open(PREPROCESSOR_CONFIG_PATH, "r", encoding="utf-8") as f:
            preproc_cfg = json.load(f)
        self.feat_names_out = preproc_cfg.get("feature_names_out")
        self._preproc_cfg = preproc_cfg

        # --- Load cluster metadata ---
        if not CLUSTER_META_PATH.exists():
            raise FileNotFoundError(f"Cluster metadata not found: {CLUSTER_META_PATH}")
        with open(CLUSTER_META_PATH, "r", encoding="utf-8") as f:
            self.cluster_meta = json.load(f)
        self._enrich_cluster_meta()

        # --- SHAP explainer ---
        self.explainer = shap.TreeExplainer(self.xgb_model)

        self._loaded = True

    def transform(self, df):
        """Apply preprocessing manually (sklearn-independent)."""
        cfg = self._preproc_cfg
        num_parts = {}
        cat_parts = {}

        for t_info in cfg["transformers"]:
            name = t_info["name"]
            columns = t_info["columns"]
            steps = t_info["steps"]

            if name == "num":
                step0 = steps[0].get("imputer" if "imputer" in steps[0] else list(steps[0].keys())[0],
                                     steps[0][list(steps[0].keys())[0]])
                step1 = steps[1].get("scaler" if "scaler" in steps[1] else list(steps[1].keys())[0],
                                     steps[1][list(steps[1].keys())[0]])

                fill_values = step0["statistics_"]
                means = step1["mean_"]
                scales = step1["scale_"]

                for i, col in enumerate(columns):
                    series = df[col].apply(pd.to_numeric, errors="coerce")
                    series = series.fillna(fill_values[i])
                    num_parts[f"num__{col}"] = (series - means[i]) / scales[i]

            elif name == "cat":
                step0 = steps[0].get("imputer" if "imputer" in steps[0] else list(steps[0].keys())[0],
                                     steps[0][list(steps[0].keys())[0]])
                step1 = steps[1].get("encoder" if "encoder" in steps[1] else list(steps[1].keys())[0],
                                     steps[1][list(steps[1].keys())[0]])

                fill_val = step0.get("strategy", "most_frequent")
                categories = step1["categories_"]

                for i, col in enumerate(columns):
                    series = df[col].astype(str).fillna("")
                    for cat_val in categories[i]:
                        cat_parts[f"cat__{col}_{cat_val}"] = (series == cat_val).astype(float)

        all_parts = {**num_parts, **cat_parts}
        result = pd.DataFrame(all_parts, index=df.index)

        # Reorder to match training feature names
        if self.feat_names_out:
            for col in self.feat_names_out:
                if col not in result.columns:
                    result[col] = 0.0
            result = result[self.feat_names_out]

        return result.values

    def _enrich_cluster_meta(self):
        """Compute imputation values and scaler params if missing."""
        meta = self.cluster_meta
        if {"imputation_values", "scaler_mean", "scaler_scale"}.issubset(meta):
            return

        cluster_dir = CLUSTER_META_PATH.parent
        for name in ("phenotype_analysis_dataset_revised.csv",
                     "phenotype_analysis_dataset.csv"):
            p = cluster_dir / name
            if p.exists():
                break
        else:
            return

        features = meta["cluster_features"]
        df = pd.read_csv(p, usecols=features).apply(pd.to_numeric, errors="coerce")
        imp = df.median(numeric_only=True).fillna(0)
        filled = df.fillna(imp).fillna(0)
        scale = filled.std(axis=0, ddof=0).replace(0, 1)

        meta["imputation_values"] = imp.to_dict()
        meta["scaler_mean"] = filled.mean(axis=0).to_dict()
        meta["scaler_scale"] = scale.to_dict()


def get_assets() -> CDSSAssets:
    """Get or initialize model assets."""
    assets = CDSSAssets()
    assets.load()
    return assets


# ---------------------------------------------------------------------------
# Input processing
# ---------------------------------------------------------------------------

def build_input_dataframe(values: Dict[str, Any]) -> pd.DataFrame:
    """Build a complete feature DataFrame from user input values."""
    row = values.copy()

    # Fill pipeline-required categorical/identifier fields
    row.setdefault("center_creator", "河源市紫金县中医院血透中心")
    row.setdefault("receiving_center", "不详")
    row.setdefault("sex", "男")
    row.setdefault("patient_status", "在透")
    row.setdefault("primary_disease", "原发病不明确")
    row.setdefault("esa_use", "使用")
    row.setdefault("esa_type", "重组人促红细胞生成素（rHuEPO）")
    row.setdefault("esa_unit", "IU")
    iron_flag = _fval(row.get("iron_use_flag", 0))
    hif_flag = _fval(row.get("hif_use_flag", 0))
    row.setdefault("iron_use", "使用" if np.isfinite(iron_flag) and int(iron_flag) == 1 else "未使用")
    row.setdefault("hif_use", "使用" if np.isfinite(hif_flag) and int(hif_flag) == 1 else "未使用")

    route = row.get("esa_route", "Subcutaneous")
    route_text = str(route)
    if route_text in ("Subcutaneous", "SC", "subcutaneous"):
        row["esa_route"] = "皮下"
    elif route_text in ("Intravenous", "IV", "intravenous"):
        row["esa_route"] = "静脉"
    # Compute derived features
    route = row.get("esa_route", "Subcutaneous")
    dose = _fval(row.get("esa_dose", 0.0))
    eq_dose = dose if route in ("Subcutaneous", "皮下") else dose * 2 / 3
    row.setdefault("eq_esa_dose", eq_dose)

    hb = _fval(row.get("hb"))
    wt = _fval(row.get("dry_weight"))
    if np.isfinite(hb) and np.isfinite(wt) and hb > 0 and wt > 0:
        row.setdefault("eri", eq_dose / wt / (hb / 10.0))
    else:
        row.setdefault("eri", np.nan)

    ferritin = _fval(row.get("ferritin_mean", row.get("ferritin_latest", row.get("ferritin"))))
    tsat = _fval(row.get("tsat_mean", row.get("tsat_latest", row.get("tsat"))))
    crp = _fval(row.get("crp"))

    if np.isfinite(ferritin):
        row.setdefault("ferritin", ferritin)
        row.setdefault("ferritin_mean", ferritin)
        row.setdefault("ferritin_latest", ferritin)
        row.setdefault("log_ferritin", np.log1p(max(ferritin, 0.0)))
        row.setdefault("ferritin_deficiency", 1 if ferritin < 200 else 0)
        row.setdefault("ferritin_missing", 0)
    else:
        row.setdefault("ferritin_mean", np.nan)
        row.setdefault("ferritin_latest", np.nan)
        row.setdefault("log_ferritin", np.nan)
        row.setdefault("ferritin_deficiency", 0)
        row.setdefault("ferritin_missing", 1)

    if np.isfinite(tsat):
        row.setdefault("tsat", tsat)
        row.setdefault("tsat_mean", tsat)
        row.setdefault("tsat_latest", tsat)
        row.setdefault("tsat_deficiency", 1 if tsat < 20 else 0)
        row.setdefault("tsat_missing", 0)
    else:
        row.setdefault("tsat_mean", np.nan)
        row.setdefault("tsat_latest", np.nan)
        row.setdefault("tsat_deficiency", 0)
        row.setdefault("tsat_missing", 1)

    log_ferritin = _fval(row.get("log_ferritin"))
    if np.isfinite(log_ferritin) and np.isfinite(crp):
        row.setdefault("ferritin_crp_interaction", log_ferritin * crp)
    else:
        row.setdefault("ferritin_crp_interaction", np.nan)

    row.setdefault("prev_ferritin_mean", row.get("ferritin_mean", np.nan))
    row.setdefault("prev_tsat_mean", row.get("tsat_mean", np.nan))
    row.setdefault("delta_ferritin_mean", 0)
    row.setdefault("delta_tsat_mean", 0)

    row.setdefault("esa_use_flag", 1)
    row.setdefault("prior_low_response_proxy", 0)

    # Map current-quarter BP/IDH to legacy column names
    row.setdefault("current_pre_sbp_mean", row.get("pre_sbp_q1_mean", np.nan))
    row.setdefault("current_pre_dbp_mean", row.get("pre_dbp_q1_mean", np.nan))
    row.setdefault("current_idh_any", row.get("idh_any_q1", 0))
    row.setdefault("pre_sbp_q1_mean", row.get("current_pre_sbp_mean", 0))
    row.setdefault("pre_dbp_q1_mean", row.get("current_pre_dbp_mean", 0))
    row.setdefault("pre_sbp_q1_std", 0)
    row.setdefault("pre_dbp_q1_std", 0)
    row.setdefault("idh_any_q1", row.get("current_idh_any", 0))
    row.setdefault("idh_count_q1", row.get("current_idh_any", 0))

    for col in (
        "delta_hb", "delta_esa_dose", "delta_eri", "delta_crp",
        "delta_albumin", "delta_ktv", "delta_pth",
        "pre_sbp_q2_mean", "pre_dbp_q2_mean", "idh_any_q2",
        "pre_sbp_q3_mean", "pre_dbp_q3_mean", "idh_any_q3",
    ):
        row.setdefault(col, 0)

    return pd.DataFrame([row])


# ---------------------------------------------------------------------------
# Risk stratification
# ---------------------------------------------------------------------------

def assign_risk_level(prob: float) -> str:
    """Assign risk level based on predicted probability."""
    if prob <= 0.20:
        return "Low"
    if prob <= 0.50:
        return "Intermediate"
    if prob <= 0.80:
        return "High"
    return "Very High"


# ---------------------------------------------------------------------------
# Phenotype classification
# ---------------------------------------------------------------------------

def assign_phenotype(values: Dict[str, Any], cluster_meta: Dict) -> Dict:
    """Classify patient into a phenotype cluster."""
    centroids = np.array(
        cluster_meta.get("centroids_scaled", cluster_meta.get("centroids")),
        dtype=float,
    )
    feature_order = cluster_meta["cluster_features"]
    imp = cluster_meta.get("imputation_values", {})
    mean = cluster_meta.get("scaler_mean", {})
    scale = cluster_meta.get("scaler_scale", {})

    prepared = values.copy()
    crp = _fval(prepared.get("crp"))
    cap = _fval(cluster_meta.get("crp_p99_cap"))
    if np.isfinite(crp):
        capped = min(max(crp, 0.0), cap) if np.isfinite(cap) else max(crp, 0.0)
        prepared["crp_winsor99"] = capped
        prepared["log_crp_w99"] = np.log1p(capped)
    prepared.setdefault("current_pre_sbp_mean", prepared.get("pre_sbp_q1_mean", np.nan))
    prepared.setdefault("current_pre_dbp_mean", prepared.get("pre_dbp_q1_mean", np.nan))
    prepared.setdefault("current_idh_any", prepared.get("idh_any_q1", 0))

    arr = []
    for col in feature_order:
        v = _fval(prepared.get(col))
        if not np.isfinite(v):
            v = _fval(imp.get(col, 0))
        if mean and scale:
            s = _fval(scale.get(col, 1))
            v = (v - _fval(mean.get(col, 0))) / (s if s else 1)
        arr.append(v)

    vec = np.array(arr, dtype=float)
    dists = np.linalg.norm(centroids - vec, axis=1)
    exp_neg = np.exp(-dists)
    probs = exp_neg / exp_neg.sum()

    idx = int(np.argmin(dists))
    name_map = SUBTYPE_NAMES

    distances = {}
    for i, name in name_map.items():
        distances[name] = {
            "distance": round(float(dists[i]), 3),
            "similarity": round(float(probs[i]), 3),
        }

    return {
        "assigned_index": idx,
        "assigned": name_map[idx],
        "assigned_short": SUBTYPE_SHORT_NAMES[idx],
        "description": SUBTYPE_DESCRIPTIONS[idx],
        "checklist": SUBTYPE_CHECKLISTS[idx],
        "distances": distances,
    }


# ---------------------------------------------------------------------------
# SHAP explanation
# ---------------------------------------------------------------------------

def compute_shap(assets: CDSSAssets, df: pd.DataFrame) -> Dict:
    """Compute SHAP values and extract risk drivers/protectors."""
    X_processed = assets.transform(df)
    X_processed = np.atleast_2d(X_processed)

    sv = assets.explainer.shap_values(X_processed)
    if isinstance(sv, list):
        sv = sv[1]
    sv = sv[0]

    fnames = (assets.feat_names_out
              if assets.feat_names_out
              else [f"f{i}" for i in range(len(sv))])

    def _strip(name):
        if name.startswith("num__"):
            return name[5:]
        if name.startswith("cat__"):
            return name[5:]
        return name

    contributions = []
    for i, fname in enumerate(fnames):
        bare = _strip(fname)
        if bare in SHAP_HIDE:
            continue
        if fname.startswith("cat__"):
            continue
        contributions.append({
            "feature": bare,
            "label": FEATURE_LABELS.get(bare, bare),
            "shap": float(sv[i]),
            "abs_shap": abs(float(sv[i])),
        })
    contributions.sort(key=lambda x: x["abs_shap"], reverse=True)

    drivers = [c for c in contributions if c["shap"] > 0][:10]
    protective = [c for c in contributions if c["shap"] < 0][:5]

    return {
        "contributions": contributions,
        "drivers": drivers,
        "protective": protective,
        "base_value": float(assets.explainer.expected_value),
    }


# ---------------------------------------------------------------------------
# Decision recommendation engine
# ---------------------------------------------------------------------------

def _domain(feat: str) -> str:
    if feat in ("ferritin", "ferritin_mean", "ferritin_latest", "log_ferritin",
                "tsat", "tsat_mean", "tsat_latest", "ferritin_deficiency",
                "tsat_deficiency", "ferritin_crp_interaction", "ferritin_missing",
                "tsat_missing", "delta_ferritin_mean", "delta_tsat_mean"):
        return "iron_status"
    if feat in ("esa_dose", "eq_esa_dose", "eri"):
        return "esa"
    if feat in ("current_pre_sbp_mean", "current_pre_dbp_mean"):
        return "bp"
    if feat in ("current_idh_any", "idh_any_q1", "idh_count_q1"):
        return "idh"
    if feat in ("ktv", "delta_ktv"):
        return "dialysis"
    if feat in ("urr",):
        return "urr"
    if feat in ("pth", "phosphorus", "calcium"):
        return "mbd"
    return feat


def _driver_suggestion(feat, sv, values):
    """Generate a SHAP-driven clinical suggestion."""
    tag = f"(SHAP +{sv:.3f})"
    hb = _fval(values.get("hb"))
    eri = _fval(values.get("eri"))
    crp = _fval(values.get("crp"))
    alb = _fval(values.get("albumin"))
    ktv = _fval(values.get("ktv"))
    urr = _fval(values.get("urr"))
    pth = _fval(values.get("pth"))
    ca = _fval(values.get("calcium"))
    phos = _fval(values.get("phosphorus"))
    sbp = _fval(values.get("current_pre_sbp_mean"))
    dbp = _fval(values.get("current_pre_dbp_mean"))
    idh_raw = _fval(values.get("current_idh_any"))
    idh = 1 if (np.isfinite(idh_raw) and idh_raw == 1) else 0
    esa_dose = _fval(values.get("esa_dose"))
    iron_f = int(_fval(values.get("iron_use_flag"))) if np.isfinite(_fval(values.get("iron_use_flag"))) else 0
    ferritin = _fval(values.get("ferritin_mean", values.get("ferritin_latest", values.get("ferritin"))))
    tsat = _fval(values.get("tsat_mean", values.get("tsat_latest", values.get("tsat"))))
    ferritin_missing = _fval(values.get("ferritin_missing"))
    tsat_missing = _fval(values.get("tsat_missing"))

    if feat == "hb" and np.isfinite(hb) and hb < 110:
        return dict(
            title=f"Low Hemoglobin ({hb:.1f} g/L) {tag}",
            detail=(
                f"Hb = {hb:.1f} g/L is below target (100-115 g/L). Before increasing ESA, "
                f"systematically rule out: (1) iron deficiency (check ferritin & TSAT), "
                f"(2) occult bleeding (stool occult blood, access-related), "
                f"(3) hemolysis (LDH, haptoglobin, reticulocyte), "
                f"(4) inflammatory suppression of erythropoiesis, "
                f"(5) recent infection or hospitalization. "
                f"If all reversible causes addressed, consider modest ESA increase per KDIGO."
            ),
            feature="hb",
            evidence="KDIGO 2021",
        )

    if feat in ("eri", "eq_esa_dose", "esa_dose"):
        if feat == "eri" and np.isfinite(eri) and eri > 12:
            return dict(
                title=f"Elevated ERI ({eri:.1f}) {tag}",
                detail=(
                    f"ERI = {eri:.1f} indicates relative ESA resistance. Reversible causes "
                    f"in order of prevalence: (1) iron deficiency (most common), "
                    f"(2) chronic inflammation, (3) underdialysis, "
                    f"(4) secondary hyperparathyroidism. "
                    f"Avoid reflexive dose escalation - supratherapeutic ESA doses carry "
                    f"increased cardiovascular risk (FDA black box warning)."
                ),
                feature=feat,
                evidence="KDIGO 2021; FDA Safety Communication",
            )
        if np.isfinite(esa_dose) and esa_dose > 12000:
            return dict(
                title=f"High ESA Dose ({esa_dose:.0f} IU/week) {tag}",
                detail=(
                    f"ESA dose is high. If Hb remains below target despite adequate iron, "
                    f"evaluate for hyporesponsiveness rather than further escalation. "
                    f"Doses > 15,000 IU/week warrant systematic workup for reversible causes."
                ),
                feature=feat,
                evidence="KDIGO 2021",
            )

    if feat in ("ferritin", "ferritin_mean", "ferritin_latest", "log_ferritin",
                "tsat", "tsat_mean", "tsat_latest", "ferritin_deficiency",
                "tsat_deficiency", "ferritin_crp_interaction", "ferritin_missing",
                "tsat_missing", "delta_ferritin_mean", "delta_tsat_mean"):
        if (np.isfinite(ferritin_missing) and ferritin_missing == 1) or (np.isfinite(tsat_missing) and tsat_missing == 1):
            missing = []
            if np.isfinite(ferritin_missing) and ferritin_missing == 1:
                missing.append("ferritin")
            if np.isfinite(tsat_missing) and tsat_missing == 1:
                missing.append("TSAT")
            return dict(
                title=f"Incomplete Iron Status Assessment {tag}",
                detail=(
                    f"Missing {', '.join(missing)} limits interpretation of ESA hyporesponsiveness. "
                    f"Measure both ferritin and TSAT before escalating ESA because absolute and "
                    f"functional iron deficiency require different management."
                ),
                feature=feat,
                evidence="KDIGO 2021",
            )
        if np.isfinite(tsat) and tsat < 20:
            ferritin_text = f", ferritin = {ferritin:.0f} ng/mL" if np.isfinite(ferritin) else ""
            mechanism = "absolute iron deficiency" if np.isfinite(ferritin) and ferritin < 200 else "functional iron restriction"
            return dict(
                title=f"Low TSAT ({tsat:.1f}%{ferritin_text}) {tag}",
                detail=(
                    f"TSAT below 20% indicates iron-restricted erythropoiesis ({mechanism}). "
                    f"Review recent iron exposure, inflammation, infection, and blood loss. "
                    f"Consider iron repletion when clinically appropriate and avoid ESA escalation "
                    f"until iron availability has been corrected."
                ),
                feature=feat,
                evidence="KDIGO 2021",
            )
        if np.isfinite(ferritin) and ferritin < 200:
            tsat_text = f", TSAT = {tsat:.1f}%" if np.isfinite(tsat) else ""
            return dict(
                title=f"Low Ferritin ({ferritin:.0f} ng/mL{tsat_text}) {tag}",
                detail=(
                    f"Ferritin below 200 ng/mL in hemodialysis suggests depleted iron stores. "
                    f"Evaluate bleeding, recent hospitalization, and iron dosing history, then "
                    f"consider iron supplementation before increasing ESA."
                ),
                feature=feat,
                evidence="KDIGO 2021",
            )
        if np.isfinite(ferritin) and ferritin > 800 and np.isfinite(tsat) and tsat < 20:
            return dict(
                title=f"Functional Iron Restriction (Ferritin {ferritin:.0f}, TSAT {tsat:.1f}%) {tag}",
                detail=(
                    f"High ferritin with low TSAT suggests inflammation-mediated iron sequestration. "
                    f"Prioritize inflammatory source control and review iron safety before additional "
                    f"iron or ESA intensification."
                ),
                feature=feat,
                evidence="KDIGO 2021; Locatelli et al. 2017",
            )

    if feat == "crp" and np.isfinite(crp) and crp > 5:
        return dict(
            title=f"Elevated CRP ({crp:.1f} mg/L) {tag}",
            detail=(
                f"CRP = {crp:.1f} mg/L indicates inflammation suppressing erythropoiesis "
                f"and causing functional iron deficiency. Evaluate: "
                f"(1) vascular access infection (blood cultures, fistulogram), "
                f"(2) occult infection (urine, respiratory, dental), "
                f"(3) chronic conditions (autoimmune, malignancy, HF), "
                f"(4) recent hospitalization. Treat cause rather than escalating ESA."
            ),
            feature="crp",
            evidence="KDIGO 2021; Locatelli et al. 2017",
        )

    if feat == "albumin" and np.isfinite(alb) and alb < 35:
        return dict(
            title=f"Low Albumin ({alb:.1f} g/L) {tag}",
            detail=(
                f"Albumin = {alb:.1f} g/L reflects protein-energy wasting and/or inflammation. "
                f"Assess: (1) dietary protein intake (target >= 1.0 g/kg/day), "
                f"(2) dialysis adequacy, (3) comorbid conditions (HF, GI losses), "
                f"(4) inflammation-malnutrition complex. Nutritional intervention often "
                f"improves ESA responsiveness better than dose escalation."
            ),
            feature="albumin",
            evidence="KDOQI Nutrition 2020",
        )

    if feat in ("ktv", "delta_ktv") and np.isfinite(ktv) and ktv < 1.2:
        return dict(
            title=f"Inadequate Dialysis (Kt/V = {ktv:.2f}) {tag}",
            detail=(
                f"Kt/V = {ktv:.2f} is below recommended minimum 1.2. Inadequate dialysis "
                f"causes uremic suppression of erythropoiesis. Review: "
                f"(1) treatment time (min 4h x 3/week), (2) blood flow (>= 300 mL/min), "
                f"(3) dialyzer clearance, (4) access function (Qa, recirculation), "
                f"(5) missed/shortened sessions. Optimizing dialysis often improves Hb "
                f"without ESA changes."
            ),
            feature="ktv",
            evidence="KDOQI Adequacy Guidelines",
        )

    if feat == "urr" and np.isfinite(urr) and urr < 65:
        return dict(
            title=f"Low URR ({urr:.1f}%) {tag}",
            detail=(
                f"URR = {urr:.1f}% is below recommended >= 65%. Confirms suboptimal "
                f"dialysis delivery - review treatment parameters."
            ),
            feature="urr",
            evidence="KDOQI Adequacy Guidelines",
        )

    if feat == "pth" and np.isfinite(pth) and pth > 300:
        return dict(
            title=f"Elevated PTH ({pth:.1f} pg/mL) {tag}",
            detail=(
                f"PTH = {pth:.1f} pg/mL suggests secondary hyperparathyroidism "
                f"(target 150-300 pg/mL per KDIGO CKD 5D). Causes bone marrow fibrosis "
                f"and suppresses erythropoiesis. Optimize: "
                f"(1) phosphate control (diet + binders), "
                f"(2) active vitamin D / analogs, "
                f"(3) calcimimetics if refractory, "
                f"(4) ensure calcium in range. PTH control may improve ESA response "
                f"in 2-3 months."
            ),
            feature="pth",
            evidence="KDIGO CKD-MBD 2017",
        )

    if feat == "phosphorus" and np.isfinite(phos) and phos > 1.78:
        return dict(
            title=f"Hyperphosphatemia ({phos:.2f} mmol/L) {tag}",
            detail=(
                f"Phosphorus = {phos:.2f} mmol/L (target 1.13-1.78). Contributes to "
                f"secondary hyperparathyroidism and MBD-mediated ESA resistance. "
                f"(1) Dietary phosphate restriction (800-1000 mg/day), "
                f"(2) binder optimization (with meals), "
                f"(3) ensure adequate dialysis removal, "
                f"(4) avoid calcium-based binders if calcium elevated."
            ),
            feature="phosphorus",
            evidence="KDIGO CKD-MBD 2017",
        )

    if feat == "calcium" and np.isfinite(ca):
        if ca < 2.10:
            return dict(
                title=f"Hypocalcemia ({ca:.2f} mmol/L) {tag}",
                detail=(
                    f"Calcium = {ca:.2f} mmol/L below target (2.10-2.50). Evaluate "
                    f"vitamin D, PTH, consider supplementation or active vitamin D. "
                    f"Adjust dialysate calcium if needed."
                ),
                feature="calcium",
                evidence="KDIGO CKD-MBD 2017",
            )
        if ca > 2.50:
            return dict(
                title=f"Hypercalcemia ({ca:.2f} mmol/L) {tag}",
                detail=(
                    f"Calcium = {ca:.2f} mmol/L above target. Review calcium-based "
                    f"binder use, active vitamin D dose. Reduce calcium load. "
                    f"Monitor for vascular calcification risk."
                ),
                feature="calcium",
                evidence="KDIGO CKD-MBD 2017",
            )

    if feat in ("current_pre_sbp_mean", "current_pre_dbp_mean"):
        if np.isfinite(sbp) and sbp < 120:
            return dict(
                title=f"Low Pre-dialysis BP ({sbp:.0f}/{dbp:.0f if np.isfinite(dbp) else '-'} mmHg) {tag}",
                detail=(
                    "Pre-dialysis SBP is low. Assess volume status and dry weight accuracy. "
                    "Review antihypertensive regimen - consider withholding pre-dialysis doses. "
                    "Monitor for intradialytic hypotension."
                ),
                feature="current_pre_sbp_mean",
                evidence="KDOQI Guidelines",
            )
        if np.isfinite(sbp) and sbp > 160:
            return dict(
                title=f"Elevated Pre-dialysis BP ({sbp:.0f}/{dbp:.0f if np.isfinite(dbp) else '-'} mmHg) {tag}",
                detail=(
                    "Pre-dialysis SBP is elevated. Evaluate volume overload "
                    "(interdialytic weight gain, dry weight), antihypertensive adherence."
                ),
                feature="current_pre_sbp_mean",
                evidence="KDOQI Guidelines",
            )

    if feat in ("current_idh_any", "idh_any_q1", "idh_count_q1"):
        if idh:
            return dict(
                title=f"Intradialytic Hypotension {tag}",
                detail=(
                    "IDH compromises dialysis delivery and organ perfusion. "
                    "(1) Reduce UF rate to < 10 mL/kg/h, (2) re-evaluate dry weight, "
                    "(3) hold pre-dialysis antihypertensives, (4) cool dialysate (35-35.5C), "
                    "(5) sodium profiling, (6) midodrine if recurrent, "
                    "(7) cardiac evaluation if persistent."
                ),
                feature="current_idh_any",
                evidence="KDOQI Guidelines; KDIGO 2021",
            )

    if feat == "iron_use_flag" and iron_f == 0:
        return dict(
            title=f"No Iron Supplementation {tag}",
            detail=(
                "Iron deficiency is the most common reversible cause of ESA hyporesponsiveness. "
                "Even with adequate ferritin, functional iron deficiency (low TSAT) is common "
                "with inflammation. Check ferritin & TSAT - supplement if ferritin < 200 or "
                "TSAT < 20%."
            ),
            feature="iron_use_flag",
            evidence="KDIGO 2021 (1B recommendation)",
        )

    label = FEATURE_LABELS.get(feat, feat)
    return dict(
        title=f"{label} {tag}",
        detail=(
            f"{label} is a significant contributor to predicted risk. Review this "
            f"parameter in the context of the patient's overall clinical picture."
        ),
        feature=feat,
        evidence="Clinical assessment",
    )


def generate_suggestions(values: Dict, shap_result: Dict, phenotype: str,
                         risk_level: str, risk_score: float) -> List[Dict]:
    """Generate multi-tier clinical decision recommendations."""
    suggestions = []
    priority_counter = [0]

    def nxt():
        priority_counter[0] += 1
        return priority_counter[0]

    hb = _fval(values.get("hb"))
    crp = _fval(values.get("crp"))
    alb = _fval(values.get("albumin"))
    ktv = _fval(values.get("ktv"))
    urr = _fval(values.get("urr"))
    pth = _fval(values.get("pth"))
    ca = _fval(values.get("calcium"))
    phos = _fval(values.get("phosphorus"))
    sbp = _fval(values.get("current_pre_sbp_mean"))
    dbp = _fval(values.get("current_pre_dbp_mean"))
    idh_raw = _fval(values.get("current_idh_any"))
    idh = 1 if (np.isfinite(idh_raw) and idh_raw == 1) else 0
    esa_dose = _fval(values.get("esa_dose"))
    iron_f = int(_fval(values.get("iron_use_flag"))) if np.isfinite(_fval(values.get("iron_use_flag"))) else 0
    ferritin = _fval(values.get("ferritin_mean", values.get("ferritin_latest", values.get("ferritin"))))
    tsat = _fval(values.get("tsat_mean", values.get("tsat_latest", values.get("tsat"))))
    ferritin_missing = _fval(values.get("ferritin_missing"))
    tsat_missing = _fval(values.get("tsat_missing"))
    hif_f = int(_fval(values.get("hif_use_flag"))) if np.isfinite(_fval(values.get("hif_use_flag"))) else 0

    # ── URGENT tier ──────────────────────────────────────────────────

    if np.isfinite(crp) and crp > 50:
        suggestions.append(dict(
            tier="urgent", priority=nxt(),
            title="Possible Active Infection / Severe Inflammation",
            detail=(
                f"CRP = {crp:.1f} mg/L is markedly elevated. Screen urgently for vascular "
                f"access infection, occult bacteremia, intercurrent illness, or autoimmune "
                f"flare before any ESA adjustment. ESA escalation in this context is likely "
                f"ineffective and may be harmful (KDIGO 2012)."
            ),
            feature="crp",
            evidence="KDIGO 2021",
        ))

    if idh and np.isfinite(sbp) and sbp < 100:
        suggestions.append(dict(
            tier="urgent", priority=nxt(),
            title="Hemodynamic Instability with Low Pre-dialysis BP",
            detail=(
                f"Pre-dialysis SBP = {sbp:.0f} mmHg with concurrent intradialytic hypotension. "
                f"Risk of end-organ hypoperfusion. Review dry weight, reduce UF rate "
                f"(< 10 mL/kg/h), hold pre-dialysis antihypertensives, evaluate cardiac "
                f"function (echocardiography), consider cool dialysate or sodium profiling."
            ),
            feature="current_pre_sbp_mean",
            evidence="KDOQI Guidelines",
        ))

    if np.isfinite(alb) and alb < 25:
        suggestions.append(dict(
            tier="urgent", priority=nxt(),
            title="Severe Hypoalbuminemia - Nutritional Emergency",
            detail=(
                f"Albumin = {alb:.1f} g/L is critically low, indicating severe protein-energy "
                f"wasting - a stronger mortality predictor than anemia itself. Request dietetics "
                f"referral, assess oral intake, consider nutritional supplementation, screen for "
                f"gastroparesis (especially in diabetics), and evaluate for MICS."
            ),
            feature="albumin",
            evidence="KDOQI Nutrition 2020",
        ))

    # ── PRIMARY tier (SHAP-driven) ────────────────────────────────────

    seen_domains = set()
    for d in shap_result["drivers"][:10]:
        feat = d["feature"]
        sv = d["shap"]
        dom = _domain(feat)
        if dom in seen_domains:
            continue
        sg = _driver_suggestion(feat, sv, values)
        if sg:
            seen_domains.add(dom)
            suggestions.append(dict(tier="primary", priority=nxt(), **sg))

    # ── PHENOTYPE tier ────────────────────────────────────────────────

    pheno_idx = None
    for idx, name in SUBTYPE_NAMES.items():
        if name == phenotype:
            pheno_idx = idx
            break

    if pheno_idx is not None:
        suggestions.append(dict(
            tier="phenotype", priority=nxt(),
            title=f"Phenotype: {SUBTYPE_SHORT_NAMES[pheno_idx]}",
            detail=(
                f"Profile aligns with the {SUBTYPE_NAMES[pheno_idx]} phenotype.\n\n"
                f"{SUBTYPE_DESCRIPTIONS[pheno_idx]}\n\n"
                f"Phenotype-Specific Checklist:\n"
                + "\n".join(f" - {item}" for item in SUBTYPE_CHECKLISTS[pheno_idx])
            ),
            evidence="Phenotype clustering analysis (K-Means, K=3, ARI=0.75)",
        ))

    # ── SUPPORTIVE tier ───────────────────────────────────────────────

    if iron_f == 0:
        suggestions.append(dict(
            tier="supportive", priority=nxt(),
            title="Iron Status Evaluation Recommended",
            detail=(
                "No iron supplement recorded. Check serum ferritin and TSAT before "
                "attributing hyporesponsiveness to ESA resistance (KDIGO: supplement if "
                "ferritin < 200 or TSAT < 20%). Iron repletion often improves response "
                "without dose escalation."
            ),
            feature="iron_use_flag",
            evidence="KDIGO 2021 (1B recommendation)",
        ))

    if (np.isfinite(ferritin_missing) and ferritin_missing == 1) or (np.isfinite(tsat_missing) and tsat_missing == 1):
        missing = []
        if np.isfinite(ferritin_missing) and ferritin_missing == 1:
            missing.append("ferritin")
        if np.isfinite(tsat_missing) and tsat_missing == 1:
            missing.append("TSAT")
        suggestions.append(dict(
            tier="supportive", priority=nxt(),
            title="Complete Iron Status Testing",
            detail=(
                f"Missing {', '.join(missing)} prevents reliable classification of iron-restricted "
                f"erythropoiesis. Measure both ferritin and TSAT before attributing low response "
                f"to non-iron causes or escalating ESA."
            ),
            feature="iron_status",
            evidence="KDIGO 2021",
        ))

    if np.isfinite(tsat) and tsat < 20:
        ferritin_text = f" with ferritin {ferritin:.0f} ng/mL" if np.isfinite(ferritin) else ""
        suggestions.append(dict(
            tier="supportive", priority=nxt(),
            title="Iron-Restricted Erythropoiesis",
            detail=(
                f"TSAT = {tsat:.1f}%{ferritin_text}. Low TSAT is a modifiable contributor to ESA "
                f"hyporesponsiveness. Review inflammation, blood loss, and iron prescription; "
                f"consider iron repletion when clinically appropriate."
            ),
            feature="tsat_mean",
            evidence="KDIGO 2021",
        ))

    if np.isfinite(ferritin) and ferritin < 200 and (not np.isfinite(tsat) or tsat >= 20):
        suggestions.append(dict(
            tier="supportive", priority=nxt(),
            title="Low Iron Stores",
            detail=(
                f"Ferritin = {ferritin:.0f} ng/mL suggests depleted iron stores in a hemodialysis "
                f"patient. Evaluate for occult blood loss and optimize iron therapy before ESA "
                f"dose escalation."
            ),
            feature="ferritin_mean",
            evidence="KDIGO 2021",
        ))

    if hif_f == 0 and risk_level in ("High", "Very High"):
        suggestions.append(dict(
            tier="supportive", priority=nxt(),
            title="Consider HIF-PHI as Alternative or Adjunct",
            detail=(
                "Not currently on HIF-PHI. In ESA-hyporesponsive patients, especially "
                "those with inflammation or functional iron deficiency, HIF-PHI may "
                "improve Hb response via iron-mobilizing and anti-inflammatory effects."
            ),
            feature="hif_use_flag",
            evidence="Locatelli et al. 2017; Expert opinion",
        ))

    if np.isfinite(hb) and hb < 100 and "hb" not in seen_domains:
        suggestions.append(dict(
            tier="supportive", priority=nxt(),
            title="Low Hemoglobin - Comprehensive Workup",
            detail=(
                f"Hb = {hb:.1f} g/L is below the 100-115 g/L target. Before increasing ESA, "
                f"rule out: iron deficiency (ferritin/TSAT), occult bleeding, hemolysis "
                f"(LDH/haptoglobin/reticulocyte), inflammatory suppression, recent "
                f"hospitalization."
            ),
            feature="hb",
            evidence="KDIGO 2021",
        ))

    suggestions.append(dict(
        tier="supportive", priority=nxt(),
        title="Follow-up and Reassessment",
        detail=(
            "Reassess hemoglobin, ESA dose, and ERI in 4-8 weeks after implementing "
            "the above interventions. Repeat this prediction with updated values to "
            "track risk trajectory."
        ),
        feature=None,
        evidence="Clinical best practice",
    ))

    return suggestions


# ---------------------------------------------------------------------------
# Main prediction entry point
# ---------------------------------------------------------------------------

def predict_case(values: Dict[str, Any]) -> Dict[str, Any]:
    """Full CDSS prediction pipeline: risk + phenotype + SHAP + recommendations."""
    assets = get_assets()

    df = build_input_dataframe(values)
    X_processed = assets.transform(df)
    prob = float(assets.xgb_model.predict_proba(X_processed)[0, 1])
    risk_level = assign_risk_level(prob)

    row = df.iloc[0].to_dict()
    pheno = assign_phenotype(row, assets.cluster_meta)
    shap_result = compute_shap(assets, df)
    suggestions = generate_suggestions(
        row, shap_result, pheno["assigned"], risk_level, prob
    )

    return {
        "risk_score": prob,
        "risk_level": risk_level,
        "risk_color": RISK_COLORS.get(risk_level, "#95a5a6"),
        "risk_description": RISK_DESCRIPTIONS.get(risk_level, ""),
        "phenotype": pheno["assigned"],
        "phenotype_short": pheno["assigned_short"],
        "phenotype_index": pheno["assigned_index"],
        "phenotype_description": pheno["description"],
        "phenotype_checklist": pheno["checklist"],
        "phenotype_distances": pheno["distances"],
        "shap": shap_result,
        "suggestions": suggestions,
        "input_values": values,
    }
