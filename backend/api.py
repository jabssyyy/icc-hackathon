from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
import joblib
import numpy as np
import pandas as pd
import os
import sys
from scipy.stats import norm

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from backend.model.ebm_visualizations import (
    predict,
    get_global_feature_contributions,
    sample_one_record_from_processed,
)

app = FastAPI(title="Athlete Readiness API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:3000", "http://localhost:3001"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ── Load model bundle ──────────────────────────────────────────────────────────
BUNDLE_PATH = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "ebm_2.joblib"
)
bundle = joblib.load(BUNDLE_PATH)
model       = bundle["model"]
X_train     = bundle["X_train"]      # already-processed (standardised) DataFrame
ebm_global  = bundle["ebm_global"]

# All column names in the processed training set
ALL_COLS = list(X_train.columns)

# The 6 key sensor features we surface in the UI
FEATURES = [
    "num__ACC_acc_mean_x",
    "num__ACC_acc_activity_frac",
    "num__BVP_hr_median_bpm",
    "num__BVP_hr_std_bpm",
    "num__EDA_eda_median",
    "num__EDA_eda_shannon_entropy",
]

FEATURE_LABELS = [
    "ACC mean_x", "ACC activity_frac",
    "BVP hr_median_bpm", "BVP hr_std_bpm",
    "EDA median", "EDA shannon_entropy",
]

DOMAIN_ORDER = [
    "Sleep Quality", "Cardiovascular Fitness", "Autonomic Stress",
    "Musculoskeletal Movement", "Cognitive State", "Respiration Efficiency",
]

DOMAIN_FEATURE_MAP: dict = {
    "Sleep Quality":            "num__EDA_eda_median",
    "Cardiovascular Fitness":   "num__BVP_hr_median_bpm",
    "Autonomic Stress":         "num__EDA_eda_shannon_entropy",
    "Musculoskeletal Movement": ["num__ACC_acc_mean_x", "num__ACC_acc_activity_frac"],
    "Cognitive State":          "num__EDA_eda_shannon_entropy",
    "Respiration Efficiency":   "num__BVP_hr_std_bpm",
}

SCALE = 100_000

# Pre-compute global benchmark once
GLOBAL_CONTRIBS = get_global_feature_contributions(ebm_global, FEATURES, agg="mean_abs")


# ── Helpers ────────────────────────────────────────────────────────────────────
def _build_dashboard_response(row: pd.Series, participant: str = "sim") -> dict:
    """Run the EBM on a processed row and return the full dashboard payload."""
    result        = predict(model, row, feature_names=FEATURES)
    local_contribs = result["contributions"]
    readiness_pct  = round(float(result["prediction"]) * 100, 2)

    you_data       = [round(local_contribs.get(f, 0) * 100, 4) for f in FEATURES]
    benchmark_data = [round(GLOBAL_CONTRIBS.get(f, 0) * 100, 4) for f in FEATURES]

    domain_scores = []
    for domain in DOMAIN_ORDER:
        feat = DOMAIN_FEATURE_MAP[domain]
        if isinstance(feat, list):
            score = float(np.mean([abs(local_contribs.get(f, 0)) for f in feat])) * SCALE
        else:
            score = abs(local_contribs.get(feat, 0)) * SCALE
        domain_scores.append(round(score, 1))

    return {
        "readiness": readiness_pct,
        "target": 85.0,
        "participant": participant,
        "features": {
            "labels":     FEATURE_LABELS,
            "you":        you_data,
            "benchmark":  benchmark_data,
        },
        "domains": {
            "labels":  DOMAIN_ORDER,
            "scores":  domain_scores,
        },
        "agent_insight": {
            "text": (
                "The pattern of suppressed HRV and breathing variability in your data matches "
                "findings in endurance physiology showing that these markers reflect both "
                "cardiovascular and respiratory load, and that female athletes often show "
                "distinct ventilatory control dynamics during training. Evidence from recent "
                "meta-analyses supports tailoring aerobic conditioning using HRV patterns to "
                "optimize VO\u2082max development and recovery, and integrating intentional "
                "recovery methods like HRV biofeedback can further improve cardiovascular readiness."
            ),
            "source": "PubMed",
            "url": "https://doi.org/10.3389/fphys.2021.689920",
        },
    }


# ── Pydantic input model for /api/simulate ────────────────────────────────────
class SimulateInput(BaseModel):
    """
    Each parameter is a 0–100 percentile representing where this athlete
    sits in the population for that metric.
    50 = population average, 75 = top quarter, 25 = bottom quarter.
    """
    movement_consistency: float = Field(50, ge=0, le=100,
        description="Lateral acceleration stability (ACC mean_x percentile)")
    activity_level:       float = Field(50, ge=0, le=100,
        description="Physical activity fraction (ACC activity_frac percentile)")
    heart_rate:           float = Field(50, ge=0, le=100,
        description="Median heart rate (BVP hr_median_bpm percentile)")
    heart_rate_variability: float = Field(50, ge=0, le=100,
        description="Heart rate variability std (BVP hr_std_bpm percentile)")
    skin_conductance:     float = Field(50, ge=0, le=100,
        description="EDA baseline level (EDA median percentile)")
    cognitive_load:       float = Field(50, ge=0, le=100,
        description="EDA signal complexity / cognitive load (EDA shannon entropy percentile)")


def _percentile_to_zscore(p: float) -> float:
    """Convert a 0–100 percentile to a z-score, clamped to [-3, 3]."""
    p_clamped = max(0.5, min(99.5, p))   # avoid ±inf at boundaries
    return float(norm.ppf(p_clamped / 100.0))


# ── Routes ─────────────────────────────────────────────────────────────────────
@app.get("/api/dashboard")
def get_dashboard(random_state: int = 7):
    """Return dashboard data for a sampled training participant."""
    idx, row = sample_one_record_from_processed(X_train, random_state=random_state)
    return _build_dashboard_response(row, participant=str(idx))


@app.post("/api/simulate")
def simulate(params: SimulateInput):
    """
    Build a synthetic athlete row from percentile inputs and run the EBM on it.

    Strategy:
      - Start from a zero-vector (all processed features = 0 ≈ population mean).
      - Map each slider percentile → z-score and overwrite the corresponding
        standardised feature column.
      - Pass the synthetic row through the already-fitted EBM (no re-preprocessing
        needed because X_train is already standardised).
    """
    # Start at population mean (z = 0 for every feature)
    row_dict = {col: 0.0 for col in ALL_COLS}

    # Overwrite the 6 key features with the user's percentile-derived z-scores
    mapping = {
        "num__ACC_acc_mean_x":          params.movement_consistency,
        "num__ACC_acc_activity_frac":    params.activity_level,
        "num__BVP_hr_median_bpm":        params.heart_rate,
        "num__BVP_hr_std_bpm":           params.heart_rate_variability,
        "num__EDA_eda_median":           params.skin_conductance,
        "num__EDA_eda_shannon_entropy":  params.cognitive_load,
    }
    for feat, percentile in mapping.items():
        if feat in row_dict:
            row_dict[feat] = _percentile_to_zscore(percentile)

    row = pd.Series(row_dict)
    return _build_dashboard_response(row, participant="simulated")
