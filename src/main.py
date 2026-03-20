import joblib
import numpy as np
import pandas as pd
from pathlib import Path
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from typing import Optional, Literal

# ── Rutas ──────────────────────────────────────────────────────────────────────
BASE_DIR      = Path(__file__).parent
MODELS_PATH   = BASE_DIR / "models"
MODEL_PATH    = MODELS_PATH / "lgbm_credit_risk.pkl"
FEATURES_PATH = MODELS_PATH / "feature_names.pkl"
ENCODER_PATH  = MODELS_PATH / "education_encoder.pkl"

# ── Cargar modelo al iniciar la API ───────────────────────────────────────────
model            = joblib.load(MODEL_PATH)
feature_names    = joblib.load(FEATURES_PATH)
education_encoder = joblib.load(ENCODER_PATH)

app = FastAPI(
    title="Credit Risk API",
    description="Modelo de predicción de default crediticio — Home Credit",
    version="1.0.0"
)

# ── Schema de entrada ──────────────────────────────────────────────────────────
class ClientData(BaseModel):
    AMT_INCOME_TOTAL    : float
    AMT_CREDIT          : float
    AMT_ANNUITY         : float
    DAYS_BIRTH          : int
    DAYS_EMPLOYED       : Optional[float] = None
    EXT_SOURCE_1        : Optional[float] = None
    EXT_SOURCE_2        : Optional[float] = None
    EXT_SOURCE_3        : Optional[float] = None
    CODE_GENDER         : Literal['F', 'M', 'XNA']
    NAME_EDUCATION_TYPE : Literal['Lower secondary', 'Secondary / secondary special', 'Incomplete higher', 'Higher education', 'Academic degree']
    NAME_CONTRACT_TYPE  : Literal['Cash loans', 'Revolving loans']
    FLAG_OWN_CAR        : Literal[0, 1]

# ── Mappings para cat.codes ────────────────────────────────────────────────────
gender_map   = {'F': 0, 'M': 1, 'XNA': 2}
contract_map = {'Cash loans': 0, 'Revolving loans': 1}

# ── Helpers ────────────────────────────────────────────────────────────────────
def build_features(data: ClientData) -> pd.DataFrame:
    d = data.dict()

    # Encoding de categóricas
    d['CODE_GENDER']         = gender_map[d['CODE_GENDER']]
    d['NAME_CONTRACT_TYPE']  = contract_map[d['NAME_CONTRACT_TYPE']]
    d['NAME_EDUCATION_TYPE'] = int(education_encoder.transform([d['NAME_EDUCATION_TYPE']])[0])

    # Corregir anomalía de DAYS_EMPLOYED
    if d['DAYS_EMPLOYED'] == 365243:
        d['DAYS_EMPLOYED'] = None

    # Ratios financieros
    d['CREDIT_INCOME_RATIO']  = d['AMT_CREDIT']  / (d['AMT_INCOME_TOTAL'] + 1)
    d['ANNUITY_INCOME_RATIO'] = d['AMT_ANNUITY'] / (d['AMT_INCOME_TOTAL'] + 1)
    d['CREDIT_TERM']          = d['AMT_ANNUITY'] / (d['AMT_CREDIT'] + 1)

    # Variables de tiempo
    d['AGE_YEARS']      = -d['DAYS_BIRTH'] / 365
    d['EMPLOYED_YEARS'] = -d['DAYS_EMPLOYED'] / 365 if d['DAYS_EMPLOYED'] else None
    d['IS_EMPLOYED']    = 1 if d['DAYS_EMPLOYED'] else 0

    # Construir dataframe
    df = pd.DataFrame([d])

    # Agregar columnas faltantes con 0
    for col in feature_names:
        if col not in df.columns:
            df[col] = 0

    # Ordenar columnas
    df = df[feature_names]

    return df


def get_recommendation(probability: float) -> dict:
    """Traduce la probabilidad a lenguaje de negocio."""
    if probability < 0.10:
        return {
            "recommendation": "APROBAR",
            "risk_level"    : "BAJO",
            "message"       : f"Probabilidad de default {probability*100:.1f}% — riesgo bajo, crédito recomendado"
        }
    elif probability < 0.25:
        return {
            "recommendation": "APROBAR",
            "risk_level"    : "MEDIO",
            "message"       : f"Probabilidad de default {probability*100:.1f}% — dentro del umbral aceptable"
        }
    elif probability < 0.50:
        return {
            "recommendation": "REVISAR",
            "risk_level"    : "ALTO",
            "message"       : f"Probabilidad de default {probability*100:.1f}% — requiere revisión manual"
        }
    else:
        return {
            "recommendation": "RECHAZAR",
            "risk_level"    : "CRÍTICO",
            "message"       : f"Probabilidad de default {probability*100:.1f}% — riesgo crítico, crédito no recomendado"
        }
    

@app.get("/health")
def health():
    return {
        "status" : "ok",
        "model"  : "lgbm_credit_risk",
        "version": "1.0.0"
    }


@app.post("/predict")
def predict(client: ClientData):
    try:
        df          = build_features(client)
        probability = float(model.predict_proba(df)[0][1])
        result      = get_recommendation(probability)

        return {
            "default_probability" : round(probability, 4),
            "recommendation"      : result["recommendation"],
            "risk_level"          : result["risk_level"],
            "message"             : result["message"]
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
    

@app.get("/metrics")
def metrics():
    return {
        "model"     : "LightGBM",
        "roc_auc"   : 0.7691,
        "precision" : 0.1745,
        "recall"    : 0.6866,
        "train_date": "2026-03-18",
        "n_features": len(feature_names)
    }