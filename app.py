# app.py
import os
import json
from typing import List, Optional
from fastapi import FastAPI, HTTPException
from fastapi.params import Body
from pydantic import BaseModel, Field
import numpy as np
import pandas as pd
import joblib
from typing import List, Optional
from fastapi import FastAPI, HTTPException, Query

# ============ Pydantic modelleri (istek/yanıt şeması) ============

class Leg(BaseModel):
    order: Optional[int] = None
    serviceId: Optional[int] = None
    serviceCode: Optional[str] = None
    companyName: str
    companyMode: str  # "Bus" | "Train" | "Air"
    originCity: str
    destCity: str
    originStation: Optional[str] = None
    destStation: Optional[str] = None
    departure: Optional[str] = None
    arrival: Optional[str] = None
    seatTypeName: Optional[str] = None
    price: float

class Itinerary(BaseModel):
    itineraryId: int = Field(..., alias="itineraryId")
    summary: Optional[str] = None
    totalLegs: Optional[int] = None
    totalDuration: Optional[str] = None  # "HH:MM:SS"
    legs: List[Leg]

class RerankRequest(BaseModel):
    itineraries: List[Itinerary]
    top_k: Optional[int] = None  # sadece ilk k sonucu dönmek istersen
    label: Optional[str] = "clicked"  # şimdilik bilgilendirme amaçlı

class RankedItem(BaseModel):
    itineraryId: int
    score: float
    rank: int

class RerankResponse(BaseModel):
    ranked: List[RankedItem]
    count: int

# ============ Model yükleme ============

MODEL_PATH = os.getenv("MODEL_PATH", "models/rerank_clicked_lgbm_ohe.pkl")
_model = None

def _load_model():
    global _model
    if _model is None:
        _model = joblib.load(MODEL_PATH)
    return _model

# ============ Feature engineering ============

FEATURE_ORDER = [
    "origin_city","dest_city","origin_station","dest_station",
    "company_name","company_mode",
    "total_price","total_duration_min","total_legs","price_per_min",
]

def _duration_to_minutes(hhmmss: Optional[str]) -> float:
    if not hhmmss:
        return np.nan
    try:
        h, m, s = map(int, hhmmss.split(":"))
        return h*60 + m + s/60.0
    except Exception:
        return np.nan

def _flatten_response(itins: List[Itinerary]) -> pd.DataFrame:
    rows = []
    for it in itins:
        if not it.legs:
            continue
        first = it.legs[0]
        total_legs = it.totalLegs if it.totalLegs is not None else len(it.legs)
        # süreden dakika
        total_duration_min = _duration_to_minutes(it.totalDuration)
        # toplam fiyat
        total_price = float(sum(l.price for l in it.legs))

        rows.append({
            "itinerary_id": it.itineraryId,
            "origin_city": first.originCity,
            "dest_city": first.destCity,
            "origin_station": first.originStation or "",
            "dest_station": first.destStation or "",
            "company_name": first.companyName,
            "company_mode": first.companyMode,
            "total_price": total_price,
            "total_duration_min": total_duration_min,
            "total_legs": total_legs,
        })
    df = pd.DataFrame(rows)
    if df.empty:
        return df
    # türetilmiş
    df["price_per_min"] = df["total_price"] / (1.0 + df["total_duration_min"].clip(lower=1.0))
    return df

# ============ FastAPI app ============

app = FastAPI(title="GoBest Rerank API", version="1.0.0")

@app.on_event("startup")
def startup_event():
    try:
        _load_model()
        print(f"✅ Model yüklendi: {MODEL_PATH}")
    except Exception as e:
        print(f"❌ Model yüklenemedi: {e}")

@app.get("/health")
def health():
    ok = _model is not None
    return {"ok": ok, "model_path": MODEL_PATH}

@app.post(
    "/rerank",
    tags=["ranking"],
    summary="Ham itinerary listesi için rerank",
    description="Body'de direkt itinerary listesi bekler. top_k ve label query param olarak verilebilir.",
)
def rerank(
    itineraries: List[Itinerary] = Body(..., embed=False),  # <<< ÖNEMLİ: embed=False
    top_k: Optional[int] = Query(None),          # <<< QUERY: ?top_k=10
    label: Optional[str] = Query("clicked"),     # <<< QUERY: ?label=booked (şimdilik bilgilendirme amaçlı)
    ):
    if not itineraries:
        raise HTTPException(status_code=400, detail="No itineraries provided")

    model = _load_model()
    df = _flatten_response(itineraries)
    if df.empty:
        raise HTTPException(status_code=400, detail="No valid itineraries to score")

    try:
        X = df[FEATURE_ORDER]
    except KeyError as e:
        raise HTTPException(status_code=400, detail=f"Missing required feature(s): {e}")

    try:
        scores = model.predict_proba(X)[:, 1]
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Scoring error: {e}")

    df_out = df.copy()
    df_out["score"] = scores
    df_out = df_out.sort_values("score", ascending=False).reset_index(drop=True)

    k = top_k if (top_k and top_k > 0) else len(df_out)
    df_out = df_out.head(k)

    return {
        "ranked": [
            {"itineraryId": int(r.itinerary_id), "score": float(r.score), "rank": i+1}
            for i, r in enumerate(df_out.itertuples(index=False))
        ],
        "count": int(len(df_out))
    }