"""API de recomendación del modelo residual ya entrenado."""
from functools import lru_cache
from math import factorial
from pathlib import Path
from time import perf_counter
import json

import joblib
import pandas as pd
import torch
from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, ConfigDict, Field
from torch import nn
from app.monitor import Monitor

ROOT = Path(__file__).resolve().parents[1]
ART = ROOT / "resultados_nuevos"
FILES = ("modelo.pt", "preprocesador.joblib", "clases.json", "seleccion.json")
COLUMN_NAMES = {
    "region": "Región",
    "familia": "Familia de activo",
    "actividad": "Actividad",
    "criticidad": "Criticidad",
    "mantenimiento": "Tipo mantenimiento",
    "anio": "Año fabricación equipo",
}
app = FastAPI(title="ACIF104 - Recomendador académico de proveedores")
stats = {"requests": 0, "errors": 0, "total_latency_ms": 0.0}


class Order(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    region: str
    familia: str
    actividad: str
    criticidad: str
    mantenimiento: str
    anio: int = Field(ge=1900, le=2100)


class Feedback(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    id_prediccion: str
    proveedor_observado: str


class Residual(nn.Module):
    def __init__(self, d, h, k):
        super().__init__()
        self.inp = nn.Linear(d, h)
        self.block = nn.Sequential(nn.Linear(h, h), nn.ReLU(), nn.Linear(h, h))
        self.out = nn.Linear(h, k)

    def forward(self, x):
        hidden = self.inp(x).relu()
        return self.out((hidden + self.block(hidden)).relu())


class Predictor:
    def __init__(self):
        self.classes_ = json.loads((ART / "clases.json").read_text(encoding="utf8"))
        self.pre = joblib.load(ART / "preprocesador.joblib")
        config = json.loads((ART / "seleccion.json").read_text(encoding="utf8"))["seleccion"]
        if config["modelo"] != "Residual":
            raise ValueError("Checkpoint no residual")
        state = torch.load(ART / "modelo.pt", map_location="cpu", weights_only=True)
        self.model = Residual(state["inp.weight"].shape[1], config["h"], len(self.classes_))
        self.model.load_state_dict(state)
        self.model.eval()

        # Los dominios y la referencia se extraen del preprocesador ajustado.
        categorical = self.pre.named_transformers_["cat"]
        columns = next(cols for name, _, cols in self.pre.transformers_ if name == "cat")
        encoder = categorical.named_steps["onehot"]
        by_column = dict(zip(columns, encoder.categories_, strict=True))
        self.categories = {
            key: [str(value) for value in by_column[column]]
            for key, column in COLUMN_NAMES.items() if key != "anio"
        }
        self.reference = dict(zip(columns, categorical.named_steps["fill"].statistics_, strict=True))
        numeric = self.pre.named_transformers_["num"]
        self.reference[COLUMN_NAMES["anio"]] = float(numeric.named_steps["fill"].statistics_[0])

    def predict_proba(self, rows):
        features = self.pre.transform(rows)
        if hasattr(features, "toarray"):
            features = features.toarray()
        with torch.inference_mode():
            tensor = torch.as_tensor(features, dtype=torch.float32)
            return self.model(tensor).softmax(1).numpy()


@lru_cache(maxsize=1)
def load_model():
    if not all((ART / filename).is_file() for filename in FILES):
        raise HTTPException(503, "Primero ejecute: python nuevos_experimentos.py")
    return Predictor()


def validate_categories(order, categories):
    """Impide que OneHotEncoder ignore silenciosamente categorías desconocidas."""
    invalid = [
        {"campo": key, "valor": getattr(order, key), "permitidos": allowed}
        for key, allowed in categories.items() if getattr(order, key) not in allowed
    ]
    if invalid:
        raise HTTPException(422, detail={"mensaje": "Categoría fuera del entrenamiento", "campos": invalid})


def order_to_features(order):
    return {column: getattr(order, key) for key, column in COLUMN_NAMES.items()}


def explain_prediction(model, row, class_index):
    """Shapley exacto de referencia fija: 2^6 coaliciones, en un solo lote."""
    columns = list(row)
    n = len(columns)
    coalitions = [
        {col: row[col] if mask & (1 << i) else model.reference[col]
         for i, col in enumerate(columns)}
        for mask in range(1 << n)
    ]
    probabilities = model.predict_proba(pd.DataFrame(coalitions))[:, class_index]
    contributions = []
    for i, col in enumerate(columns):
        value = 0.0
        for mask in range(1 << n):
            if mask & (1 << i):
                continue
            size = mask.bit_count()
            weight = factorial(size) * factorial(n - size - 1) / factorial(n)
            value += weight * float(probabilities[mask | (1 << i)] - probabilities[mask])
        contributions.append({"variable": col, "cambio_probabilidad": round(value, 6)})
    return contributions, float(probabilities[0])


@app.get("/", response_class=HTMLResponse)
def index():
    return (ROOT / "app/index.html").read_text(encoding="utf8")


@app.get("/health")
def health():
    try:
        load_model()
        return {"status": "ok", "model_ready": True, "modelo": "Residual"}
    except Exception:
        raise HTTPException(503, "Modelo no disponible")


@app.get("/categories")
def categories():
    return load_model().categories


@app.get("/metrics")
def metrics():
    return {
        **stats,
        "mean_latency_ms": round(stats["total_latency_ms"] / max(stats["requests"], 1), 2),
    }


@app.get("/monitoring")
def monitoring():
    return Monitor().summary(load_model().classes_)


@app.get("/providers")
def providers():
    return load_model().classes_


@app.post("/feedback")
def feedback(data: Feedback):
    if data.proveedor_observado not in load_model().classes_:
        raise HTTPException(422, "Proveedor fuera del catálogo")
    status = Monitor().feedback(data.id_prediccion, data.proveedor_observado)
    if status == "missing":
        raise HTTPException(404, "Predicción no encontrada para esta versión")
    if status == "duplicate":
        raise HTTPException(409, "La predicción ya tiene una etiqueta")
    return {"status": "ok"}


@app.post("/predict")
def predict(order: Order):
    start = perf_counter()
    stats["requests"] += 1
    try:
        model = load_model()
        validate_categories(order, model.categories)
        row = order_to_features(order)
        probabilities = model.predict_proba(pd.DataFrame([row]))[0]
        indices = probabilities.argsort()[::-1][:3]
        top = [
            {"proveedor": str(model.classes_[i]), "probabilidad": round(float(probabilities[i]), 6)}
            for i in indices
        ]
        contributions, baseline = explain_prediction(model, row, int(indices[0]))
        latency = round((perf_counter() - start) * 1000, 2)
        request_id = Monitor().record(order.model_dump(), top, latency)
        return {
            "id_prediccion": request_id,
            "modelo": "Residual",
            "top3": top,
            "explicacion_aproximada": contributions,
            "metodo_explicacion": "Shapley exacto con referencia fija",
            "probabilidad_referencia": round(baseline, 6),
            "advertencia": "Datos sintéticos. Atribución de referencia fija, no causal ni SHAP condicional.",
            "latencia_ms": latency,
        }
    except Exception:
        stats["errors"] += 1
        raise
    finally:
        stats["total_latency_ms"] += (perf_counter() - start) * 1000
