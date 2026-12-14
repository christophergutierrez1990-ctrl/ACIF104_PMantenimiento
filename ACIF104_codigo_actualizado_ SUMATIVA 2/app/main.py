
from pathlib import Path
from time import perf_counter
import json
from functools import lru_cache
import torch
from torch import nn
import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field

ROOT = Path(__file__).resolve().parents[1]
ART = ROOT/"resultados_nuevos"
FILES = ["modelo.pt", "preprocesador.joblib", "clases.json", "seleccion.json"]
app = FastAPI(title="ACIF104 - Recomendador académico de proveedores")
stats = {"requests":0,"errors":0,"total_latency_ms":0.0}
class Order(BaseModel):
    region: str
    familia: str
    actividad: str
    criticidad: str
    mantenimiento: str
    anio: int = Field(ge=1900,le=2100)

class Residual(nn.Module):
    def __init__(self, d, h, k):
        super().__init__()
        self.inp = nn.Linear(d, h)
        self.block = nn.Sequential(nn.Linear(h,h), nn.ReLU(), nn.Linear(h,h))
        self.out = nn.Linear(h,k)
    def forward(self,x):
        a = self.inp(x).relu()
        return self.out((a+self.block(a)).relu())

class Predictor:
    def __init__(self):
        self.classes_ = json.loads((ART/"clases.json").read_text())
        self.pre = joblib.load(ART/"preprocesador.joblib")
        cfg = json.loads((ART/"seleccion.json").read_text())["seleccion"]
        if cfg["modelo"] != "Residual":
            raise ValueError("Checkpoint no residual")
        state = torch.load(ART/"modelo.pt", map_location="cpu", weights_only=True)
        self.model = Residual(state["inp.weight"].shape[1], cfg["h"], len(self.classes_))
        self.model.load_state_dict(state)
        self.model.eval()
    def predict_proba(self,x):
        a = self.pre.transform(x)
        if hasattr(a,"toarray"):
            a = a.toarray()
        with torch.inference_mode():
            return self.model(torch.as_tensor(a,dtype=torch.float32)).softmax(1).numpy()

@lru_cache(maxsize=1)
def load_model():
    if not all((ART/f).is_file() for f in FILES):
        raise HTTPException(503,"Primero ejecute: python nuevos_experimentos.py")
    return Predictor()

def row(o):
    return {"Región":o.region,"Familia de activo":o.familia,"Actividad":o.actividad,"Criticidad":o.criticidad,"Tipo mantenimiento":o.mantenimiento,"Año fabricación equipo":o.anio}

@app.get("/",response_class=HTMLResponse)
def index():
    return (ROOT/"app/index.html").read_text(encoding="utf8")
@app.get("/health")
def health():
    try:
        load_model()
        return {"status":"ok","model_ready":True,"modelo":"Residual"}
    except Exception:
        return {"status":"model_unavailable","model_ready":False}
@app.get("/metrics")
def metrics():
    return {**stats,"mean_latency_ms":round(stats["total_latency_ms"]/max(stats["requests"],1),2)}
@app.post("/predict")
def predict(order:Order):
    t=perf_counter()
    stats["requests"]+=1
    try:
        model=load_model()
        x=pd.DataFrame([row(order)])
        p=model.predict_proba(x)[0]
        indices=p.argsort()[::-1][:3]
        top=[{"proveedor":str(model.classes_[i]),"probabilidad":round(float(p[i]),4)} for i in indices]
        best=int(indices[0])
        # Local reference perturbation; not SHAP and not causal.
        refs={"Región":"DESCONOCIDA","Familia de activo":"DESCONOCIDA","Actividad":"DESCONOCIDA","Criticidad":"DESCONOCIDA","Tipo mantenimiento":"DESCONOCIDA","Año fabricación equipo":2000}
        changes=[]
        for field in x.columns:
            changed=x.copy()
            changed[field]=refs[field]
            delta=float(p[best]-model.predict_proba(changed)[0,best])
            changes.append({"variable":field,"cambio_probabilidad":round(delta,4)})
        return {"modelo":"Residual","top3":top,"explicacion_aproximada":changes,"advertencia":"Datos sintéticos; explicación por perturbación, no SHAP ni causalidad.","latencia_ms":round((perf_counter()-t)*1000,2)}
    except Exception:
        stats["errors"]+=1
        raise
    finally:
        stats["total_latency_ms"]+=(perf_counter()-t)*1000
