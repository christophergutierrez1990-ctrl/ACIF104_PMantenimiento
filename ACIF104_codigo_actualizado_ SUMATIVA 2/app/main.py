
from pathlib import Path
from time import perf_counter
import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field

ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = ROOT/"models/model.joblib"
app = FastAPI(title="ACIF104 - Recomendador académico de proveedores")
stats = {"requests":0,"errors":0,"total_latency_ms":0.0}
class Order(BaseModel):
    region: str
    familia: str
    actividad: str
    criticidad: str
    mantenimiento: str
    anio: int = Field(ge=1900,le=2100)

def load_model():
    if not MODEL_PATH.exists():
        raise HTTPException(503,"Primero ejecute: python train.py")
    return joblib.load(MODEL_PATH)

def row(o):
    return {"Región":o.region,"Familia de activo":o.familia,"Actividad":o.actividad,"Criticidad":o.criticidad,"Tipo mantenimiento":o.mantenimiento,"Año fabricación equipo":o.anio}

@app.get("/",response_class=HTMLResponse)
def index():
    return (ROOT/"app/index.html").read_text(encoding="utf8")
@app.get("/health")
def health():
    return {"status":"ok" if MODEL_PATH.exists() else "model_missing","model_ready":MODEL_PATH.exists()}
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
        return {"top3":top,"explicacion_aproximada":changes,"advertencia":"Datos sintéticos; explicación por perturbación, no SHAP ni causalidad.","latencia_ms":round((perf_counter()-t)*1000,2)}
    except Exception:
        stats["errors"]+=1
        raise
    finally:
        stats["total_latency_ms"]+=(perf_counter()-t)*1000
