"""Construye la referencia exclusivamente desde el 70 % cronológico de entrenamiento."""
import json
import pandas as pd
from app.main import ROOT, ART, COLUMN_NAMES, load_model
from app.monitor import bucket, distribution, model_version


def read_data():
    data = pd.read_excel(ROOT / "data/ordenes_sinteticas.xlsx", sheet_name="Listado OT")
    data["Fecha creación"] = pd.to_datetime(data["Fecha creación"], errors="coerce")
    return data.dropna(subset=["Fecha creación", "Proveedor"]).sort_values("Fecha creación").reset_index(drop=True)


def make_reference():
    data = read_data()
    train = data.iloc[:int(len(data)*.7)]
    model = load_model()
    values = {key: train[col].fillna(model.reference[col]).tolist() for key, col in COLUMN_NAMES.items()}
    bins = sorted(set(float(v) for v in pd.Series(values["anio"]).quantile([.25,.5,.75])))
    ref = {"version": model_version(), "n_entrenamiento": len(train), "bins_anio": bins,
           "distribuciones": {key: distribution([bucket(key, v, bins) for v in arr])
                               for key, arr in values.items()}}
    (ART / "referencia_monitoreo.json").write_text(json.dumps(ref, ensure_ascii=False, indent=2), encoding="utf8")
    return ref


if __name__ == "__main__":
    print(json.dumps(make_reference(), ensure_ascii=False, indent=2))
