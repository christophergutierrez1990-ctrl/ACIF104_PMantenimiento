"""Reproducción sintética cronológica, en base temporal aislada, no tráfico real."""
import json
import os
from tempfile import TemporaryDirectory
from fastapi.testclient import TestClient
from app.main import app, load_model, COLUMN_NAMES, ART
from generar_referencia import read_data


def main():
    data = read_data()
    test = data.iloc[int(len(data)*.85):]
    model = load_model()
    client = TestClient(app)
    omitted = 0
    for _, row in test.iterrows():
        if row[list(COLUMN_NAMES.values())].isna().any():
            omitted += 1
            continue
        order = {k: str(row[v]) if k != "anio" else int(row[v]) for k,v in COLUMN_NAMES.items()}
        if any(order[k] not in values for k,values in model.categories.items()):
            omitted += 1
            continue
        response = client.post("/predict", json=order)
        response.raise_for_status()
        feedback = client.post("/feedback", json={"id_prediccion":response.json()["id_prediccion"],
                                "proveedor_observado": str(row["Proveedor"])})
        feedback.raise_for_status()
    result = client.get("/monitoring").json()
    # La ventana y etiquetas son sintéticas; no se guarda el tráfico ni la base.
    result["origen"] = "Reproducción de prueba histórica sintética; no producción"
    result["omitidas"] = omitted
    group_cols = ["Región", "Familia de activo", "Actividad"]
    groups = data.groupby(group_cols, dropna=False)["Proveedor"].agg(["size", "nunique"])
    ambiguous = groups[groups["nunique"] > 1]
    result["dimensionamiento_sintetico"] = {
        "ordenes":len(data), "proveedores":int(data["Proveedor"].nunique()),
        "combinaciones":len(groups), "combinaciones_con_multiples_proveedores":len(ambiguous),
        "ordenes_en_combinaciones_multiples":int(ambiguous["size"].sum()),
        "nota":"Multiplicidad histórica sintética, no error ni tiempo de asignación real."
    }
    (ART/"monitoreo_prueba.json").write_text(json.dumps(result,ensure_ascii=False,indent=2), encoding="utf8")
    print(json.dumps(result,ensure_ascii=False,indent=2))


if __name__ == "__main__":
    with TemporaryDirectory() as temp:
        os.environ["ACIF104_MONITOR_DB"] = temp+"/replay.sqlite3"
        main()
