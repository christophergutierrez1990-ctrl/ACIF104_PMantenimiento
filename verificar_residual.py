"""Reevalúa el checkpoint publicado, sin entrenar ni modificar sus pesos."""
import json
import math
import os
from tempfile import TemporaryDirectory
from pathlib import Path

import numpy as np
import pandas as pd
from fastapi.testclient import TestClient
from sklearn.metrics import accuracy_score, f1_score, recall_score, precision_score, top_k_accuracy_score, log_loss

from app.main import app, load_model, COLUMN_NAMES


def main():
    root = Path(__file__).resolve().parent
    data = pd.read_excel(root / "data/ordenes_sinteticas.xlsx", sheet_name="Listado OT")
    data["Fecha creación"] = pd.to_datetime(data["Fecha creación"], errors="coerce")
    data = data.dropna(subset=["Fecha creación", "Proveedor"]).sort_values("Fecha creación").reset_index(drop=True)
    test = data.iloc[int(len(data) * .85):]
    model = load_model()
    probabilities = model.predict_proba(test[list(COLUMN_NAMES.values())])
    predicted = np.asarray(model.classes_)[probabilities.argmax(axis=1)]
    actual = test["Proveedor"].to_numpy()
    scores = {
        "accuracy": accuracy_score(actual, predicted),
        "f1": f1_score(actual, predicted, average="macro", zero_division=0),
        "recall": recall_score(actual, predicted, average="macro", zero_division=0),
        "precision": precision_score(actual, predicted, average="macro", zero_division=0),
        "top3": top_k_accuracy_score(actual, probabilities, k=3, labels=model.classes_),
        "logloss": log_loss(actual, probabilities, labels=model.classes_),
    }
    published = json.loads((root / "resultados_nuevos/seleccion.json").read_text(encoding="utf8"))["prueba"]
    for key, score in scores.items():
        assert math.isclose(score, published[key], abs_tol=1e-6), (key, score, published[key])

    # Selección reproducible: primer acierto y primer error cronológicos con entradas válidas.
    examples = {}
    client = TestClient(app)
    for position, (_, row) in enumerate(test.iterrows()):
        group = "acierto" if actual[position] == predicted[position] else "error"
        if group in examples or row[list(COLUMN_NAMES.values())].isna().any():
            continue
        order = {key: str(row[column]) if key != "anio" else int(row[column])
                 for key, column in COLUMN_NAMES.items()}
        if any(order[key] not in values for key, values in model.categories.items()):
            continue
        if not 1900 <= order["anio"] <= 2100:
            continue
        response = client.post("/predict", json=order)
        response.raise_for_status()
        result = response.json()
        assert result["top3"][0]["proveedor"] == predicted[position]
        examples[group] = {"orden": order, "proveedor_registrado": actual[position], "resultado": result}
        if len(examples) == 2:
            break
    assert len(examples) == 2
    result = {"n_prueba": len(test), "metricas": scores, "casos": examples}
    output = root / "resultados_nuevos/verificacion_sumativa3.json"
    output.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf8")
    print(output.read_text(encoding="utf8"))


if __name__ == "__main__":
    with TemporaryDirectory() as temp:
        os.environ["ACIF104_MONITOR_DB"] = temp + "/verification.sqlite3"
        main()
