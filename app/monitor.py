"""Monitoreo local persistente, separado por versión de los artefactos."""
from collections import Counter
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4
import bisect
import hashlib
import json
import os
import sqlite3

from sklearn.metrics import f1_score
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
ART = ROOT / "resultados_nuevos"
WINDOW = 500
MIN_SAMPLE = 30
DRIFT_THRESHOLD = 0.20


def model_version():
    digest = hashlib.sha256()
    for name in ("modelo.pt", "preprocesador.joblib", "clases.json", "seleccion.json"):
        digest.update((ART / name).read_bytes())
    return digest.hexdigest()


def bucket(field, value, bins):
    if field == "anio":
        return str(bisect.bisect_right(bins, float(value)))
    return str(value)


def distribution(values):
    counts = Counter(values)
    return {key: count / len(values) for key, count in sorted(counts.items())} if values else {}


def total_variation(reference, observed):
    return 0.5 * sum(abs(reference.get(k, 0) - observed.get(k, 0)) for k in reference.keys() | observed.keys())


class Monitor:
    def __init__(self, path=None):
        self.path = Path(path or os.environ.get("ACIF104_MONITOR_DB", ROOT / "runtime/monitor.sqlite3"))
        self.version = model_version()
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.connection() as conn:
            conn.execute("""CREATE TABLE IF NOT EXISTS predictions (
                id TEXT PRIMARY KEY, created TEXT NOT NULL, version TEXT NOT NULL,
                inputs TEXT NOT NULL, top3 TEXT NOT NULL, latency REAL NOT NULL,
                actual TEXT, feedback_at TEXT)""")
            conn.execute("CREATE INDEX IF NOT EXISTS predictions_version ON predictions(version, created)")

    @contextmanager
    def connection(self):
        conn = sqlite3.connect(self.path, timeout=10)
        try:
            conn.row_factory = sqlite3.Row
            with conn:
                yield conn
        finally:
            conn.close()

    def record(self, inputs, top3, latency):
        request_id = str(uuid4())
        with self.connection() as conn:
            conn.execute("INSERT INTO predictions VALUES (?, ?, ?, ?, ?, ?, NULL, NULL)",
                         (request_id, datetime.now(timezone.utc).isoformat(), self.version,
                          json.dumps(inputs, ensure_ascii=False), json.dumps(top3), latency))
        return request_id

    def feedback(self, request_id, actual):
        with self.connection() as conn:
            row = conn.execute("SELECT actual FROM predictions WHERE id=? AND version=?",
                               (request_id, self.version)).fetchone()
            if row is None:
                return "missing"
            if row["actual"] is not None:
                return "duplicate"
            updated = conn.execute("UPDATE predictions SET actual=?, feedback_at=? WHERE id=? AND version=? AND actual IS NULL",
                                   (actual, datetime.now(timezone.utc).isoformat(), request_id, self.version))
            return "ok" if updated.rowcount else "duplicate"

    def summary(self, classes):
        with self.connection() as conn:
            rows = conn.execute("SELECT * FROM predictions WHERE version=? ORDER BY created DESC, id DESC LIMIT ?",
                                (self.version, WINDOW)).fetchall()
        n = len(rows)
        labeled = [r for r in rows if r["actual"] is not None]
        actual = [r["actual"] for r in labeled]
        ranks = [json.loads(r["top3"]) for r in labeled]
        pred = [r[0]["proveedor"] for r in ranks]
        m = len(labeled)
        performance = None
        if m:
            performance = {
                "accuracy": sum(a == p for a, p in zip(actual, pred)) / m,
                "top3": sum(a in [p["proveedor"] for p in rank] for a, rank in zip(actual, ranks)) / m,
                "f1_macro_18": float(f1_score(actual, pred, labels=classes, average="macro", zero_division=0)),
                "clases_observadas": len(set(actual)),
            }
        reference = json.loads((ART / "referencia_monitoreo.json").read_text(encoding="utf8"))
        if reference["version"] != self.version:
            raise ValueError("Referencia incompatible; regenerar con python generar_referencia.py")
        inputs = [json.loads(r["inputs"]) for r in rows]
        drift = {}
        for field, expected in reference["distribuciones"].items():
            observed = distribution([bucket(field, r[field], reference["bins_anio"]) for r in inputs])
            distance = total_variation(expected, observed) if n else None
            status = "sin_datos" if not n else ("muestra_insuficiente" if n < MIN_SAMPLE else
                     ("alerta" if distance >= DRIFT_THRESHOLD else "sin_alerta"))
            drift[field] = {"distancia_tv": distance, "estado": status}
        return {
            "version": self.version[:12], "ventana": WINDOW, "n": n, "n_etiquetadas": m,
            "cobertura_etiquetas": m / n if n else None,
            "rendimiento": performance, "rendimiento_estado": (
                "sin_etiquetas" if not m else "muestra_insuficiente" if m < MIN_SAMPLE else "informativo"),
            "deriva": drift, "umbral_tv": DRIFT_THRESHOLD, "min_muestra": MIN_SAMPLE,
            "latencia_p50_ms": float(np.percentile([r["latency"] for r in rows], 50)) if n else None,
            "latencia_p95_ms": float(np.percentile([r["latency"] for r in rows], 95)) if n else None,
            "advertencia": "La etiqueta es proveedor observado, no calidad contractual. Deriva marginal no demuestra caída de rendimiento."
        }
