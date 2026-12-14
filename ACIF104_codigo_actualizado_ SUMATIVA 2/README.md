# ACIF104 — Recomendación académica de proveedores

Prototipo de apoyo a la asignación de órdenes de trabajo. **Los datos son sintéticos**; no usar para asignaciones reales.

## Ejecutar (Python 3.10 o superior)

```bash
python -m venv .venv
# Windows: .venv\\Scripts\\activate
# macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
python train.py
python -m uvicorn app.main:app --reload
```

Abrir http://127.0.0.1:8000 y probar el formulario. API interactiva: http://127.0.0.1:8000/docs

Rutas: `POST /predict`, `GET /health`, `GET /metrics`.

## CRISP-DM

Comprensión del negocio: sugerir proveedores, no asignar automáticamente.
Comprensión de datos: archivo Excel sintético (hoja `Listado OT`).
Preparación: seis predictores disponibles al crear la OT; evitar fuga desde estado, fechas de cierre y costos.
Modelado: MLP con 32 neuronas, sobremuestreo exclusivo en entrenamiento.
Evaluación: división temporal 70/15/15 y métricas en `models/metrics.json` después del entrenamiento.
Despliegue: FastAPI y formulario HTML local.

**Importante:** los resultados al reentrenar pueden diferir de los publicados en el informe anterior. Este código es una reconstrucción reproducible, no una copia del código experimental original. La explicación por perturbación no equivale a SHAP. El monitoreo mide uso y errores, no calidad predictiva en producción. No exponer el servidor a Internet sin autenticación.


## Experimentos de revisión
Ejecutar `python experimentos.py`. Resultados en `resultados/`. Las tres redes comparadas son MLP de distinta profundidad; no se implementan atención ni residual.
