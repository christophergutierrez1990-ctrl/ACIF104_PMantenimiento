# ACIF104 — Sumativa 2

Prototipo académico de recomendación de proveedores con datos sintéticos. No usar para asignaciones reales.

## Ejecución

Desde esta carpeta, con Python 3.13 (entorno experimental utilizado):

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
python -m uvicorn app.main:app --reload
```

Abrir http://127.0.0.1:8000. API: /docs, /predict, /health, /metrics.

El backend carga el checkpoint residual, preprocesador, clases y configuración de resultados_nuevos/. No requiere reentrenar si los archivos publicados están presentes. Reiniciar el servidor después de reentrenar. La interfaz muestra Top-3, puntuaciones y contribuciones por perturbación (no SHAP ni causalidad).

## Reproducción

- python train.py: MLP histórico.
- python experimentos.py: experimentos históricos en resultados/.
- python nuevos_experimentos.py: comparación de regresión logística, Random Forest, boosting, MLP, residual y atención tabular; búsqueda de hiperparámetros y balanceo en resultados_nuevos/.

Partición cronológica 70/15/15, seis predictores disponibles al crear la OT. Selección neuronal por F1 macro de validación y desempate por log loss. Red residual: 32 unidades, regularización 0,001, submuestreo, época seleccionada 24. F1 macro validación 63,02 %, prueba 61,86 %, Top-3 prueba 96,67 %. La prueba histórica ya fue consultada; no es evaluación externa independiente.

Ver [documentación experimental](README_experimentos.md). La integración residual está publicada en código; falta verificar su ejecución integral HTTP. No exponer a Internet sin autenticación. El monitoreo es en memoria y no mide calidad predictiva en producción.
