# ACIF104 — Avance Sumativa 3

Prototipo académico de recomendación de proveedores con datos sintéticos. No usar para asignaciones reales.

## Ejecución

Desde esta carpeta, en Python 3.12 (verificado en 3.12.16 CPU; la campaña original usó 3.13):

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# macOS/Linux: source .venv/bin/activate
pip install torch==2.10.0 --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
python -m uvicorn app.main:app --reload
```

Abrir http://127.0.0.1:8000. API: /docs, /categories, /predict, /health, /metrics.

El backend carga el checkpoint residual, el preprocesador, clases y configuración de resultados_nuevos/. No requiere reentrenar. Reiniciar después de reentrenar. El formulario carga cinco catálogos desde el OneHotEncoder ajustado; el backend rechaza categorías ajenas al entrenamiento con HTTP 422. La API conserva el Top-3 en JSON y calcula seis valores Shapley exactos (64 coaliciones, referencia fija: moda/mediana de entrenamiento); no son atribuciones causales ni SHAP condicional.

## Verificación

```bash
python -m unittest discover -s tests -v
python verificar_residual.py
```

Se verificaron seis pruebas de integración con TestClient sobre el checkpoint publicado: salud, catálogo, frontend, consulta válida y reconstrucción Shapley, año inválido, campos faltantes/adicionales y categorías desconocidas. La reevaluación reproduce las métricas de las 480 OT de prueba con tolerancia 1e-6, sin modificar pesos. El JSON de verificación incluye los primeros casos cronológicos válidos de acierto y error. Las latencias son mediciones locales ilustrativas, no pruebas de carga.

Las versiones directas se fijaron según el entorno de verificación; no constituyen un lock de todas las dependencias transitivas ni una instalación limpia comprobada en Windows.

## Reproducción

- python train.py: MLP histórico.
- python experimentos.py: experimentos históricos en resultados/.
- python nuevos_experimentos.py: comparación de tres modelos ML y tres arquitecturas neuronales, búsqueda y balanceo en resultados_nuevos/.

Partición cronológica 70/15/15, seis predictores disponibles al crear la OT. Selección neuronal por F1 macro de validación y desempate por log loss. Red residual: 43 entradas codificadas, 32 unidades, bloque residual de dos capas densas, 18 salidas; 4.114 parámetros. Regularización 0,001, submuestreo, época seleccionada 24. F1 macro validación 63,02 %, prueba 61,86 %, Top-3 prueba 96,67 %. La prueba histórica ya fue consultada; no es evaluación externa independiente.

Ver [documentación experimental](README_experimentos.md). No exponer a Internet sin autenticación. El monitoreo es en memoria y no mide calidad predictiva en producción.
