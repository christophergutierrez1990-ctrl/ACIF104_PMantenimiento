# ACIF104 — Sumativa 3: entrega final

Prototipo académico de recomendación de proveedores con datos sintéticos. No usar para asignaciones reales.

## Ejecución

Desde la raíz del repositorio, en Python 3.12 (verificado en 3.12.16 CPU; la campaña original usó 3.13):

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# macOS/Linux: source .venv/bin/activate
pip install torch==2.10.0 --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
python -m uvicorn app.main:app --reload
```

Abrir http://127.0.0.1:8000. API: /docs, /categories, /predict, /health, /metrics, /monitoring, /providers y /feedback.

El backend carga el checkpoint residual, el preprocesador, clases y configuración de resultados_nuevos/. No requiere reentrenar. Reiniciar después de reentrenar. El formulario carga cinco catálogos desde el OneHotEncoder ajustado; el backend rechaza categorías ajenas al entrenamiento con HTTP 422. La API conserva el Top-3 en JSON y calcula seis valores Shapley exactos (64 coaliciones, referencia fija: moda/mediana de entrenamiento); no son atribuciones causales ni SHAP condicional.

## Verificación

```bash
python -m unittest discover -s tests -v
python verificar_residual.py
python validar_monitoreo.py
python sensibilidad_epocas.py
```

Se verificaron ocho pruebas de integración con TestClient sobre el checkpoint publicado: salud, catálogo, frontend, consulta válida y reconstrucción Shapley, año inválido, campos faltantes/adicionales categorías desconocidas, retroalimentación persistente y alerta de deriva. La reevaluación reproduce las métricas de las 480 OT de prueba con tolerancia 1e-6, sin modificar pesos. El JSON de verificación incluye los primeros casos cronológicos válidos de acierto y error. Las latencias son mediciones locales ilustrativas, no pruebas de carga.

Las versiones directas se fijaron según el entorno de verificación; no constituyen un lock de todas las dependencias transitivas ni una instalación limpia comprobada en Windows.

## Reproducción

- python train.py: MLP histórico.
- python experimentos.py: experimentos históricos en resultados/.
- python nuevos_experimentos.py: comparación de tres modelos ML y tres arquitecturas neuronales, búsqueda y balanceo en resultados_nuevos/.

Partición cronológica 70/15/15, seis predictores disponibles al crear la OT. Selección neuronal por F1 macro de validación y desempate por log loss. Red residual: 43 entradas codificadas, 32 unidades, bloque residual de dos capas densas, 18 salidas; 4.114 parámetros. Regularización 0,001, submuestreo, época seleccionada 24. F1 macro validación 63,02 %, prueba 61,86 %, Top-3 prueba 96,67 %. La prueba histórica ya fue consultada; no es evaluación externa independiente.

Ver [documentación experimental](README_experimentos.md). No exponer a Internet sin autenticación. ## Monitoreo local
- SQLite en `runtime/monitor.sqlite3` (excluido de Git); se admite ruta alternativa con `ACIF104_MONITOR_DB`. Solo almacena atributos del formulario, ranking, ID aleatorio, versión, tiempos y etiqueta si se registra. No introducir información sensible.
- `POST /feedback` registra una única etiqueta observada por ID de predicción y versión. Sin etiquetas el desempeño no es calculable. Registrar el proveedor observado no certifica su idoneidad.
- `GET /monitoring` usa hasta 500 predicciones recientes por versión. Reporta cobertura de etiquetas, exactitud, Top-3, F1 macro de las 18 clases, p50/p95 y distancia de variación total (TV) entre distribuciones de entrada y entrenamiento. Umbral exploratorio 0,20; mínimo 30 observaciones. No es una prueba estadística ni garantiza detección de toda deriva.
- La referencia se construye con las primeras 2.240 OT cronológicas, modas/mediana ajustadas y cortes cuartílicos del año. `python generar_referencia.py` debe ejecutarse después de reentrenar y antes de iniciar el servicio. Una versión nueva no mezcla su historial con versiones anteriores.
- `python validar_monitoreo.py` reproduce 459 OT válidas de las 480 de prueba histórica, etiqueta mediante proveedor sintético registrado y escribe resultados agregados; usa una base temporal aislada. 21 se omiten por entradas incompletas/no válidas. No es evidencia de tráfico real.
- `python sensibilidad_epocas.py` repite entrenamiento residual con el presupuesto de 90 épocas y compara los máximos de validación a 30/60/90. No cambia el checkpoint ni consulta la prueba.
- Prototipo local sin autenticación. Antes de producción: control de acceso, política de retención, protección de datos, verificación de etiquetas y evaluación externa.

La carpeta raíz contiene la versión vigente; las versiones previas se conservan en el historial Git y en la rama mejoras-sumativa-3. Los archivos históricos de MLP se mantienen únicamente para reproducir la primera campaña.
