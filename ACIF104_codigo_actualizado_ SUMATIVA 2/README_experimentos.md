# Reproducción experimental Sumativa 2

Desde esta carpeta ejecutar python experimentos.py (histórico) y python nuevos_experimentos.py (comparación, búsqueda y balanceo nuevos). Entorno experimental: Python 3.13, scikit-learn 1.8.0, torch 2.10.0 CPU. Dependencias en requirements.txt.

Selección entre arquitecturas neuronales por F1 macro de validación, desempate por log loss. El backend actualizado carga el checkpoint residual y su preprocesador y clases publicados en resultados_nuevos/. Reiniciar servidor tras reentrenar. Integración HTTP pendiente de prueba.

Latencias experimentales sobre datos preprocesados, no HTTP. La prueba histórica ya fue consultada. Los archivos de resultados_nuevos contienen métricas y curvas. El script histórico genera Shapley exacto con referencia única para la MLP histórica, no para el residual. El frontend usa perturbaciones, no SHAP.
