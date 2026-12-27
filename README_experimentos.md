# Reproducción experimental — Sumativas 2 y 3

Desde esta carpeta ejecutar python experimentos.py (histórico) y python nuevos_experimentos.py (segunda campaña). La campaña original utilizó Python 3.13, scikit-learn 1.8.0 y torch 2.10.0 CPU; el checkpoint y las pruebas de la aplicación se reevaluaron con Python 3.12.16 CPU y las versiones directas fijadas en requirements.txt.

Selección entre arquitecturas neuronales por F1 macro de validación y desempate por log loss. El backend carga el checkpoint residual publicado. Reiniciar servidor tras reentrenar. No se modificaron pesos ni resultados históricos en este avance.

Ejecutar python verificar_residual.py para volver a inferir sobre las 480 OT de prueba, contrastar las métricas publicadas y exportar dos casos válidos (primer acierto y primer error cronológicos) a resultados_nuevos/verificacion_sumativa3.json. Los casos incluyen Top-3 y Shapley exacto del residual, con referencia única construida a partir de las modas y mediana del preprocesador. El script histórico genera explicaciones de la MLP y se conserva solo como antecedente.

Las latencias experimentales son sobre datos preprocesados, no HTTP bajo carga. Las latencias de los casos son ilustrativas. La prueba histórica ya fue consultada y no constituye evaluación externa independiente. El detalle por proveedor está en resultados_nuevos/prueba_por_proveedor.csv; la comparación de balanceo está en balanceo_por_proveedor.csv.

Sumativa 3: ejecutar python generar_referencia.py tras reentrenar; python validar_monitoreo.py reproduce la prueba válida en SQLite temporal y calcula deriva marginal; python sensibilidad_epocas.py compara 30/60/90 épocas sin reemplazar el modelo. Las ocho pruebas se ejecutan con python -m unittest discover -s tests -v.
