# Test 8 — Diagnóstico de Fuga de Información y Referencia Física (Unidad 4)

Repositorio de la entrega del **Test 8** del curso *Herramientas Computacionales* (Departamento de Ingeniería en Obras Civiles, USACH).  
El proyecto audita un flujo defectuoso de modelamiento predictivo de flechas en vigas (`pipeline_para_auditar.py`), implementa una versión corregida con controles ejecutables (`pipeline_corregido.py`) y contrasta los resultados con un baseline físico de Euler–Bernoulli independiente de las etiquetas.

## Descripción de los datos
* **Archivo:** `datos_vigas_test08.csv`
* **Estructura:** 60 observaciones correspondientes a **12 vigas** (`beam_id`: `V000`–`V011`) × **5 casos de carga** (`case_id`: `C01`–`C05`).
* **Variables y unidades:** $L, b, h$ $[\text{m}]$, $E$ $[\text{Pa}]$, $P$ $[\text{N}]$, $\nu = 0.2$ (adimensional) y flecha objetivo `delta_mm` $[\text{mm}]$.
* **Origen:** datos sintéticos analíticos con deformación por cortante (`sintetico_analitico_con_cortante`); no representan simulaciones MAPDL.

## Problemas diagnosticados y correcciones

| Riesgo detectado | Causa en `pipeline_para_auditar.py` | Corrección en `pipeline_corregido.py` |
| :--- | :--- | :--- |
| **1. Fuga por grupo** | `train_test_split` divide por filas al azar; **8/8 vigas de test (100%)** aparecen también en train. | Partición agrupada por `beam_id` con `GroupShuffleSplit` (9 train / 3 test) y `assert train_beams.isdisjoint(test_beams)`. |
| **2. Fuga de preprocesamiento** | `StandardScaler().fit_transform(X)` se ajusta sobre las 60 filas antes de dividir. | `StandardScaler` dentro de `sklearn.pipeline.Pipeline`, ajustado solo en `X_train` y verificado con `np.allclose`. |
| **3. Falta de referencia física y controles** | Sin aserciones de integridad ni contraste con teoría física sin uso de `y`. | Controles de esquema/positividad, `GroupKFold` en train y baseline físico Euler–Bernoulli independiente de `delta_mm`. |

## Estructura del repositorio

```text
.
├── datos_vigas_test08.csv          # Datos sintéticos de entrada
├── pipeline_para_auditar.py        # Script original defectuoso (referencia)
├── pipeline_corregido.py           # Script corregido con controles verificables
├── T08_ApellidoNombre.tex          # Fuente LaTeX del informe técnico (1–2 págs.)
└── salidas/
    ├── verificacion_controles.txt  # Log reproducible de controles y versiones
    └── resumen_metricas.csv        # Tabla comparativa de desempeño
