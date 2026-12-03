#!/usr/bin/env python3
"""
Test 8 — Diagnóstico de fuga de información y referencia física (Unidad 4)
Script corregido y auditable para predicción de flecha en vigas nuevas.
"""

import os
import sys
import platform
import numpy as np
import pandas as pd
import sklearn
from sklearn.model_selection import train_test_split, GroupShuffleSplit, GroupKFold, cross_validate
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import Ridge
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, root_mean_squared_error, r2_score

# Configuración reproducible
DATA_PATH = "datos_vigas_test08.csv"
OUTPUT_DIR = "salidas"
RANDOM_STATE = 7
TEST_SIZE = 0.25  # 3 de 12 vigas en test (25%), 9 vigas en train (75%)
FEATURES = ["L_m", "b_m", "h_m", "E_Pa", "P_N"]
TARGET = "delta_mm"
GROUP_COL = "beam_id"


def euler_bernoulli_cantilever_mm(df_subset: pd.DataFrame) -> np.ndarray:
    """
    Baseline físico Euler-Bernoulli para viga en voladizo con carga puntual P en el extremo.
    Independiente de las etiquetas y (sin ajuste sobre delta_mm).

    Unidades de entrada:
        L_m [m], b_m [m], h_m [m], E_Pa [Pa = N/m^2], P_N [N]
    Cálculo:
        I = b * h^3 / 12 [m^4]
        delta_m = (P * L^3) / (3 * E * I) [m]
        delta_mm = delta_m * 1000 [mm]
    """
    I_m4 = df_subset["b_m"].to_numpy() * (df_subset["h_m"].to_numpy() ** 3) / 12.0
    delta_m = (
        df_subset["P_N"].to_numpy()
        * (df_subset["L_m"].to_numpy() ** 3)
        / (3.0 * df_subset["E_Pa"].to_numpy() * I_m4)
    )
    return delta_m * 1000.0


def evaluate_predictions(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    return {
        "MAE_mm": float(mean_absolute_error(y_true, y_pred)),
        "RMSE_mm": float(root_mean_squared_error(y_true, y_pred)),
        "R2": float(r2_score(y_true, y_pred)),
        "Bias_medio_mm": float(np.mean(y_pred - y_true)),
    }


def audit_defective_pipeline(df: pd.DataFrame) -> dict:
    """Reproduce exactamente la lógica defectuosa de pipeline_para_auditar.py para cuantificar la fuga."""
    X_all = df[FEATURES].to_numpy()
    y_all = df[TARGET].to_numpy()

    # DEFECTO 1: Escalamiento antes de dividir (fuga de preprocesamiento)
    scaler_bad = StandardScaler()
    X_scaled_bad = scaler_bad.fit_transform(X_all)

    # DEFECTO 2: Partición aleatoria por filas ignorando beam_id (fuga por grupo)
    idx_all = np.arange(len(df))
    idx_tr, idx_te = train_test_split(idx_all, test_size=0.2, random_state=RANDOM_STATE)

    train_beams = set(df.iloc[idx_tr][GROUP_COL])
    test_beams = set(df.iloc[idx_te][GROUP_COL])
    overlap = train_beams & test_beams

    # Modelos ilustrativos sobre partición defectuosa
    ridge_bad = Ridge(alpha=1.0).fit(X_scaled_bad[idx_tr], y_all[idx_tr])
    rf_bad = RandomForestRegressor(n_estimators=200, random_state=RANDOM_STATE).fit(
        X_scaled_bad[idx_tr], y_all[idx_tr]
    )

    return {
        "n_train_rows": len(idx_tr),
        "n_test_rows": len(idx_te),
        "train_beams": sorted(train_beams),
        "test_beams": sorted(test_beams),
        "overlap_beams": sorted(overlap),
        "overlap_ratio_test": len(overlap) / len(test_beams),
        "scaler_mean_all": scaler_bad.mean_,
        "scaler_scale_all": scaler_bad.scale_,
        "ridge_metrics": evaluate_predictions(y_all[idx_te], ridge_bad.predict(X_scaled_bad[idx_te])),
        "rf_metrics": evaluate_predictions(y_all[idx_te], rf_bad.predict(X_scaled_bad[idx_te])),
    }


def run_corrected_pipeline(df: pd.DataFrame) -> dict:
    """Implementa la partición agrupada por beam_id, escalamiento solo en train y controles verificables."""
    # Control 0: Integridad de esquema y positividad física de variables
    required_cols = set(FEATURES + [TARGET, GROUP_COL, "case_id", "nu", "origen"])
    assert required_cols.issubset(df.columns), f"Faltan columnas requeridas: {required_cols - set(df.columns)}"
    assert not df[FEATURES + [TARGET]].isna().any().any(), "Se detectaron valores nulos en variables numéricas."
    for col in FEATURES + [TARGET]:
        assert (df[col] > 0).all(), f"La variable física {col} debe ser estrictamente positiva."

    X = df[FEATURES].to_numpy()
    y = df[TARGET].to_numpy()
    groups = df[GROUP_COL].to_numpy()

    # Corrección 1: Partición agrupada por beam_id ANTES de cualquier transformación
    gss = GroupShuffleSplit(n_splits=1, test_size=TEST_SIZE, random_state=RANDOM_STATE)
    train_idx, test_idx = next(gss.split(X, y, groups=groups))

    X_train, X_test = X[train_idx], X[test_idx]
    y_train, y_test = y[train_idx], y[test_idx]
    df_train, df_test = df.iloc[train_idx].copy(), df.iloc[test_idx].copy()

    # Control 1 (ejecutable): Ausencia total de solapamiento de vigas entre train y test
    train_beams = set(df_train[GROUP_COL])
    test_beams = set(df_test[GROUP_COL])
    overlap_beams = train_beams & test_beams

    assert len(overlap_beams) == 0, f"FUGA DETECTADA: vigas solapadas {overlap_beams}"
    assert train_beams.isdisjoint(test_beams), "Los conjuntos de vigas train y test no son disjuntos."
    assert len(train_idx) + len(test_idx) == len(df), "La partición no conserva el total de filas."
    assert len(train_beams) + len(test_beams) == df[GROUP_COL].nunique(), "La partición no conserva el total de vigas."

    # Corrección 2: Pipeline con StandardScaler ajustado EXCLUSIVAMENTE en X_train
    pipe_ridge = Pipeline([
        ("scaler", StandardScaler()),
        ("model", Ridge(alpha=1.0)),
    ])
    pipe_ridge.fit(X_train, y_train)

    # Control 2 (ejecutable): Verificar que el scaler solo vio X_train (no X completo)
    fitted_scaler = pipe_ridge.named_steps["scaler"]
    assert np.allclose(fitted_scaler.mean_, X_train.mean(axis=0)), "Media del scaler no coincide con X_train."
    assert np.allclose(fitted_scaler.scale_, X_train.std(axis=0)), "Escala del scaler no coincide con X_train."
    assert not np.allclose(fitted_scaler.mean_, X.mean(axis=0)), "El scaler coincide con la media global."

    # Modelo no lineal en Pipeline sin fuga para comparar comportamiento
    pipe_rf = Pipeline([
        ("scaler", StandardScaler()),
        ("model", RandomForestRegressor(n_estimators=200, random_state=RANDOM_STATE)),
    ])
    pipe_rf.fit(X_train, y_train)

    # Validación cruzada agrupada dentro de train (GroupKFold)
    gkf = GroupKFold(n_splits=3)
    cv_ridge = cross_validate(
        Pipeline([("scaler", StandardScaler()), ("model", Ridge(alpha=1.0))]),
        X_train,
        y_train,
        groups=df_train[GROUP_COL].to_numpy(),
        cv=gkf,
        scoring=("neg_mean_absolute_error", "neg_root_mean_squared_error"),
    )

    # Corrección 3: Baseline físico Euler-Bernoulli independiente de etiquetas
    y_pred_eb_test = euler_bernoulli_cantilever_mm(df_test)
    y_pred_eb_all = euler_bernoulli_cantilever_mm(df)

    # Evaluación en test (vigas nuevas)
    ridge_test_metrics = evaluate_predictions(y_test, pipe_ridge.predict(X_test))
    rf_test_metrics = evaluate_predictions(y_test, pipe_rf.predict(X_test))
    eb_test_metrics = evaluate_predictions(y_test, y_pred_eb_test)
    eb_all_metrics = evaluate_predictions(y, y_pred_eb_all)

    return {
        "n_train_rows": len(train_idx),
        "n_test_rows": len(test_idx),
        "train_beams": sorted(train_beams),
        "test_beams": sorted(test_beams),
        "overlap_beams": sorted(overlap_beams),
        "scaler_mean_train": fitted_scaler.mean_,
        "scaler_scale_train": fitted_scaler.scale_,
        "ridge_test_metrics": ridge_test_metrics,
        "rf_test_metrics": rf_test_metrics,
        "eb_test_metrics": eb_test_metrics,
        "eb_all_metrics": eb_all_metrics,
        "cv_ridge_mae_mean": float(-cv_ridge["test_neg_mean_absolute_error"].mean()),
        "cv_ridge_mae_std": float(cv_ridge["test_neg_mean_absolute_error"].std()),
        "eb_ratio_mean": float(np.mean(y / y_pred_eb_all)),
        "eb_ratio_std": float(np.std(y / y_pred_eb_all)),
    }


def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    df = pd.read_csv(DATA_PATH)

    bad = audit_defective_pipeline(df)
    good = run_corrected_pipeline(df)

    # Guardar tabla comparativa de métricas
    rows = [
        {
            "Escenario": "Defectuoso (split filas + scaler global)",
            "Modelo": "Ridge (alpha=1.0)",
            "Vigas_solapadas_en_test": f"{len(bad['overlap_beams'])}/{len(bad['test_beams'])}",
            **bad["ridge_metrics"],
        },
        {
            "Escenario": "Defectuoso (split filas + scaler global)",
            "Modelo": "RandomForest (200 árboles)",
            "Vigas_solapadas_en_test": f"{len(bad['overlap_beams'])}/{len(bad['test_beams'])}",
            **bad["rf_metrics"],
        },
        {
            "Escenario": "Corregido (GroupShuffleSplit + Pipeline)",
            "Modelo": "Ridge (alpha=1.0)",
            "Vigas_solapadas_en_test": f"{len(good['overlap_beams'])}/{len(good['test_beams'])}",
            **good["ridge_test_metrics"],
        },
        {
            "Escenario": "Corregido (GroupShuffleSplit + Pipeline)",
            "Modelo": "RandomForest (200 árboles)",
            "Vigas_solapadas_en_test": f"{len(good['overlap_beams'])}/{len(good['test_beams'])}",
            **good["rf_test_metrics"],
        },
        {
            "Escenario": "Baseline físico (sin etiquetas y, test agrupado)",
            "Modelo": "Euler-Bernoulli voladizo",
            "Vigas_solapadas_en_test": f"{len(good['overlap_beams'])}/{len(good['test_beams'])}",
            **good["eb_test_metrics"],
        },
        {
            "Escenario": "Baseline físico (sin etiquetas y, 12 vigas)",
            "Modelo": "Euler-Bernoulli voladizo",
            "Vigas_solapadas_en_test": "N/A (analítico sin ajuste)",
            **good["eb_all_metrics"],
        },
    ]
    res_df = pd.DataFrame(rows)
    res_df.to_csv(os.path.join(OUTPUT_DIR, "resumen_metricas.csv"), index=False)

    # Guardar log verificable de controles
    log_lines = [
        "=== VERIFICACIÓN REPRODUCIBLE — TEST 8 (UNIDAD 4) ===",
        f"Python: {sys.version.split()[0]} | Platform: {platform.platform()}",
        f"pandas: {pd.__version__} | numpy: {np.__version__} | scikit-learn: {sklearn.__version__}",
        f"Archivo de entrada: {DATA_PATH} | Filas: {len(df)} | Vigas únicas: {df[GROUP_COL].nunique()}",
        f"Origen declarado en datos: {df['origen'].unique().tolist()}",
        "",
        "--- 1. AUDITORÍA DEL PIPELINE DEFECTUOSO (pipeline_para_auditar.py) ---",
        f"Train filas: {bad['n_train_rows']} | Test filas: {bad['n_test_rows']}",
        f"Vigas en train ({len(bad['train_beams'])}): {bad['train_beams']}",
        f"Vigas en test  ({len(bad['test_beams'])}): {bad['test_beams']}",
        f"Vigas solapadas ({len(bad['overlap_beams'])}/{len(bad['test_beams'])} = {bad['overlap_ratio_test']*100:.1f}%): {bad['overlap_beams']}",
        f"Media global usada por scaler defectuoso (L_m, b_m, h_m, E_Pa, P_N): {np.round(bad['scaler_mean_all'], 5).tolist()}",
        "",
        "--- 2. PIPELINE CORREGIDO (GroupShuffleSplit + Pipeline) ---",
        f"Train filas: {good['n_train_rows']} | Test filas: {good['n_test_rows']}",
        f"Vigas en train ({len(good['train_beams'])}): {good['train_beams']}",
        f"Vigas en test  ({len(good['test_beams'])}): {good['test_beams']}",
        f"Intersección train ∩ test: {good['overlap_beams']} -> [OK] assert train_beams.isdisjoint(test_beams)",
        f"Media train usada por scaler corregido (L_m, b_m, h_m, E_Pa, P_N): {np.round(good['scaler_mean_train'], 5).tolist()}",
        "[OK] assert np.allclose(scaler.mean_, X_train.mean(axis=0))",
        "[OK] assert np.allclose(scaler.scale_, X_train.std(axis=0))",
        f"GroupKFold (3-fold en train) Ridge MAE: {good['cv_ridge_mae_mean']:.4f} ± {good['cv_ridge_mae_std']:.4f} mm",
        "",
        "--- 3. REFERENCIA FÍSICA EULER-BERNOULLI (SIN ETIQUETAS) ---",
        "Fórmula: delta_EB [mm] = (P_N * L_m^3) / (3 * E_Pa * (b_m * h_m^3 / 12)) * 1000",
        f"Razón delta_obs / delta_EB (60 casos): media = {good['eb_ratio_mean']:.5f}, std = {good['eb_ratio_std']:.5f}",
        "Interpretación física: delta_obs supera a delta_EB en ~2.7% por deformación por cortante (Timoshenko).",
        "",
        "--- 4. RESUMEN DE MÉTRICAS (mm) ---",
        res_df.to_string(index=False),
    ]
    log_text = "\n".join(log_lines)
    with open(os.path.join(OUTPUT_DIR, "verificacion_controles.txt"), "w", encoding="utf-8") as f:
        f.write(log_text + "\n")

    print(log_text)


if __name__ == "__main__":
    main()
