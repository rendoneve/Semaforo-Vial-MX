"""
SemáforoVial MX 2.0 – Entrenamiento del modelo

Objetivo (y): mes_critico = 1 si el estado registró 10 o más muertes en el mes (SICT).
Entradas (X): 7 variables SICT del mes + 9 variables del perfil de accidentes INEGI ATUS
              del mismo estado y mes.

Ejecutar:  python preparar_datos.py   (solo la primera vez o si cambian los datos)
           python entrenar_modelo.py
Genera:    modelo/modelo_accidentes.pkl
"""
from pathlib import Path
import json

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split

BASE = Path(__file__).parent
RUTA_DATOS = BASE / "data" / "procesado" / "dataset_estado_mes.csv"
RUTA_MODELO = BASE / "modelo" / "modelo_accidentes.pkl"

UMBRAL_CRITICO = 10
TARGET = "mes_critico"

FEATURES_SICT = ["accidentes", "danios_materiales_millones", "heridos", "mes_num", "vacaciones",
                 "costo_promedio_accidente", "heridos_por_accidente"]
FEATURES_ATUS = ["atus_accidentes", "atus_pct_moto", "atus_pct_atropello", "atus_pct_alcohol",
                 "atus_pct_noche", "atus_pct_finde", "atus_pct_suburbana",
                 "atus_pct_salida_camino", "atus_pct_sin_cinturon"]
FEATURES = FEATURES_SICT + FEATURES_ATUS

ETIQUETAS = {
    "accidentes": "Accidentes (SICT)", "danios_materiales_millones": "Daños materiales",
    "heridos": "Heridos", "mes_num": "Mes", "vacaciones": "Temporada vacacional",
    "costo_promedio_accidente": "Costo por accidente", "heridos_por_accidente": "Heridos por accidente",
    "atus_accidentes": "Accidentes urbanos (ATUS)", "atus_pct_moto": "% con motocicleta",
    "atus_pct_atropello": "% atropellamientos", "atus_pct_alcohol": "% con aliento alcohólico",
    "atus_pct_noche": "% nocturnos", "atus_pct_finde": "% en fin de semana",
    "atus_pct_suburbana": "% en zona suburbana", "atus_pct_salida_camino": "% volcadura/salida del camino",
    "atus_pct_sin_cinturon": "% sin cinturón",
}


def nuevo_modelo() -> RandomForestClassifier:
    return RandomForestClassifier(n_estimators=300, max_depth=8, random_state=42)


def evaluar(df: pd.DataFrame, columnas: list[str]) -> dict:
    X, y = df[columnas], df[TARGET]
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    cv_scores = cross_val_score(nuevo_modelo(), X, y, cv=cv, scoring="accuracy")
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)
    m = nuevo_modelo().fit(X_tr, y_tr)
    y_pred = m.predict(X_te)
    return {"accuracy_test": float(accuracy_score(y_te, y_pred)),
            "accuracy_cv_media": float(cv_scores.mean()), "accuracy_cv_std": float(cv_scores.std()),
            "linea_base": float(max(y_te.mean(), 1 - y_te.mean())),
            "matriz_confusion": confusion_matrix(y_te, y_pred).tolist(),
            "reporte": classification_report(y_te, y_pred, target_names=["No crítico", "Crítico"],
                                             output_dict=True)}


def entrenar(df: pd.DataFrame, verbose: bool = True) -> dict:
    version_1 = evaluar(df, FEATURES_SICT)   # modelo anterior (solo SICT) para comparar
    version_2 = evaluar(df, FEATURES)        # modelo nuevo (SICT + ATUS)

    modelo = nuevo_modelo().fit(df[FEATURES], df[TARGET])  # final, con todos los datos
    paquete = {
        "modelo": modelo,
        "features": FEATURES,
        "etiquetas": ETIQUETAS,
        "umbral_critico": UMBRAL_CRITICO,
        "metricas": {k: (round(v, 4) if isinstance(v, float) else v)
                     for k, v in version_2.items() if k != "reporte"},
        "recall_critico": round(version_2["reporte"]["Crítico"]["recall"], 4),
        "comparacion": {
            "v1_solo_sict": {"cv": round(version_1["accuracy_cv_media"], 4),
                             "test": round(version_1["accuracy_test"], 4), "variables": len(FEATURES_SICT)},
            "v2_sict_atus": {"cv": round(version_2["accuracy_cv_media"], 4),
                             "test": round(version_2["accuracy_test"], 4), "variables": len(FEATURES)},
        },
        "importancias": dict(zip(FEATURES, np.round(modelo.feature_importances_, 4).tolist())),
        "n_registros": int(len(df)),
        "pct_meses_criticos": round(float(df[TARGET].mean()), 4),
    }
    if verbose:
        m = paquete["metricas"]
        print(f"Registros: {len(df)} | meses críticos: {df[TARGET].mean():.1%}")
        print(f"v1 (solo SICT, {len(FEATURES_SICT)} var.): CV {version_1['accuracy_cv_media']:.2%} | "
              f"prueba {version_1['accuracy_test']:.2%}")
        print(f"v2 (SICT + ATUS, {len(FEATURES)} var.): CV {m['accuracy_cv_media']:.2%} ± "
              f"{m['accuracy_cv_std']:.2%} | prueba {m['accuracy_test']:.2%}")
        print(f"Línea base: {m['linea_base']:.2%} | Matriz de confusión: {m['matriz_confusion']}")
        print("Importancia:", json.dumps(paquete["importancias"], indent=2))
    return paquete


if __name__ == "__main__":
    if not RUTA_DATOS.exists():
        raise SystemExit("Primero ejecuta: python preparar_datos.py")
    datos = pd.read_csv(RUTA_DATOS)
    paquete = entrenar(datos)
    RUTA_MODELO.parent.mkdir(exist_ok=True)
    joblib.dump(paquete, RUTA_MODELO)
    print(f"\nModelo guardado en {RUTA_MODELO}")
    assert paquete["metricas"]["accuracy_test"] >= 0.80, "La precisión no alcanza el 80%"
