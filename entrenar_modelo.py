"""
Trabajo Final Integral – ISOF CLASS
Categoría: Movilidad (datos.gob.mx)
Dataset: Accidentes de tránsito por mes (SICT), desagregado por entidad federativa.

Problema: predecir si un mes será CRÍTICO en mortalidad vial para un estado
(10 o más personas fallecidas), a partir de los accidentes, daños y heridos
registrados, para priorizar operativos de seguridad vial.

Ejecutar:  python entrenar_modelo.py
Genera:    modelo/modelo_accidentes.pkl  y  data/accidentes_limpio.csv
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
RUTA_CSV = BASE / "data" / "accidentes_mes.csv"
RUTA_LIMPIO = BASE / "data" / "accidentes_limpio.csv"
RUTA_MODELO = BASE / "modelo" / "modelo_accidentes.pkl"

UMBRAL_CRITICO = 10  # muertes en el mes para considerarlo "crítico"
MESES = ["enero", "febrero", "marzo", "abril", "mayo", "junio", "julio",
         "agosto", "septiembre", "octubre", "noviembre", "diciembre"]
MESES_VACACIONES = [3, 4, 7, 8, 12]  # Semana Santa, verano y fin de año
FEATURES = ["accidentes", "danios_materiales_millones", "heridos", "mes_num",
            "vacaciones", "costo_promedio_accidente", "heridos_por_accidente"]
TARGET = "mes_critico"


def cargar_y_limpiar(ruta: Path = RUTA_CSV) -> pd.DataFrame:
    """Carga el CSV oficial y aplica la limpieza con pandas."""
    try:
        df = pd.read_csv(ruta, encoding="utf-8")
    except UnicodeDecodeError:
        df = pd.read_csv(ruta, encoding="latin-1")

    # 1. Nombres de columnas y texto homogéneos
    df.columns = df.columns.str.strip().str.lower()
    df["entidad_federativa"] = df["entidad_federativa"].str.strip().str.title()
    df["mes"] = df["mes"].str.strip().str.lower()

    # 2. Corregir nombres de estados para mostrarlos bien
    df["entidad_federativa"] = df["entidad_federativa"].replace({
        "Ciudad De Mexico": "Ciudad de México",
        "Estado Mexico": "Estado de México",
        "Michoacan": "Michoacán",
        "Nuevo Leon": "Nuevo León",
        "Queretaro": "Querétaro",
        "San Luis Potosi": "San Luis Potosí",
        "Yucatan": "Yucatán",
    })

    # 3. Tipos numéricos, nulos, duplicados y valores inválidos
    numericas = ["accidentes", "danios_materiales_millones", "heridos", "muertos"]
    for c in numericas:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df = df.dropna(subset=numericas + ["entidad_federativa", "mes"])
    df = df.drop_duplicates()
    df = df[(df[numericas] >= 0).all(axis=1)]
    df = df[df["accidentes"] > 0]  # evita dividir entre cero
    df = df[df["mes"].isin(MESES)]

    # 4. Ingeniería de variables
    df["mes_num"] = df["mes"].map({m: i + 1 for i, m in enumerate(MESES)})
    df["vacaciones"] = df["mes_num"].isin(MESES_VACACIONES).astype(int)
    df["costo_promedio_accidente"] = df["danios_materiales_millones"] / df["accidentes"]
    df["heridos_por_accidente"] = df["heridos"] / df["accidentes"]

    # 5. Variable objetivo (y)
    df[TARGET] = (df["muertos"] >= UMBRAL_CRITICO).astype(int)
    return df.reset_index(drop=True)


def entrenar(df: pd.DataFrame, verbose: bool = True) -> dict:
    X, y = df[FEATURES], df[TARGET]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=42)

    modelo = RandomForestClassifier(
        n_estimators=300, max_depth=8, random_state=42)

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    cv_scores = cross_val_score(modelo, X, y, cv=cv, scoring="accuracy")

    modelo.fit(X_train, y_train)
    y_pred = modelo.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    linea_base = max(y_test.mean(), 1 - y_test.mean())

    # Modelo final reentrenado con todos los datos para la app
    modelo.fit(X, y)

    paquete = {
        "modelo": modelo,
        "features": FEATURES,
        "umbral_critico": UMBRAL_CRITICO,
        "meses": MESES,
        "meses_vacaciones": MESES_VACACIONES,
        "metricas": {
            "accuracy_test": round(float(acc), 4),
            "accuracy_cv_media": round(float(cv_scores.mean()), 4),
            "accuracy_cv_std": round(float(cv_scores.std()), 4),
            "linea_base": round(float(linea_base), 4),
            "matriz_confusion": confusion_matrix(y_test, y_pred).tolist(),
            "n_registros": int(len(df)),
            "pct_meses_criticos": round(float(y.mean()), 4),
        },
        "importancias": dict(zip(FEATURES, np.round(modelo.feature_importances_, 4).tolist())),
    }

    if verbose:
        print(f"Registros: {len(df)} | meses críticos: {y.mean():.1%}")
        print(f"Accuracy (test 20%):        {acc:.2%}")
        print(f"Accuracy (validación 5-fold): {cv_scores.mean():.2%} ± {cv_scores.std():.2%}")
        print(f"Línea base (siempre 'no crítico'): {linea_base:.2%}")
        print("Matriz de confusión [[VN, FP], [FN, VP]]:", paquete["metricas"]["matriz_confusion"])
        print(classification_report(y_test, y_pred, target_names=["No crítico", "Crítico"]))
        print("Importancia de variables:", json.dumps(paquete["importancias"], indent=2))
    return paquete


if __name__ == "__main__":
    df = cargar_y_limpiar()
    df.to_csv(RUTA_LIMPIO, index=False, encoding="utf-8")
    paquete = entrenar(df)
    RUTA_MODELO.parent.mkdir(exist_ok=True)
    joblib.dump(paquete, RUTA_MODELO)
    print(f"\nModelo guardado en {RUTA_MODELO}")
    assert paquete["metricas"]["accuracy_test"] >= 0.80, "La precisión no alcanza el 80%"
