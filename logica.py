"""
Lógica de SemáforoVial MX 2.0 (sin Streamlit, para poder probarla por separado).
"""
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

BASE = Path(__file__).parent
PROC = BASE / "data" / "procesado"
RUTA_MODELO = BASE / "modelo" / "modelo_accidentes.pkl"

MESES = ["enero", "febrero", "marzo", "abril", "mayo", "junio", "julio",
         "agosto", "septiembre", "octubre", "noviembre", "diciembre"]
MESES_VACACIONES = [3, 4, 7, 8, 12]
DIAS = ["lunes", "martes", "miercoles", "jueves", "viernes", "sabado", "domingo"]
DIAS_ES = ["Lunes", "Martes", "Miércoles", "Jueves", "Viernes", "Sábado", "Domingo"]

# Factores de riesgo ATUS que se comparan contra el promedio nacional
FACTORES = {
    "atus_pct_moto": ("🏍️", "Accidentes con motocicleta"),
    "atus_pct_atropello": ("🚶", "Atropellamientos"),
    "atus_pct_alcohol": ("🍺", "Conductor con aliento alcohólico"),
    "atus_pct_noche": ("🌙", "Ocurren de noche (20:00–05:59)"),
    "atus_pct_finde": ("📅", "Ocurren en fin de semana"),
    "atus_pct_sin_cinturon": ("🔓", "Sin cinturón de seguridad"),
    "atus_pct_salida_camino": ("↩️", "Volcadura o salida del camino"),
    "atus_pct_joven": ("🧑", "Conductor de 12 a 29 años"),
    "atus_pct_fuga": ("🏃", "Conductor se dio a la fuga"),
}

FUENTES = [
    ("Accidentes de tránsito por mes", "SICT", "datos.gob.mx · Movilidad", "Estado × mes",
     "Base del modelo: accidentes, daños, heridos y muertes",
     "https://www.datos.gob.mx/dataset/accidentes_transito"),
    ("Accidentes de tránsito por día de la semana", "SICT", "datos.gob.mx · Movilidad", "Estado",
     "Cuándo: días y condiciones de luz de accidentes totales y mortales",
     "https://www.datos.gob.mx/dataset/accidentes_transito"),
    ("Población a inicio de año (2024)", "CONAPO", "datos.gob.mx · Población", "Estado",
     "Tasas por 100 mil habitantes", "https://www.datos.gob.mx/dataset/proyecciones-de-poblacion"),
    ("Red Federal pavimentada (2024)", "SICT", "datos.gob.mx · Infraestructura", "Tramo carretero",
     "Km de red federal y accidentes por cada 100 km",
     "https://www.datos.gob.mx/dataset/red_federal_pavimentada"),
    ("Accidentes de tránsito terrestre en zonas urbanas y suburbanas (ATUS 2024)", "INEGI",
     "inegi.org.mx · microdatos", "Accidente (374,949 registros)",
     "Por qué: tipo, causa, hora, alcohol, cinturón, motocicletas y víctimas",
     "https://www.inegi.org.mx/programas/accidentes/default.html"),
]


# ------------------------------------------------------------------ carga
def cargar_datos() -> dict:
    d = {n: pd.read_csv(PROC / f"{n}.csv") for n in
         ["dataset_estado_mes", "perfil_estado", "atus_hora", "atus_tipo", "atus_causa", "atus_victimas",
          "atus_combinaciones"]}
    return d


def cargar_modelo(datos: dict | None = None) -> dict:
    """Carga el .pkl; si falla (no existe o cambió la versión de scikit-learn) reentrena."""
    try:
        return joblib.load(RUTA_MODELO)
    except Exception:
        from entrenar_modelo import entrenar
        datos = datos or cargar_datos()
        return entrenar(datos["dataset_estado_mes"], verbose=False)


# ------------------------------------------------------------------ predicción
def construir_entrada(fila_mes: pd.Series, accidentes: int, danios: float, heridos: int,
                      features: list[str]) -> pd.DataFrame:
    """Usa el perfil ATUS real del estado-mes y los valores SICT que el usuario simula."""
    x = fila_mes.copy()
    x["accidentes"], x["danios_materiales_millones"], x["heridos"] = accidentes, danios, heridos
    x["costo_promedio_accidente"] = danios / max(accidentes, 1)
    x["heridos_por_accidente"] = heridos / max(accidentes, 1)
    return pd.DataFrame([x[features].astype(float)])


def modelos_validacion(paquete: dict, em: pd.DataFrame) -> list:
    """Entrena 5 modelos (validación cruzada). Cada estado-mes se evalúa con el modelo que NO
    lo vio al entrenar, así el semáforo y el calendario no se inflan con datos memorizados."""
    from sklearn.base import clone
    from sklearn.model_selection import StratifiedKFold
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    X, y = em[paquete["features"]], em["mes_critico"]
    folds = []
    for tr, te in cv.split(X, y):
        m = clone(paquete["modelo"]).fit(X.iloc[tr], y.iloc[tr])
        folds.append((m, set(em.index[te])))
    return folds


def modelo_para(folds: list, indice) -> object:
    return next(m for m, te in folds if indice in te)


def probabilidades_todos(paquete: dict, em: pd.DataFrame, folds: list) -> pd.DataFrame:
    out = em[["cve", "entidad", "mes", "mes_num", "muertos", "mes_critico"]].copy()
    out["probabilidad"] = 0.0
    for m, te in folds:
        idx = sorted(te)
        out.loc[idx, "probabilidad"] = m.predict_proba(em.loc[idx, paquete["features"]])[:, 1]
    return out


def nivel_riesgo(p: float) -> tuple[str, str, str]:
    """(etiqueta, color, emoji)"""
    if p >= 0.7:
        return "Riesgo alto", "#E5484D", "🔴"
    if p >= 0.4:
        return "Riesgo medio", "#F2A93B", "🟡"
    return "Riesgo bajo", "#3FA66B", "🟢"


# ------------------------------------------------------------------ comparativos
def promedio_nacional(perfil: pd.DataFrame) -> pd.Series:
    """Promedio nacional ponderado por número de accidentes urbanos (ATUS)."""
    w = perfil["atus_accidentes"]
    prom = {c: np.average(perfil[c], weights=w) for c in FACTORES}
    prom["tasa_muertes_100k"] = perfil["muertos"].sum() / perfil["poblacion"].sum() * 1e5
    prom["letalidad"] = (perfil[[f"mort_{d}" for d in DIAS]].to_numpy().sum()
                         / perfil[[f"acc_{d}" for d in DIAS]].to_numpy().sum())
    con_km = perfil[perfil["km_red_federal"] > 0]
    prom["accidentes_100km"] = con_km["accidentes"].sum() / con_km["km_red_federal"].sum() * 100
    return pd.Series(prom)


def comparar_factores(perfil: pd.DataFrame, cve: int) -> pd.DataFrame:
    fila, nac = perfil.set_index("cve").loc[cve], promedio_nacional(perfil)
    filas = []
    for col, (icono, nombre) in FACTORES.items():
        e, n = float(fila[col]), float(nac[col])
        filas.append({"col": col, "icono": icono, "factor": nombre, "estado": e, "nacional": n,
                      "diferencia_pp": (e - n) * 100, "veces": e / n if n else np.nan})
    return pd.DataFrame(filas).sort_values("veces", ascending=False)


def ranking(perfil: pd.DataFrame, columna: str, cve: int) -> int:
    return int(perfil[columna].rank(ascending=False, method="min")[perfil["cve"] == cve].iloc[0])


def indice_prioridad(perfil: pd.DataFrame, probs: pd.DataFrame) -> pd.DataFrame:
    """Índice 0–100 = 40% riesgo predicho + 40% tasa de muertes por habitante + 20% letalidad.
    Cada componente se normaliza entre el mínimo y el máximo nacional."""
    p = perfil.set_index("cve")
    df = pd.DataFrame({
        "entidad": p["entidad"],
        "prob_media": probs.groupby("cve")["probabilidad"].mean(),
        "meses_alto_riesgo": probs.assign(a=probs["probabilidad"] >= 0.7).groupby("cve")["a"].sum(),
        "tasa_muertes_100k": p["tasa_muertes_100k"],
        "letalidad": p["letalidad"],
        "muertos": p["muertos"],
        "factor_principal": None,
    })
    mm = lambda s: (s - s.min()) / (s.max() - s.min()) if s.max() > s.min() else s * 0
    df["indice"] = 100 * (0.4 * mm(df["prob_media"]) + 0.4 * mm(df["tasa_muertes_100k"])
                          + 0.2 * mm(df["letalidad"]))
    for cve in df.index:
        top = comparar_factores(perfil, cve).iloc[0]
        df.loc[cve, "factor_principal"] = f"{top['icono']} {top['factor']} ({top['veces']:.1f}×)"
    df = df.sort_values("indice", ascending=False).reset_index()
    df.insert(0, "lugar", range(1, len(df) + 1))
    return df


# ------------------------------------------------------------------ mapa
# Mapa de mosaico: (columna, fila) aproximadas a la geografía de México y abreviatura
MOSAICO = {
    2: (0, 0, "BC"), 26: (1, 0, "SON"), 8: (2, 0, "CHIH"), 5: (3, 0, "COAH"), 19: (4, 0, "NL"),
    3: (0, 1, "BCS"), 25: (1, 1, "SIN"), 10: (2, 1, "DGO"), 32: (3, 1, "ZAC"), 24: (4, 1, "SLP"),
    28: (5, 1, "TAM"),
    18: (1, 2, "NAY"), 1: (2, 2, "AGS"), 11: (3, 2, "GTO"), 22: (4, 2, "QRO"), 13: (5, 2, "HGO"),
    30: (6, 2, "VER"), 31: (8, 2, "YUC"),
    14: (1, 3, "JAL"), 16: (2, 3, "MICH"), 15: (3, 3, "MEX"), 9: (4, 3, "CDMX"), 29: (5, 3, "TLAX"),
    21: (6, 3, "PUE"), 27: (7, 3, "TAB"), 4: (8, 3, "CAMP"), 23: (9, 3, "QROO"),
    6: (1, 4, "COL"), 12: (3, 4, "GRO"), 17: (4, 4, "MOR"), 20: (6, 4, "OAX"), 7: (7, 4, "CHIS"),
}

GEOJSON_URLS = [
    "https://raw.githubusercontent.com/angelnmara/geojson/master/mexicoHigh.json",
    "https://raw.githubusercontent.com/strotgen/mexico-leaflet/master/states.geojson",
]
RUTA_GEOJSON = BASE / "data" / "mexico_estados.geojson"


def _norm(s) -> str:
    import unicodedata
    s = unicodedata.normalize("NFKD", str(s)).encode("ascii", "ignore").decode().lower()
    for q in ["de ignacio de la llave", "de ocampo", "de zaragoza", "estado de ", " de ", "-"]:
        s = s.replace(q, " ")
    return " ".join(s.split())


_NOMBRES = {}


def clave_por_nombre(nombre) -> int | None:
    if not _NOMBRES:
        from preparar_datos import ESTADOS
        _NOMBRES.update({_norm(v): k for k, v in ESTADOS.items()})
        _NOMBRES.update({"mexico": 15, "ciudad mexico": 9, "distrito federal": 9, "michoacan": 16,
                         "coahuila": 5, "veracruz": 30, "veracruz llave": 30})
    n = _norm(nombre)
    return _NOMBRES.get(n) or _NOMBRES.get(n.replace(" ", ""))


def cargar_geojson():
    """Contornos de los estados. Usa la copia local; si no existe, la descarga una vez.
    Devuelve el GeoJSON con la propiedad 'cve' en cada estado, o None si no se pudo."""
    import json
    import urllib.request
    gj = None
    if RUTA_GEOJSON.exists():
        gj = json.loads(RUTA_GEOJSON.read_text(encoding="utf-8"))
    else:
        for url in GEOJSON_URLS:
            try:
                with urllib.request.urlopen(url, timeout=10) as r:
                    gj = json.loads(r.read().decode("utf-8"))
                break
            except Exception:
                continue
    if not gj or "features" not in gj:
        return None
    for f in gj["features"]:
        props = f.get("properties", {})
        cve = None
        for v in props.values():
            if isinstance(v, str):
                cve = clave_por_nombre(v)
                if cve:
                    break
        props["cve"] = cve
        f["properties"] = props
    if len({f["properties"]["cve"] for f in gj["features"] if f["properties"]["cve"]}) < 30:
        return None
    if not RUTA_GEOJSON.exists():
        try:
            RUTA_GEOJSON.write_text(json.dumps(gj), encoding="utf-8")
        except Exception:
            pass
    return gj


def datos_mapa(probs: pd.DataFrame) -> pd.DataFrame:
    """Riesgo por estado y mes, más un cuadro 'Promedio anual'."""
    m = probs.copy()
    m["Mes"] = m["mes"].str.capitalize()
    anual = (m.groupby(["cve", "entidad"]).agg(probabilidad=("probabilidad", "mean"),
                                               muertos=("muertos", "sum"),
                                               mes_critico=("mes_critico", "sum")).reset_index())
    anual["Mes"], anual["mes_num"] = "Promedio anual", 13
    m = pd.concat([m, anual], ignore_index=True)
    m["x"] = m["cve"].map(lambda c: MOSAICO[c][0])
    m["y"] = m["cve"].map(lambda c: -MOSAICO[c][1])
    m["abrev"] = m["cve"].map(lambda c: MOSAICO[c][2])
    m["Nivel"] = m["probabilidad"].map(lambda p: nivel_riesgo(p)[0])
    m["Real 2024"] = np.where(m["mes_num"] == 13, m["mes_critico"].astype(int).astype(str) + " meses críticos",
                              np.where(m["mes_critico"] == 1, "Fue mes crítico", "No fue crítico"))
    return m.sort_values(["mes_num", "cve"])


# ------------------------------------------------------------------ simulador de políticas
POLITICAS = {
    "moto": ("🏍️", "Accidentes con motocicleta", "Uso de casco, licencias y operativos a motociclistas"),
    "alcohol": ("🍺", "Accidentes con aliento alcohólico", "Alcoholímetros y sanciones"),
    "noche": ("🌙", "Accidentes nocturnos (20:00–05:59)", "Alumbrado, señalización y vigilancia nocturna"),
    "sin_cinturon": ("🔓", "Accidentes sin cinturón", "Campañas y multas por no usar cinturón"),
    "atropello": ("🚶", "Atropellamientos", "Cruces seguros, reductores de velocidad y banquetas"),
    "salida_camino": ("↩️", "Volcaduras y salidas del camino", "Control de velocidad y mantenimiento de vías"),
}


def impacto_politicas(comb: pd.DataFrame, cve: int, reducciones: dict) -> dict:
    """Estimación directa (sin el modelo de ML) con los accidentes urbanos de INEGI ATUS 2024.
    Si los accidentes con un factor bajan r%, cada accidente con ese factor tiene r% menos
    probabilidad de ocurrir. Un accidente con varios factores se evita si cualquiera de las
    políticas lo previene: P(sigue ocurriendo) = Π (1 − r_f). Así no se cuentan dos veces."""
    c = comb[comb["cve"] == cve].copy()
    sigue = np.ones(len(c))
    for f, r in reducciones.items():
        sigue *= np.where(c[f] == 1, 1 - r, 1.0)
    evita = 1 - sigue
    por_factor = {}
    for f, r in reducciones.items():
        sel = c[f] == 1
        por_factor[f] = {"muertos_con_factor": int(c.loc[sel, "muertos"].sum()),
                         "accidentes_con_factor": int(c.loc[sel, "accidentes"].sum()),
                         "muertes_evitadas_solo": float(c.loc[sel, "muertos"].sum() * r)}
    return {"muertes_base": int(c["muertos"].sum()), "heridos_base": int(c["heridos"].sum()),
            "accidentes_base": int(c["accidentes"].sum()),
            "muertes_evitadas": float((c["muertos"] * evita).sum()),
            "heridos_evitados": float((c["heridos"] * evita).sum()),
            "accidentes_evitados": float((c["accidentes"] * evita).sum()),
            "por_factor": por_factor}


# ------------------------------------------------------------------ textos
def texto_politicas(datos: dict, cve: int, politicas: dict | None) -> str:
    activas = {f: r for f, r in (politicas or {}).items() if r > 0}
    if not activas:
        return ""
    imp = impacto_politicas(datos["atus_combinaciones"], cve, activas)
    lineas = "\n".join(f"  - Reducir {r:.0%} los {POLITICAS[f][1].lower()}" for f, r in activas.items())
    return (f"POLÍTICAS QUE EL USUARIO QUIERE EVALUAR (estimación directa con ATUS, zonas urbanas):\n{lineas}\n"
            f"  → Muertes evitables al año: {imp['muertes_evitadas']:.0f} de {imp['muertes_base']}; "
            f"heridos evitables: {imp['heridos_evitados']:.0f}. Prioriza acciones para lograr estas metas.\n")


def dia_bonito(d: str) -> str:
    return DIAS_ES[DIAS.index(d)] if d in DIAS else str(d)


def hallazgos(perfil: pd.DataFrame, cve: int, datos: dict) -> list[str]:
    """Frases clave del estado, en lenguaje sencillo, generadas con las 5 bases."""
    p = perfil.set_index("cve").loc[cve]
    comp = comparar_factores(perfil, cve)
    top = comp.iloc[0]
    hora = datos["atus_hora"]
    h = hora[hora["cve"] == cve].sort_values("muertos", ascending=False).iloc[0]
    dia = dia_bonito(p["dia_mas_mortal"])
    out = [
        f"**{p['tasa_muertes_100k']:.2f} muertes por cada 100 mil habitantes**: lugar "
        f"{ranking(perfil, 'tasa_muertes_100k', cve)} de 32 a nivel nacional.",
        f"**{top['factor']}** es el factor más por encima del promedio: {top['estado']:.0%} de los "
        f"accidentes urbanos contra {top['nacional']:.0%} nacional ({top['veces']:.1f} veces).",
        f"El día con más accidentes mortales es el **{dia.lower()}**, y el "
        f"**{p['pct_mortales_noche']:.0%}** de los accidentes mortales ocurre de noche.",
        f"La hora con más muertes en zonas urbanas es de **{int(h['hora']):02d}:00 a "
        f"{int(h['hora']):02d}:59**, y el tipo de accidente que más vidas cobra es "
        f"**{str(p['atus_tipo_mas_mortal']).lower()}**.",
    ]
    if p["km_red_federal"] > 0:
        out.append(f"Tiene **{p['km_red_federal']:,.0f} km de red federal libre de peaje**, con "
                   f"**{p['accidentes_100km']:.1f} accidentes por cada 100 km** "
                   f"(lugar {ranking(perfil.dropna(subset=['accidentes_100km']), 'accidentes_100km', cve)}).")
    return out


def contexto_groq(perfil: pd.DataFrame, datos: dict, cve: int, mes: str, escenario: dict,
                  prob: float, pred: int, prioridad: pd.DataFrame, umbral: int,
                  politicas: dict | None = None) -> str:
    p = perfil.set_index("cve").loc[cve]
    comp = comparar_factores(perfil, cve)
    factores = "\n".join(f"  - {r.factor}: {r.estado:.1%} (nacional {r.nacional:.1%})"
                         for r in comp.itertuples())
    vic = datos["atus_victimas"]
    vic = vic[vic["cve"] == cve].sort_values("muertos", ascending=False)
    victimas = ", ".join(f"{r.usuario}: {int(r.muertos)} muertos / {int(r.heridos)} heridos"
                         for r in vic.itertuples())
    causa = datos["atus_causa"]
    causa = causa[causa["cve"] == cve].sort_values("accidentes", ascending=False)
    total_c = causa["accidentes"].sum()
    causas = ", ".join(f"{r.causa} {r.accidentes / total_c:.0%}" for r in causa.itertuples())
    lugar = int(prioridad.loc[prioridad["cve"] == cve, "lugar"].iloc[0])
    return f"""Datos oficiales 2024 integrados de 5 bases (SICT, CONAPO, INEGI ATUS):

ESTADO: {p['entidad']} | MES ANALIZADO: {mes}
PREDICCIÓN DEL MODELO: {"MES CRÍTICO" if pred else "no crítico"} – probabilidad {prob:.0%} de tener ≥ {umbral} muertes.
Escenario: {escenario['accidentes']} accidentes, {escenario['heridos']} heridos, {escenario['danios']:.2f} millones MXN de daños.
Índice de prioridad nacional: lugar {lugar} de 32.

CONTEXTO ANUAL (SICT + CONAPO + Red Federal):
- {int(p['accidentes'])} accidentes, {int(p['heridos'])} heridos, {int(p['muertos'])} muertos en 2024.
- Población: {int(p['poblacion']):,} hab. → {p['tasa_muertes_100k']:.2f} muertes por 100 mil (nacional {promedio_nacional(perfil)['tasa_muertes_100k']:.2f}).
- Letalidad: {p['letalidad']:.0%} de los accidentes son mortales.
- Red federal libre de peaje: {p['km_red_federal']:,.0f} km.
- Accidentes mortales: {p['pct_mortales_finde']:.0%} en fin de semana, {p['pct_mortales_noche']:.0%} de noche; día más mortal: {dia_bonito(p['dia_mas_mortal']).lower()}.

PERFIL DE ACCIDENTES URBANOS (INEGI ATUS, {int(p['atus_accidentes']):,} accidentes):
{factores}
- Hora pico de accidentes: {int(p['atus_hora_pico'])}:00 | Tipo más mortal: {p['atus_tipo_mas_mortal']}
- Causas: {causas}
- Víctimas por tipo de usuario: {victimas}

{texto_politicas(datos, cve, politicas)}
Genera en Markdown y en español:
1. **Diagnóstico** (3 líneas) que explique POR QUÉ el estado tiene ese riesgo, citando los factores que más superan al promedio nacional.
2. **5 acciones prioritarias** en tabla: acción | factor que ataca | responsable | cuándo (días/horas concretos según los datos) | indicador medible.
3. **Grupos vulnerables** a proteger según las víctimas.
4. **Impacto esperado**: cuántas vidas se podrían salvar si se reduce un 20% la letalidad (calcúlalo con los datos).
5. **Campaña** de concientización: nombre, público y mensaje clave.
Usa solo las cifras dadas; no inventes datos."""
