"""
SemáforoVial MX 2.0 – Integración de las 5 bases de datos (año 2024)

Entradas (data/raw/):
  1. accidentes_mes.csv          SICT · datos.gob.mx · Movilidad  (estado × mes)
  2. accidentes_dia_semana.csv   SICT · datos.gob.mx · Movilidad  (estado × día / luz)
  3. infraestructura.csv         SICT · datos.gob.mx · Red Federal pavimentada 2024 (tramos)
  4. poblacion_inicio_anio.csv   CONAPO · datos.gob.mx · Población a inicio de año
  5. atus_2024.DBF               INEGI · ATUS 2024 (un registro por accidente urbano/suburbano)

Salidas (data/procesado/):
  dataset_estado_mes.csv   384 filas (32 estados × 12 meses) para el modelo
  perfil_estado.csv        32 filas con todos los indicadores por estado
  atus_hora.csv            accidentes y muertes por estado y hora
  atus_tipo.csv            accidentes y muertes por estado y tipo de accidente
  atus_causa.csv           accidentes por estado y causa
  atus_victimas.csv        víctimas por estado y tipo de usuario
  atus_combinaciones.csv   accidentes y víctimas por estado y combinación de factores (simulador)

Ejecutar: python preparar_datos.py
"""
from pathlib import Path
import struct
import unicodedata

import numpy as np
import pandas as pd

BASE = Path(__file__).parent
RAW = BASE / "data" / "raw"
OUT = BASE / "data" / "procesado"
ANIO = 2024

MESES = ["enero", "febrero", "marzo", "abril", "mayo", "junio", "julio",
         "agosto", "septiembre", "octubre", "noviembre", "diciembre"]
MESES_VACACIONES = [3, 4, 7, 8, 12]
DIAS = ["lunes", "martes", "miercoles", "jueves", "viernes", "sabado", "domingo"]

# Claves INEGI de entidad federativa con nombre para mostrar
ESTADOS = {1: "Aguascalientes", 2: "Baja California", 3: "Baja California Sur", 4: "Campeche",
           5: "Coahuila", 6: "Colima", 7: "Chiapas", 8: "Chihuahua", 9: "Ciudad de México",
           10: "Durango", 11: "Guanajuato", 12: "Guerrero", 13: "Hidalgo", 14: "Jalisco",
           15: "Estado de México", 16: "Michoacán", 17: "Morelos", 18: "Nayarit", 19: "Nuevo León",
           20: "Oaxaca", 21: "Puebla", 22: "Querétaro", 23: "Quintana Roo", 24: "San Luis Potosí",
           25: "Sinaloa", 26: "Sonora", 27: "Tabasco", 28: "Tamaulipas", 29: "Tlaxcala",
           30: "Veracruz", 31: "Yucatán", 32: "Zacatecas"}

TIPOS_ACCIDENTE = {1: "Colisión con vehículo", 2: "Atropellamiento", 3: "Colisión con animal",
                   4: "Colisión con objeto fijo", 5: "Volcadura", 6: "Caída de pasajero",
                   7: "Salida del camino", 8: "Incendio", 9: "Colisión con ferrocarril",
                   10: "Colisión con motocicleta", 11: "Colisión con ciclista", 12: "Otro"}
CAUSAS = {1: "Conductor", 2: "Peatón o pasajero", 3: "Falla del vehículo",
          4: "Mala condición del camino", 5: "Otra"}
NOCHE = [20, 21, 22, 23, 0, 1, 2, 3, 4, 5]


# ------------------------------------------------------------------ utilidades
def _norm(s: str) -> str:
    s = unicodedata.normalize("NFKD", str(s)).encode("ascii", "ignore").decode()
    return " ".join(s.lower().replace("de ", "").split())


_ALIAS = {_norm(v): k for k, v in ESTADOS.items()}
_ALIAS.update({"mexico": 15, "estado mexico": 15, "ciudad mexico": 9, "coahuila zaragoza": 5,
               "michoacan ocampo": 16, "veracruz ignacio llave": 30})


def clave_estado(nombre) -> int | None:
    return _ALIAS.get(_norm(nombre))


def leer_dbf(ruta: Path, encoding: str = "latin-1") -> pd.DataFrame:
    """Lector mínimo de archivos DBF (dBase) sin dependencias externas."""
    with open(ruta, "rb") as f:
        hdr = f.read(32)
        n_reg, long_hdr, long_reg = struct.unpack("<IHH", hdr[4:12])
        campos = []
        while True:
            d = f.read(32)
            if d[0] == 0x0D:
                break
            campos.append((d[:11].split(b"\0")[0].decode(), d[16]))
        f.seek(long_hdr)
        datos = f.read(n_reg * long_reg)
    filas = []
    for i in range(n_reg):
        r = datos[i * long_reg:(i + 1) * long_reg]
        if r[:1] == b"*":  # registro borrado
            continue
        pos, fila = 1, []
        for _, largo in campos:
            fila.append(r[pos:pos + largo].decode(encoding).strip())
            pos += largo
        filas.append(fila)
    df = pd.DataFrame(filas, columns=[c for c, _ in campos])
    return df.apply(pd.to_numeric, errors="coerce")


# ------------------------------------------------------------------ 1. SICT por mes
def cargar_mes() -> pd.DataFrame:
    df = pd.read_csv(RAW / "accidentes_mes.csv")
    df.columns = df.columns.str.strip().str.lower()
    df["cve"] = df["entidad_federativa"].map(clave_estado)
    df["mes"] = df["mes"].str.strip().str.lower()
    num = ["accidentes", "danios_materiales_millones", "heridos", "muertos"]
    df[num] = df[num].apply(pd.to_numeric, errors="coerce")
    df = df.dropna(subset=num + ["cve"]).drop_duplicates()
    df = df[(df[num] >= 0).all(axis=1) & (df["accidentes"] > 0) & df["mes"].isin(MESES)]
    df["cve"] = df["cve"].astype(int)
    df["entidad"] = df["cve"].map(ESTADOS)
    df["mes_num"] = df["mes"].map({m: i + 1 for i, m in enumerate(MESES)})
    df["vacaciones"] = df["mes_num"].isin(MESES_VACACIONES).astype(int)
    df["costo_promedio_accidente"] = df["danios_materiales_millones"] / df["accidentes"]
    df["heridos_por_accidente"] = df["heridos"] / df["accidentes"]
    return df[["cve", "entidad", "mes", "mes_num", "vacaciones"] + num +
              ["costo_promedio_accidente", "heridos_por_accidente"]]


# ------------------------------------------------------------------ 2. SICT por día de la semana
def cargar_dia_semana() -> pd.DataFrame:
    df = pd.read_csv(RAW / "accidentes_dia_semana.csv")
    df["cve"] = df["entidad_federativa"].map(clave_estado).astype(int)
    df["tipo"] = df["accidentes"].str.strip().str.lower()
    luz = ["luz_dia", "luz_crepusculo", "luz_noche", "luz_alumbrado_publico"]
    tot = df[df["tipo"] == "accidentes"].set_index("cve")[DIAS + luz]
    mor = df[df["tipo"] == "accidentes mortales"].set_index("cve")[DIAS + luz]
    out = pd.concat([tot.add_prefix("acc_"), mor.add_prefix("mort_")], axis=1)
    out["pct_mortales_finde"] = (mor["sabado"] + mor["domingo"]) / mor[DIAS].sum(axis=1)
    out["pct_mortales_noche"] = mor["luz_noche"] / mor[luz].sum(axis=1)
    out["letalidad"] = mor[DIAS].sum(axis=1) / tot[DIAS].sum(axis=1)
    out["dia_mas_mortal"] = mor[DIAS].idxmax(axis=1)
    return out.fillna(0)


# ------------------------------------------------------------------ 3. Infraestructura
def cargar_infraestructura() -> pd.DataFrame:
    df = pd.read_csv(RAW / "infraestructura.csv")
    df = df[df["periodo"].astype(str).str.contains(str(ANIO))]
    df["cve"] = df["estado"].map(clave_estado)
    df = df.dropna(subset=["cve"])
    df["cve"] = df["cve"].astype(int)
    for c in ["long_efectiva", "long_equivalentregoe", "2_carriles", "4_carriles"]:
        df[c] = pd.to_numeric(df[c], errors="coerce").fillna(0)
    return df.groupby("cve").agg(km_red_federal=("long_efectiva", "sum"),
                                 km_carril_equivalente=("long_equivalentregoe", "sum"),
                                 km_2_carriles=("2_carriles", "sum"),
                                 km_4_carriles=("4_carriles", "sum"),
                                 tramos=("long_efectiva", "size"))


# ------------------------------------------------------------------ 4. Población CONAPO
def cargar_poblacion() -> pd.Series:
    df = pd.read_csv(RAW / "poblacion_inicio_anio.csv",
                     usecols=["ANIO", "CVE_GEO", "POBLACION"])
    df = df[(df["ANIO"] == ANIO) & df["CVE_GEO"].between(1, 32)]
    return df.groupby("CVE_GEO")["POBLACION"].sum().rename("poblacion")


# ------------------------------------------------------------------ 5. INEGI ATUS
def cargar_atus() -> pd.DataFrame:
    df = leer_dbf(RAW / "atus_2024.DBF")
    df = df[(df["ANIO"] == ANIO) & (df["TIPACCID"] > 0)]  # quita "certificado cero"
    muertos = [c for c in df.columns if c.endswith("MUERTO")]
    heridos = [c for c in df.columns if c.endswith("HERIDO")]
    df["muertos"] = df[muertos].sum(axis=1)
    df["heridos"] = df[heridos].sum(axis=1)
    df["moto"] = ((df["TIPACCID"] == 10) | (df["MOTOCICLET"] > 0)).astype(int)
    df["alcohol"] = (df["ALIENTO"] == 4).astype(int)
    df["sin_cinturon"] = (df["CINTURON"] == 8).astype(int)
    df["noche"] = df["HORA"].isin(NOCHE).astype(int)
    df["finde"] = df["DIASEMANA"].isin([6, 7]).astype(int)
    df["atropello"] = (df["TIPACCID"] == 2).astype(int)
    df["salida_camino"] = df["TIPACCID"].isin([5, 7]).astype(int)
    df["suburbana"] = (df["SUBURBANA"] > 0).astype(int)
    df["fatal"] = (df["muertos"] > 0).astype(int)
    df["fuga"] = (df["SEXO"] == 1).astype(int)
    df["joven"] = df["EDAD"].between(12, 29).astype(int)
    return df


# Factores que el simulador de políticas puede reducir
POLITICAS = ["moto", "alcohol", "noche", "sin_cinturon", "atropello", "salida_camino"]

FACTORES = {"moto": "atus_pct_moto", "atropello": "atus_pct_atropello", "alcohol": "atus_pct_alcohol",
            "noche": "atus_pct_noche", "finde": "atus_pct_finde", "suburbana": "atus_pct_suburbana",
            "salida_camino": "atus_pct_salida_camino", "sin_cinturon": "atus_pct_sin_cinturon"}


def atus_estado_mes(at: pd.DataFrame) -> pd.DataFrame:
    g = at.groupby(["EDO", "MES"])
    out = g[list(FACTORES)].mean().rename(columns=FACTORES)
    out["atus_accidentes"] = g.size()
    out["atus_muertos"] = g["muertos"].sum()
    return out.reset_index().rename(columns={"EDO": "cve", "MES": "mes_num"})


def atus_estado(at: pd.DataFrame) -> pd.DataFrame:
    g = at.groupby("EDO")
    cols = list(FACTORES) + ["fatal", "fuga", "joven"]
    out = g[cols].mean().rename(columns={c: f"atus_pct_{c}" for c in cols})
    out["atus_accidentes"] = g.size()
    out["atus_muertos"] = g["muertos"].sum()
    out["atus_heridos"] = g["heridos"].sum()
    out["atus_pct_hombre"] = g["SEXO"].apply(lambda s: (s == 2).sum() / max((s > 1).sum(), 1))
    out["atus_hora_pico"] = at.groupby(["EDO", "HORA"]).size().unstack().idxmax(axis=1)
    out["atus_tipo_mas_mortal"] = (at.groupby(["EDO", "TIPACCID"])["muertos"].sum().unstack()
                                   .idxmax(axis=1).map(TIPOS_ACCIDENTE))
    out.index.name = "cve"
    return out


def tablas_largas(at: pd.DataFrame) -> dict:
    hora = (at[at["HORA"].between(0, 23)].groupby(["EDO", "HORA"])
            .agg(accidentes=("muertos", "size"), muertos=("muertos", "sum")).reset_index())
    tipo = (at.groupby(["EDO", "TIPACCID"]).agg(accidentes=("muertos", "size"),
                                                muertos=("muertos", "sum")).reset_index())
    tipo["tipo"] = tipo["TIPACCID"].map(TIPOS_ACCIDENTE)
    causa = at.groupby(["EDO", "CAUSAACCI"]).size().rename("accidentes").reset_index()
    causa["causa"] = causa["CAUSAACCI"].map(CAUSAS)
    vict = []
    for usuario, pref in [("Conductor", "COND"), ("Pasajero", "PASA"), ("Peatón", "PEAT"),
                          ("Ciclista", "CICL"), ("Otro", "OTRO")]:
        v = at.groupby("EDO")[[f"{pref}MUERTO", f"{pref}HERIDO"]].sum()
        v.columns = ["muertos", "heridos"]
        v["usuario"] = usuario
        vict.append(v.reset_index())
    vict = pd.concat(vict)
    return {name: d.rename(columns={"EDO": "cve", "HORA": "hora"})
            for name, d in [("atus_hora", hora), ("atus_tipo", tipo[["EDO", "tipo", "accidentes", "muertos"]]),
                            ("atus_causa", causa[["EDO", "causa", "accidentes"]]),
                            ("atus_victimas", vict)]}


# ------------------------------------------------------------------ integración
def main():
    OUT.mkdir(parents=True, exist_ok=True)
    print("1/5 SICT por mes…");          mes = cargar_mes()
    print("2/5 SICT por día…");          dia = cargar_dia_semana()
    print("3/5 Infraestructura…");       infra = cargar_infraestructura()
    print("4/5 Población CONAPO…");      pob = cargar_poblacion()
    print("5/5 INEGI ATUS (puede tardar)…"); at = cargar_atus()

    # Dataset estado × mes para el modelo
    em = mes.merge(atus_estado_mes(at), on=["cve", "mes_num"], how="left")
    em["mes_critico"] = (em["muertos"] >= 10).astype(int)
    em = em.fillna(0)
    em.to_csv(OUT / "dataset_estado_mes.csv", index=False, encoding="utf-8")

    # Perfil por estado (todas las bases)
    anual = mes.groupby("cve").agg(accidentes=("accidentes", "sum"), heridos=("heridos", "sum"),
                                   muertos=("muertos", "sum"),
                                   danios_millones=("danios_materiales_millones", "sum"))
    perfil = (anual.join(pob).join(infra).join(dia).join(atus_estado(at)))
    perfil[infra.columns] = perfil[infra.columns].fillna(0)
    perfil["entidad"] = perfil.index.map(ESTADOS)
    perfil["tasa_muertes_100k"] = perfil["muertos"] / perfil["poblacion"] * 1e5
    perfil["tasa_accidentes_100k"] = perfil["accidentes"] / perfil["poblacion"] * 1e5
    perfil["accidentes_100km"] = np.where(perfil["km_red_federal"] > 0,
                                          perfil["accidentes"] / perfil["km_red_federal"] * 100, np.nan)
    perfil["muertes_100km"] = np.where(perfil["km_red_federal"] > 0,
                                       perfil["muertos"] / perfil["km_red_federal"] * 100, np.nan)
    perfil["meses_criticos"] = em.groupby("cve")["mes_critico"].sum()
    perfil = perfil.reset_index().rename(columns={"index": "cve"})
    perfil.to_csv(OUT / "perfil_estado.csv", index=False, encoding="utf-8")

    # Combinaciones de factores por estado (para el simulador de políticas)
    flags = list(POLITICAS)
    comb = (at.groupby(["EDO"] + flags).agg(accidentes=("muertos", "size"), muertos=("muertos", "sum"),
                                            heridos=("heridos", "sum")).reset_index()
            .rename(columns={"EDO": "cve"}))
    comb.to_csv(OUT / "atus_combinaciones.csv", index=False, encoding="utf-8")

    for nombre, tabla in tablas_largas(at).items():
        tabla.to_csv(OUT / f"{nombre}.csv", index=False, encoding="utf-8")

    print(f"\nListo: {len(em)} registros estado-mes, {len(perfil)} estados, "
          f"{len(at):,} accidentes ATUS integrados → {OUT}")


if __name__ == "__main__":
    main()
