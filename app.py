"""
SemáforoVial MX – Predicción de meses críticos de mortalidad vial
Trabajo Final Integral ISOF CLASS · Categoría Movilidad · datos.gob.mx
Streamlit + scikit-learn + Groq API
"""
from pathlib import Path
import os

import joblib
import pandas as pd
import streamlit as st

from entrenar_modelo import FEATURES, MESES, MESES_VACACIONES, cargar_y_limpiar, entrenar

BASE = Path(__file__).parent
RUTA_MODELO = BASE / "modelo" / "modelo_accidentes.pkl"

# Modelos de Groq en orden de preferencia; si ninguno está activo se usa el primero disponible
MODELOS_PREFERIDOS = [
    "llama-3.3-70b-versatile",
    "openai/gpt-oss-120b",
    "meta-llama/llama-4-maverick-17b-128e-instruct",
    "openai/gpt-oss-20b",
    "llama-3.1-8b-instant",
]
EXCLUIR = ("whisper", "guard", "tts", "playai", "orpheus", "prompt")

st.set_page_config(page_title="SemáforoVial MX", page_icon="🚦", layout="wide")


# ---------------------------------------------------------------- carga
@st.cache_data
def cargar_datos() -> pd.DataFrame:
    return cargar_y_limpiar()


@st.cache_resource
def cargar_modelo() -> dict:
    """Carga el .pkl; si no existe o la versión de scikit-learn no coincide, reentrena con el CSV."""
    try:
        return joblib.load(RUTA_MODELO)
    except Exception:
        return entrenar(cargar_datos(), verbose=False)


def obtener_api_key() -> str | None:
    try:
        return st.secrets["GROQ_API_KEY"]
    except Exception:
        return os.environ.get("GROQ_API_KEY")


@st.cache_data(ttl=3600, show_spinner=False)
def detectar_modelo_groq(api_key: str) -> str:
    """Detección dinámica: consulta los modelos activos de la cuenta y elige el mejor disponible."""
    from groq import Groq
    client = Groq(api_key=api_key)
    activos = [m.id for m in client.models.list().data if getattr(m, "active", True)]
    for preferido in MODELOS_PREFERIDOS:
        if preferido in activos:
            return preferido
    candidatos = [m for m in activos if not any(x in m.lower() for x in EXCLUIR)]
    if not candidatos:
        raise RuntimeError("No hay modelos de texto activos en Groq.")
    return candidatos[0]


def generar_recomendaciones(api_key: str, modelo_id: str, contexto: str) -> str:
    from groq import Groq
    client = Groq(api_key=api_key)
    respuesta = client.chat.completions.create(
        model=modelo_id,
        temperature=0.6,
        max_tokens=900,
        messages=[
            {"role": "system", "content": (
                "Eres un consultor experto en seguridad vial y políticas públicas en México. "
                "Respondes en español, con propuestas concretas, viables y medibles, alineadas con la "
                "Ley General de Movilidad y Seguridad Vial y la Estrategia Nacional de Seguridad Vial. "
                "No inventes cifras que no estén en el contexto.")},
            {"role": "user", "content": contexto},
        ],
    )
    return respuesta.choices[0].message.content


# ---------------------------------------------------------------- datos
df = cargar_datos()
paquete = cargar_modelo()
modelo = paquete["modelo"]
metricas = paquete["metricas"]
umbral = paquete["umbral_critico"]

# ---------------------------------------------------------------- encabezado
st.title("🚦 SemáforoVial MX")
st.caption(
    "Predicción de **meses críticos de mortalidad vial** (≥ "
    f"{umbral} personas fallecidas) por entidad federativa · Datos: *Accidentes de tránsito por mes*, "
    "SICT · [datos.gob.mx](https://www.datos.gob.mx) · Categoría **Movilidad**")

c1, c2, c3, c4 = st.columns(4)
c1.metric("Accidentes registrados", f"{int(df['accidentes'].sum()):,}")
c2.metric("Personas heridas", f"{int(df['heridos'].sum()):,}")
c3.metric("Personas fallecidas", f"{int(df['muertos'].sum()):,}")
c4.metric("Precisión del modelo", f"{metricas['accuracy_test']:.1%}",
          f"+{metricas['accuracy_test'] - metricas['linea_base']:.1%} vs. línea base")

# ---------------------------------------------------------------- controles
st.sidebar.header("⚙️ Escenario a evaluar")
estados = sorted(df["entidad_federativa"].unique())
estado = st.sidebar.selectbox("Entidad federativa", estados,
                              index=estados.index("Sinaloa") if "Sinaloa" in estados else 0)
mes = st.sidebar.selectbox("Mes", MESES, format_func=str.capitalize)

hist = df[(df["entidad_federativa"] == estado) & (df["mes"] == mes)].iloc[0]
st.sidebar.caption("Valores iniciales = registro histórico del estado en ese mes. Modifícalos para simular.")
accidentes = st.sidebar.number_input("Accidentes en el mes", 1, 500, int(hist["accidentes"]))
danios = st.sidebar.number_input("Daños materiales (millones MXN)", 0.0, 50.0,
                                 float(hist["danios_materiales_millones"]), step=0.1, format="%.2f")
heridos = st.sidebar.number_input("Personas heridas", 0, 500, int(hist["heridos"]))

mes_num = MESES.index(mes) + 1
entrada = pd.DataFrame([{
    "accidentes": accidentes,
    "danios_materiales_millones": danios,
    "heridos": heridos,
    "mes_num": mes_num,
    "vacaciones": int(mes_num in MESES_VACACIONES),
    "costo_promedio_accidente": danios / accidentes,
    "heridos_por_accidente": heridos / accidentes,
}])[FEATURES]

pred = int(modelo.predict(entrada)[0])
proba = float(modelo.predict_proba(entrada)[0][1])

# ---------------------------------------------------------------- resultado
st.subheader(f"📍 Resultado para {estado} · {mes.capitalize()}")
r1, r2, r3, r4 = st.columns(4)
r1.metric("Predicción", "🔴 MES CRÍTICO" if pred else "🟢 No crítico")
r2.metric("Probabilidad de mes crítico", f"{proba:.1%}")
r3.metric("Muertes reales registradas", int(hist["muertos"]))
r4.metric("Heridos por accidente", f"{heridos / accidentes:.2f}")
st.progress(proba, text=f"Riesgo estimado: {proba:.0%}")

if proba >= 0.7:
    st.error("Riesgo **alto**: se recomienda reforzar operativos de forma inmediata.")
elif proba >= 0.4:
    st.warning("Riesgo **medio**: conviene monitorear y focalizar acciones preventivas.")
else:
    st.success("Riesgo **bajo**: mantener acciones preventivas habituales.")

# ---------------------------------------------------------------- gráficas
tab1, tab2, tab3, tab4 = st.tabs(["📈 Estado por mes", "🗺️ Ranking nacional",
                                  "🧠 Variables del modelo", "📋 Datos"])

with tab1:
    serie = (df[df["entidad_federativa"] == estado]
             .sort_values("mes_num")
             .assign(Mes=lambda d: d["mes_num"].astype(str).str.zfill(2) + " " + d["mes"].str[:3])
             .set_index("Mes")[["accidentes", "heridos", "muertos"]])
    st.line_chart(serie)
    st.caption(f"Accidentes, heridos y fallecidos en {estado} por mes.")

with tab2:
    ranking = (df.groupby("entidad_federativa")[["muertos", "accidentes"]].sum()
               .sort_values("muertos", ascending=False).head(15))
    st.bar_chart(ranking["muertos"], horizontal=True)
    st.caption("Las 15 entidades con más personas fallecidas en el periodo.")
    criticos = df.groupby("mes_num")["mes_critico"].sum()
    criticos.index = [f"{i:02d} {MESES[i - 1][:3]}" for i in criticos.index]
    st.bar_chart(criticos)
    st.caption("Número de estados en situación crítica por mes.")

with tab3:
    imp = pd.Series(paquete["importancias"]).sort_values(ascending=False)
    st.bar_chart(imp, horizontal=True)
    m1, m2, m3 = st.columns(3)
    m1.metric("Accuracy (prueba 20%)", f"{metricas['accuracy_test']:.1%}")
    m2.metric("Accuracy (validación 5-fold)", f"{metricas['accuracy_cv_media']:.1%}",
              f"± {metricas['accuracy_cv_std']:.1%}", delta_color="off")
    m3.metric("Línea base", f"{metricas['linea_base']:.1%}")
    cm = metricas["matriz_confusion"]
    st.table(pd.DataFrame(cm, index=["Real: no crítico", "Real: crítico"],
                          columns=["Pred: no crítico", "Pred: crítico"]))
    st.caption("Modelo: RandomForestClassifier · X = accidentes, daños materiales, heridos, mes, "
               "temporada vacacional, costo promedio por accidente y heridos por accidente.")

with tab4:
    st.dataframe(df[["entidad_federativa", "mes", "accidentes", "danios_materiales_millones",
                     "heridos", "muertos", "mes_critico"]], width="stretch", hide_index=True)

# ---------------------------------------------------------------- Groq
st.divider()
st.subheader("🤖 Recomendaciones estratégicas con IA (Groq)")
api_key = obtener_api_key()

if not api_key:
    st.info("Agrega `GROQ_API_KEY` en `.streamlit/secrets.toml` (local) o en *Secrets* de "
            "Streamlit Community Cloud para activar esta sección.")
else:
    try:
        modelo_groq = detectar_modelo_groq(api_key)
        st.caption(f"Modelo activo detectado: `{modelo_groq}`")
    except Exception as e:
        modelo_groq = None
        st.error(f"No se pudo conectar con Groq: {e}")

    if modelo_groq and st.button("✨ Generar propuesta de impacto social", type="primary"):
        prom_estado = df[df["entidad_federativa"] == estado][["accidentes", "heridos", "muertos"]].mean()
        contexto = f"""
Contexto del análisis (datos oficiales SICT, datos.gob.mx):
- Entidad: {estado} | Mes: {mes}
- Escenario: {accidentes} accidentes, {heridos} heridos, {danios:.2f} millones MXN en daños materiales.
- Predicción del modelo de ML: {"MES CRÍTICO" if pred else "no crítico"} (probabilidad {proba:.1%} de tener ≥ {umbral} muertes).
- Promedio mensual del estado: {prom_estado['accidentes']:.1f} accidentes, {prom_estado['heridos']:.1f} heridos, {prom_estado['muertos']:.1f} muertes.
- Mes de temporada vacacional: {"sí" if mes_num in MESES_VACACIONES else "no"}.

Genera, en formato Markdown:
1. **Diagnóstico** breve del nivel de riesgo (2-3 líneas).
2. **5 acciones estratégicas** priorizadas para autoridades estatales (responsable sugerido, plazo y un indicador medible por acción).
3. **Impacto social esperado**: vidas, costos y grupos vulnerables (peatones, motociclistas, jóvenes).
4. **Una campaña de concientización** con nombre y mensaje clave.
"""
        with st.spinner("Generando recomendaciones..."):
            try:
                st.markdown(generar_recomendaciones(api_key, modelo_groq, contexto))
            except Exception as e:
                st.error(f"Error al generar la respuesta: {e}")

st.caption("Proyecto académico · ISOF CLASS · Las predicciones son orientativas y no sustituyen el análisis oficial.")
