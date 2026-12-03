"""
SemáforoVial MX 2.0 – Del pronóstico a la acción
Trabajo Final Integral ISOF CLASS · Categoría Movilidad
5 bases integradas: SICT (mes, día de la semana, red federal) · CONAPO (población) · INEGI ATUS
"""
import os
import re

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

import logica as lg

st.set_page_config(page_title="SemáforoVial MX", page_icon="🚦", layout="wide",
                   initial_sidebar_state="expanded")

# ====================================================================== estilo
AMBAR, AZUL, ROJO, VERDE, GRIS = "#F2A93B", "#5B8DEF", "#E5484D", "#3FA66B", "#8A94A8"
st.markdown("""
<style>
.block-container {padding-top: 1.6rem; max-width: 1350px;}
h1, h2, h3 {letter-spacing: .2px;}
.hero {background: linear-gradient(120deg,#17233F 0%,#1F2E52 60%,#2A3A63 100%);
  border:1px solid #2C3E66; border-radius:20px; padding:22px 28px; margin-bottom:18px;
  display:flex; align-items:center; gap:22px;}
.hero-lights {display:flex; flex-direction:column; gap:6px; background:#0E1629; padding:8px;
  border-radius:16px;}
.hero-lights span {width:18px; height:18px; border-radius:50%; display:block;}
.hero h1 {margin:0; font-size:2.1rem; color:#fff;}
.hero p {margin:.2rem 0 0; color:#B8C3DA; font-size:1rem;}
.anio {display:inline-block; background:#F2A93B; color:#0E1629; font-weight:800; font-size:1rem;
  padding:4px 14px; border-radius:999px; margin-left:12px; vertical-align:middle; letter-spacing:.5px;}
.chip {display:inline-block; background:#0E1629; border:1px solid #2C3E66; color:#C9D3E6;
  padding:3px 10px; border-radius:999px; font-size:.78rem; margin:6px 6px 0 0;}
.kpi {background:#17233F; border:1px solid #26365C; border-radius:16px; padding:16px 18px;
  min-height:138px; box-sizing:border-box; display:flex; flex-direction:column;}
.kpi .t {color:#9FB0CF; font-size:.82rem; text-transform:uppercase; letter-spacing:.6px;}
.kpi .v {font-size:1.9rem; font-weight:700; color:#fff; line-height:1.15; margin-top:4px;}
.kpi .s {color:#9FB0CF; font-size:.85rem; margin-top:2px;}
.semaforo {background:#17233F; border:1px solid #26365C; border-radius:20px; padding:22px;
  display:flex; gap:22px; align-items:center;}
.sem-box {background:#0B1222; border-radius:26px; padding:12px; display:flex;
  flex-direction:column; gap:10px;}
.sem-luz {width:54px; height:54px; border-radius:50%; opacity:.18;}
.sem-luz.on {opacity:1; box-shadow:0 0 26px currentColor;}
.sem-txt .lbl {font-size:1.5rem; font-weight:800;}
.sem-txt .pr {font-size:3rem; font-weight:800; color:#fff; line-height:1;}
.sem-txt .d {color:#B8C3DA; margin-top:6px;}
.hallazgo {background:#17233F; border-left:4px solid #F2A93B; border-radius:10px;
  padding:10px 14px; margin-bottom:8px; color:#DCE3F1;}
.factor {background:#17233F; border:1px solid #26365C; border-radius:14px; padding:12px 14px;
  margin-bottom:8px;}
.factor .f1 {display:flex; justify-content:space-between; font-weight:600; color:#fff;}
.factor .bar {height:8px; background:#0B1222; border-radius:6px; margin-top:8px; position:relative;}
.factor .fill {height:8px; border-radius:6px;}
.factor .mark {position:absolute; top:-4px; width:3px; height:16px; background:#C9D3E6;}
.factor .f2 {color:#9FB0CF; font-size:.82rem; margin-top:6px;}
.nota {color:#8A94A8; font-size:.82rem;}
.acerca-box {background:#17233F; border:1px solid #26365C; border-radius:16px; padding:20px 22px;}
.acerca-box h4 {margin:0 0 10px; color:#fff;}
.acerca-box ul {margin:0 0 14px 0; padding-left:20px; color:#DCE3F1;}
.acerca-box p {margin:4px 0; color:#DCE3F1;}
.pie {border-top:1px solid #26365C; margin-top:28px; padding-top:14px; color:#8A94A8; font-size:.8rem;}
.pie a {color:#9FB0CF;}
div[data-testid="stTabs"] button p {font-size:1rem; font-weight:600;}
</style>
""", unsafe_allow_html=True)


def mostrar(fig, **kw):
    fig.update_layout(template="plotly_dark", paper_bgcolor="rgba(0,0,0,0)",
                      plot_bgcolor="rgba(0,0,0,0)", font=dict(color="#DCE3F1", size=13),
                      margin=dict(l=10, r=10, t=50, b=10), legend=dict(orientation="h", y=-0.15))
    try:
        st.plotly_chart(fig, width="stretch", **kw)
    except Exception:
        st.plotly_chart(fig, use_container_width=True, **kw)


def tabla(df, **kw):
    try:
        st.dataframe(df, width="stretch", hide_index=True, **kw)
    except Exception:
        st.dataframe(df, use_container_width=True, hide_index=True, **kw)


def kpi(titulo, valor, sub="", color="#fff"):
    return (f'<div class="kpi"><div class="t">{titulo}</div>'
            f'<div class="v" style="color:{color}">{valor}</div><div class="s">{sub}</div></div>')


# ====================================================================== datos
@st.cache_data(show_spinner="Cargando las 5 bases de datos…")
def datos():
    return lg.cargar_datos()


@st.cache_resource(show_spinner="Cargando el modelo…")
def modelo():
    return lg.cargar_modelo()


@st.cache_resource(show_spinner="Calculando el riesgo de los 32 estados…")
def calculos(_paquete):
    d = datos()
    folds = lg.modelos_validacion(_paquete, d["dataset_estado_mes"])
    probs = lg.probabilidades_todos(_paquete, d["dataset_estado_mes"], folds)
    return folds, probs, lg.indice_prioridad(d["perfil_estado"], probs)


D = datos()
paquete = modelo()
EM, PERFIL = D["dataset_estado_mes"], D["perfil_estado"]
FOLDS, PROBS, PRIORIDAD = calculos(paquete)
NAC = lg.promedio_nacional(PERFIL)
UMBRAL = paquete["umbral_critico"]

# ====================================================================== barra lateral
with st.sidebar:
    st.markdown("## 🚦 SemáforoVial MX")
    st.markdown('<span class="anio" style="margin-left:0">📅 DATOS 2024</span>', unsafe_allow_html=True)
    st.caption("Elige un estado y un mes. Toda la app se actualiza con tu selección.")
    estados = PERFIL.sort_values("entidad")["entidad"].tolist()
    estado = st.selectbox("📍 Entidad federativa", estados, index=estados.index("Sinaloa"))
    mes = st.selectbox("🗓️ Mes", lg.MESES, format_func=str.capitalize, index=2)
    cve = int(PERFIL.loc[PERFIL["entidad"] == estado, "cve"].iloc[0])
    fila = EM[(EM["cve"] == cve) & (EM["mes"] == mes)].iloc[0]

    st.divider()
    st.markdown("### 🎛️ Simulador")
    st.caption("Parte de lo que ocurrió en 2024. Cambia los valores para evaluar un escenario "
               "futuro: *¿qué pasaría si en este mes de 2026 hubiera…?*")
    k = f"{cve}_{mes}"
    acc = st.number_input("Accidentes en el mes", 1, 500, int(fila["accidentes"]), key="a" + k)
    her = st.number_input("Personas heridas", 0, 500, int(fila["heridos"]), key="h" + k)
    dan = st.number_input("Daños (millones MXN)", 0.0, 60.0, float(fila["danios_materiales_millones"]),
                          step=0.1, format="%.2f", key="d" + k)
    simulado = (acc, her, round(dan, 2)) != (int(fila["accidentes"]), int(fila["heridos"]),
                                              round(float(fila["danios_materiales_millones"]), 2))
    if simulado:
        st.info("Estás evaluando un escenario simulado (por ejemplo, para 2026).")
    st.divider()
    st.markdown("### 🛡️ Simulador de políticas")
    st.caption("¿Cuántas vidas se salvarían si bajan ciertos tipos de accidente? "
               "Mueve las barras (% de reducción).")
    politicas = {}
    for f, (ico, nombre, _) in lg.POLITICAS.items():
        politicas[f] = st.slider(f"{ico} {nombre}", 0, 50, 0, 5, format="-%d%%", key=f"pol_{f}_{cve}") / 100
    hay_politicas = any(v > 0 for v in politicas.values())
    st.divider()
    st.caption("Datos 2024: SICT · CONAPO · INEGI (ATUS). Proyecto académico ISOF CLASS.")

entrada = lg.construir_entrada(fila, acc, dan, her, paquete["features"])
proba = float(lg.modelo_para(FOLDS, fila.name).predict_proba(entrada)[0][1])
pred = int(proba >= 0.5)
nivel, color, emoji = lg.nivel_riesgo(proba)
P = PERFIL.set_index("cve").loc[cve]
lugar_prio = int(PRIORIDAD.loc[PRIORIDAD["cve"] == cve, "lugar"].iloc[0])

# ====================================================================== encabezado
st.markdown(f"""
<div class="hero">
  <div class="hero-lights"><span style="background:{ROJO}"></span><span style="background:{AMBAR}">
  </span><span style="background:{VERDE}"></span></div>
  <div>
    <h1>SemáforoVial MX <span class="anio">DATOS 2024</span></h1>
    <p>Del pronóstico a la acción: <b>dónde, cuándo y por qué</b> intervenir para salvar vidas en las vías.</p>
    <span class="chip">🗂️ 5 bases de datos</span><span class="chip">📅 Año analizado: 2024</span>
    <span class="chip">🧠 Random Forest · {paquete['metricas']['accuracy_test']:.1%} de precisión</span>
    <span class="chip">🤖 Recomendaciones con Groq</span>
  </div>
</div>""", unsafe_allow_html=True)

c1, c2, c3, c4 = st.columns(4)
c1.markdown(kpi(f"Semáforo · {mes} · {'escenario' if simulado else '2024'}", f"{emoji} {proba:.0%}",
                nivel, color), unsafe_allow_html=True)
c2.markdown(kpi("Muertes por 100 mil hab. (2024)", f"{P['tasa_muertes_100k']:.2f}",
                f"Lugar {lg.ranking(PERFIL, 'tasa_muertes_100k', cve)} de 32 · nacional "
                f"{NAC['tasa_muertes_100k']:.2f}"), unsafe_allow_html=True)
c3.markdown(kpi("Letalidad (2024)", f"{P['letalidad']:.0%}",
                f"accidentes mortales · nacional {NAC['letalidad']:.0%}"),
            unsafe_allow_html=True)
c4.markdown(kpi("Prioridad nacional", f"#{lugar_prio}", "de 32 estados",
                AMBAR if lugar_prio <= 8 else "#fff"), unsafe_allow_html=True)
st.write("")

tabs = st.tabs(["🚦 Pronóstico", "🗺️ Mapa de riesgo", "🔍 ¿Por qué?", "🕐 ¿Cuándo?", "📊 Contexto",
                "🎯 Prioridad nacional", "🤖 Plan con IA", "🧠 Modelo y datos", "ℹ️ Acerca del proyecto"])

# ====================================================================== 1. PRONÓSTICO
with tabs[0]:
    izq, der = st.columns([1, 1.35])
    with izq:
        if simulado:
            explicacion = (f"<b>Escenario simulado:</b> si un mes de <b>{mes}</b> en {estado} (por ejemplo, "
                           f"en 2026) tuviera <b>{acc} accidentes</b> y <b>{her} heridos</b>, esta sería la "
                           f"probabilidad de que sea un <b>mes crítico</b> (≥ {UMBRAL} muertes).")
        else:
            explicacion = (f"En <b>{mes} de 2024</b>, {estado} tuvo un riesgo <b>{nivel.split()[-1]}</b>: "
                           f"con lo que registró ese mes, el modelo calcula un <b>{proba:.0%}</b> de riesgo "
                           f"que representa un <b>mes crítico</b> ({UMBRAL} o más muertes).")
        luces = "".join(
            f'<div class="sem-luz {"on" if c == color else ""}" style="background:{c};color:{c}"></div>'
            for c in [ROJO, AMBAR, VERDE])
        st.markdown(f"""
        <div class="semaforo">
          <div class="sem-box">{luces}</div>
          <div class="sem-txt">
            <div class="lbl" style="color:{color}">{nivel.upper()}</div>
            <div class="pr">{proba:.0%}</div>
            <div class="d">{explicacion}</div>
            <div class="d">Registro real de {mes} 2024: <b>{int(fila['muertos'])} muertes</b>
            {'· fue mes crítico' if fila['mes_critico'] else '· no fue crítico'}.</div>
          </div>
        </div>""", unsafe_allow_html=True)
        st.write("")
        st.markdown("#### 💡 Lo que dicen los datos")
        for h in lg.hallazgos(PERFIL, cve, D):
            h = re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", h)  # negritas reales dentro del HTML
            st.markdown(f'<div class="hallazgo">{h}</div>', unsafe_allow_html=True)

    with der:
        cal = PROBS[PROBS["cve"] == cve].sort_values("mes_num").copy()
        cal["Mes"] = cal["mes"].str[:3].str.capitalize()
        cal["color"] = cal["probabilidad"].map(lambda p: lg.nivel_riesgo(p)[1])
        fig = go.Figure()
        fig.add_bar(x=cal["Mes"], y=cal["probabilidad"], marker_color=cal["color"],
                    name="Riesgo estimado", text=[f"{p:.0%}" for p in cal["probabilidad"]],
                    textposition="outside",
                    hovertemplate="%{x}: %{y:.0%} de riesgo<extra></extra>")
        fig.add_scatter(x=cal["Mes"], y=cal["muertos"], yaxis="y2", mode="lines+markers",
                        name="Muertes reales 2024", line=dict(color="#C9D3E6", width=2),
                        hovertemplate="%{x}: %{y} muertes<extra></extra>")
        fig.add_shape(type="line", xref="paper", x0=0, x1=1, yref="y2", y0=UMBRAL, y1=UMBRAL,
                      line=dict(color=ROJO, dash="dot", width=2), opacity=.7)
        fig.add_annotation(xref="paper", x=0.01, yref="y2", y=UMBRAL, text=f"umbral crítico ({UMBRAL} muertes)",
                           showarrow=False, yshift=10, font=dict(color=ROJO, size=11), xanchor="left")
        fig.update_layout(title=f"Calendario de riesgo de {estado} · 2024", height=430,
                          yaxis=dict(title="Riesgo estimado", tickformat=".0%", range=[0, 1.15]),
                          yaxis2=dict(title="Muertes", overlaying="y", side="right",
                                      showgrid=False, rangemode="tozero"))
        mostrar(fig)
        st.markdown('<div class="nota">Cada mes lo estima un modelo que no vio ese mes durante el '
                    'entrenamiento (validación cruzada), para que el calendario sea honesto. '
                    '🟢 bajo &lt; 40% · 🟡 medio 40–69% · 🔴 alto ≥ 70%.</div>', unsafe_allow_html=True)

    # ------------------------------------------------ simulador de políticas
    st.markdown("---")
    st.markdown(f"### 🛡️ Simulador de políticas: ¿cuántas vidas se pueden salvar en {estado}?")
    imp_pol = lg.impacto_politicas(D["atus_combinaciones"], cve, politicas)
    if not hay_politicas:
        st.info("👈 Usa el **Simulador de políticas** de la barra lateral: elige qué tipo de accidente "
                "reducir (motos, alcohol, nocturnos…) y cuánto. Aquí verás las muertes y heridos "
                "que se evitarían en un año.")
    else:
        p1, p2, p3 = st.columns(3)
        p1.markdown(kpi("Muertes evitables al año", f"{imp_pol['muertes_evitadas']:.0f}",
                        f"de {imp_pol['muertes_base']} muertes en zonas urbanas "
                        f"(−{imp_pol['muertes_evitadas'] / max(imp_pol['muertes_base'], 1):.0%})", VERDE),
                    unsafe_allow_html=True)
        p2.markdown(kpi("Heridos evitables", f"{imp_pol['heridos_evitados']:,.0f}",
                        f"de {imp_pol['heridos_base']:,} heridos"), unsafe_allow_html=True)
        p3.markdown(kpi("Accidentes evitables", f"{imp_pol['accidentes_evitados']:,.0f}",
                        f"de {imp_pol['accidentes_base']:,} accidentes urbanos"), unsafe_allow_html=True)
        st.write("")
    filas = []
    for f, (ico, nombre, accion) in lg.POLITICAS.items():
        pf = imp_pol["por_factor"][f]
        filas.append({"Factor": f"{ico} {nombre}", "Política sugerida": accion,
                      "Muertes 2024 con este factor": pf["muertos_con_factor"],
                      "% de las muertes": pf["muertos_con_factor"] / max(imp_pol["muertes_base"], 1) * 100,
                      "Reducción simulada": politicas[f] * 100,
                      "Vidas salvadas (solo esta)": round(pf["muertes_evitadas_solo"], 1)})
    tabla(pd.DataFrame(filas), column_config={
        "% de las muertes": st.column_config.ProgressColumn("% de las muertes", min_value=0, max_value=100,
                                                            format="%.0f%%"),
        "Reducción simulada": st.column_config.NumberColumn(format="-%.0f%%"),
        "Vidas salvadas (solo esta)": st.column_config.NumberColumn(format="%.1f")})
    st.markdown('<div class="nota">Estimación directa con los accidentes urbanos y suburbanos de INEGI ATUS 2024 '
                '(no usa el modelo de ML, que no mide causas). Un accidente con varios factores se cuenta una '
                'sola vez en el total, por eso el total puede ser menor que la suma de la última columna. '
                'Supone que reducir un tipo de accidente reduce sus muertes en la misma proporción.</div>',
                unsafe_allow_html=True)

# ====================================================================== MAPA
ESCALA_SEMAFORO = [[0, VERDE], [0.3999, VERDE], [0.4, AMBAR], [0.6999, AMBAR], [0.7, ROJO], [1, ROJO]]


@st.cache_data(show_spinner="Cargando el mapa de México…")
def geojson():
    return lg.cargar_geojson()


with tabs[1]:
    st.markdown("### 🗺️ Mapa de riesgo por estado y mes · 2024")
    st.caption("Color de cada estado = riesgo de mes crítico (≥ 10 muertes) estimado por el modelo. "
               "🟢 bajo < 40% · 🟡 medio 40–69% · 🔴 alto ≥ 70%.")
    MAPA = lg.datos_mapa(PROBS)
    opciones = [m.capitalize() for m in lg.MESES] + ["Promedio anual"]
    c_a, c_b = st.columns([3, 1])
    with c_a:
        mes_mapa = st.select_slider("Mes", opciones, value=mes.capitalize(), key="mes_mapa")
    with c_b:
        animar = st.toggle("▶️ Animar los 12 meses", value=False)
    datos_m = MAPA[MAPA["Mes"] != "Promedio anual"] if animar else MAPA[MAPA["Mes"] == mes_mapa]
    hover = {"probabilidad": ":.0%", "muertos": True, "Real 2024": True, "Nivel": True,
             "x": False, "y": False, "cve": False, "Mes": False}
    gj = geojson()
    if gj:
        fig = px.choropleth(datos_m, geojson=gj, locations="cve", featureidkey="properties.cve",
                            color="probabilidad", range_color=(0, 1), color_continuous_scale=ESCALA_SEMAFORO,
                            hover_name="entidad", hover_data={k: v for k, v in hover.items()
                                                              if k not in ("x", "y")},
                            animation_frame="Mes" if animar else None,
                            labels={"probabilidad": "Riesgo", "muertos": "Muertes"})
        fig.update_geos(fitbounds="locations", visible=False, bgcolor="rgba(0,0,0,0)")
        fig.update_traces(marker_line_color="#0E1629", marker_line_width=1)
        sel = datos_m[datos_m["cve"] == cve].drop_duplicates("cve")
        fig.add_trace(go.Choropleth(geojson=gj, locations=sel["cve"], featureidkey="properties.cve",
                                    z=[1] * len(sel), colorscale=[[0, "rgba(0,0,0,0)"], [1, "rgba(0,0,0,0)"]],
                                    showscale=False, marker_line_color="#FFFFFF", marker_line_width=3,
                                    hoverinfo="skip"))
    else:
        fig = px.scatter(datos_m, x="x", y="y", color="probabilidad", text="abrev", hover_name="entidad",
                         hover_data=hover, range_color=(0, 1), color_continuous_scale=ESCALA_SEMAFORO,
                         animation_frame="Mes" if animar else None,
                         labels={"probabilidad": "Riesgo", "muertos": "Muertes"})
        fig.update_traces(marker=dict(symbol="square", size=62, line=dict(color="#0E1629", width=2)),
                          textfont=dict(color="#0E1629", size=13, family="Arial Black"))
        sel = lg.MOSAICO[cve]
        fig.add_scatter(x=[sel[0]], y=[-sel[1]], mode="markers", hoverinfo="skip", showlegend=False,
                        marker=dict(symbol="square-open", size=68, line=dict(color="#FFFFFF", width=3)))
        fig.update_xaxes(visible=False, range=[-0.7, 9.7])
        fig.update_yaxes(visible=False, range=[-4.7, 0.7], scaleanchor="x")
    fig.update_layout(height=560, coloraxis_colorbar=dict(title="Riesgo", tickformat=".0%"),
                      title=f"Riesgo estimado · {'2024 (animación)' if animar else mes_mapa + ' 2024'}")
    mostrar(fig)
    if not gj:
        st.markdown('<div class="nota">Mapa de mosaico: cada cuadro es un estado en su posición aproximada. '
                    'Si hay internet, la app descarga los contornos reales de México y los guarda en '
                    '<code>data/mexico_estados.geojson</code>.</div>', unsafe_allow_html=True)
    if not animar:
        dm = datos_m.sort_values("probabilidad", ascending=False)
        rojos = dm[dm["probabilidad"] >= 0.7]["entidad"].tolist()
        amar = dm[(dm["probabilidad"] >= 0.4) & (dm["probabilidad"] < 0.7)]["entidad"].tolist()
        r1, r2, r3 = st.columns(3)
        r1.markdown(kpi("🔴 Riesgo alto", f"{len(rojos)} estados", ", ".join(rojos[:6]) +
                        ("…" if len(rojos) > 6 else ""), ROJO), unsafe_allow_html=True)
        r2.markdown(kpi("🟡 Riesgo medio", f"{len(amar)} estados", ", ".join(amar[:6]) +
                        ("…" if len(amar) > 6 else ""), AMBAR), unsafe_allow_html=True)
        r3.markdown(kpi("🟢 Riesgo bajo", f"{32 - len(rojos) - len(amar)} estados", ""), unsafe_allow_html=True)
    st.write("")
    calor = MAPA[MAPA["mes_num"] <= 12].pivot_table(index="entidad", columns="mes_num", values="probabilidad")
    calor = calor.loc[calor.mean(axis=1).sort_values(ascending=False).index]
    calor.columns = [m[:3].capitalize() for m in lg.MESES]
    fig = px.imshow(calor, color_continuous_scale=ESCALA_SEMAFORO, zmin=0, zmax=1, aspect="auto",
                    labels=dict(color="Riesgo", x="Mes", y=""), title="Todos los estados, mes por mes")
    fig.update_traces(hovertemplate="%{y} · %{x}: %{z:.0%}<extra></extra>", xgap=2, ygap=2)
    fig.update_layout(height=880, coloraxis_colorbar=dict(tickformat=".0%"))
    mostrar(fig)

# ====================================================================== 2. POR QUÉ
with tabs[2]:
    st.markdown(f"### ¿Por qué ocurren los accidentes en {estado}? · 2024")
    st.caption("Perfil de los accidentes urbanos y suburbanos (INEGI ATUS 2024) comparado con el "
               "promedio nacional. La línea blanca marca el promedio del país.")
    comp = lg.comparar_factores(PERFIL, cve)
    a, b = st.columns([1.1, 1])
    with a:
        escala = max(comp["estado"].max(), comp["nacional"].max()) * 1.15
        for r in comp.itertuples():
            arriba = r.veces >= 1.1
            col = ROJO if r.veces >= 1.3 else AMBAR if arriba else VERDE
            texto = (f"{r.veces:.1f} veces el promedio nacional" if arriba
                     else "por debajo o similar al promedio nacional")
            st.markdown(f"""
            <div class="factor"><div class="f1"><span>{r.icono} {r.factor}</span>
            <span style="color:{col}">{r.estado:.1%}</span></div>
            <div class="bar"><div class="fill" style="width:{r.estado / escala * 100:.1f}%;background:{col}"></div>
            <div class="mark" style="left:{r.nacional / escala * 100:.1f}%"></div></div>
            <div class="f2">Nacional {r.nacional:.1%} · {texto}</div></div>""", unsafe_allow_html=True)
    with b:
        tipo = D["atus_tipo"][D["atus_tipo"]["cve"] == cve].sort_values("muertos", ascending=False)
        fig = px.bar(tipo.head(8).sort_values("muertos"), x="muertos", y="tipo", orientation="h",
                     text="muertos", color_discrete_sequence=[ROJO],
                     title="Tipos de accidente que más vidas cobran")
        fig.update_layout(height=330, xaxis_title="Muertes", yaxis_title="")
        mostrar(fig)
        vic = D["atus_victimas"][D["atus_victimas"]["cve"] == cve]
        vic = vic.melt(id_vars="usuario", value_vars=["muertos", "heridos"],
                       var_name="Resultado", value_name="Personas")
        fig = px.bar(vic, x="usuario", y="Personas", color="Resultado", barmode="group",
                     color_discrete_map={"muertos": ROJO, "heridos": AMBAR}, log_y=True,
                     title="¿Quiénes son las víctimas? (escala logarítmica)")
        fig.update_layout(height=320, xaxis_title="")
        mostrar(fig)
    causa = D["atus_causa"][D["atus_causa"]["cve"] == cve].sort_values("accidentes", ascending=False)
    total = causa["accidentes"].sum()
    st.markdown("**Causa presunta de los accidentes:** " + " · ".join(
        f"{r.causa} **{r.accidentes / total:.1%}**" for r in causa.itertuples()))
    st.markdown(f'<div class="nota">Conductor responsable: {P["atus_pct_hombre"]:.0%} hombres. '
                'El alcohol está subregistrado: en muchos casos se anota "se ignora".</div>',
                unsafe_allow_html=True)

# ====================================================================== 3. CUÁNDO
with tabs[3]:
    st.markdown(f"### ¿Cuándo ocurren los accidentes en {estado}? · 2024")
    a, b = st.columns(2)
    with a:
        dia = pd.DataFrame({"Día": lg.DIAS_ES,
                            "Accidentes": [P[f"acc_{d}"] for d in lg.DIAS],
                            "Accidentes mortales": [P[f"mort_{d}"] for d in lg.DIAS]})
        fig = px.bar(dia.melt(id_vars="Día", var_name="Tipo", value_name="Total"), x="Día", y="Total",
                     color="Tipo", barmode="group", color_discrete_map={
                         "Accidentes": AZUL, "Accidentes mortales": ROJO},
                     title="Por día de la semana (SICT)")
        fig.update_layout(height=360, xaxis_title="")
        mostrar(fig)
    with b:
        luz = pd.DataFrame({"Condición": ["Día", "Crepúsculo", "Noche", "Alumbrado público"],
                            "Mortales": [P["mort_luz_dia"], P["mort_luz_crepusculo"],
                                         P["mort_luz_noche"], P["mort_luz_alumbrado_publico"]]})
        fig = px.pie(luz, names="Condición", values="Mortales", hole=.55,
                     color_discrete_sequence=[AMBAR, "#B07CE8", "#2E4A8A", AZUL],
                     title="Accidentes mortales según la luz (SICT)")
        fig.update_layout(height=360)
        mostrar(fig)
    hora = D["atus_hora"][D["atus_hora"]["cve"] == cve].sort_values("hora")
    fig = go.Figure()
    fig.add_vrect(x0=-0.5, x1=5.5, fillcolor="#2E4A8A", opacity=.25, line_width=0)
    fig.add_vrect(x0=19.5, x1=23.5, fillcolor="#2E4A8A", opacity=.25, line_width=0,
                  annotation_text="noche", annotation_position="top left")
    fig.add_bar(x=hora["hora"], y=hora["accidentes"], name="Accidentes", marker_color=AZUL)
    fig.add_scatter(x=hora["hora"], y=hora["muertos"], name="Muertes", yaxis="y2",
                    mode="lines+markers", line=dict(color=ROJO, width=3))
    fig.update_layout(title="Por hora del día (INEGI ATUS, zonas urbanas)", height=380,
                      xaxis=dict(title="Hora", dtick=1), yaxis_title="Accidentes",
                      yaxis2=dict(title="Muertes", overlaying="y", side="right", showgrid=False))
    mostrar(fig)
    serie = EM[EM["cve"] == cve].sort_values("mes_num")
    fig = px.line(serie, x=serie["mes"].str[:3].str.capitalize(), y=["accidentes", "heridos", "muertos"],
                  markers=True, color_discrete_sequence=[AZUL, AMBAR, ROJO],
                  title="Mes a mes en 2024 (SICT)")
    fig.update_layout(height=340, xaxis_title="", yaxis_title="Personas / accidentes",
                      legend_title="")
    mostrar(fig)

# ====================================================================== 4. CONTEXTO
with tabs[4]:
    st.markdown(f"### {estado} en contexto nacional · 2024")
    k1, k2, k3, k4, k5 = st.columns(5)
    k1.markdown(kpi("Población 2024", f"{P['poblacion'] / 1e6:.2f} M", "CONAPO"), unsafe_allow_html=True)
    k2.markdown(kpi("Muertes 2024", f"{int(P['muertos'])}", f"{int(P['heridos'])} heridos · "
                    f"{int(P['accidentes'])} accidentes"), unsafe_allow_html=True)
    k3.markdown(kpi("Red federal", f"{P['km_red_federal']:,.0f} km",
                    f"{P['km_4_carriles']:,.0f} km de 4 carriles"), unsafe_allow_html=True)
    k4.markdown(kpi("Accidentes / 100 km", "N/D" if pd.isna(P["accidentes_100km"]) else
                    f"{P['accidentes_100km']:.1f}", f"nacional {NAC['accidentes_100km']:.1f}"),
                unsafe_allow_html=True)
    k5.markdown(kpi("Daños 2024", f"${P['danios_millones']:,.1f} M", "millones de pesos"),
                unsafe_allow_html=True)
    st.write("")
    metricas = {"Muertes por 100 mil habitantes": "tasa_muertes_100k",
                "Muertes totales": "muertos", "Letalidad (% de accidentes mortales)": "letalidad",
                "Accidentes por cada 100 km de red federal": "accidentes_100km",
                "Accidentes por 100 mil habitantes": "tasa_accidentes_100k"}
    eleccion = st.radio("Ordenar estados por:", list(metricas), horizontal=True)
    col = metricas[eleccion]
    rk = PERFIL.dropna(subset=[col]).sort_values(col)
    rk["color"] = rk["cve"].map(lambda c: AMBAR if c == cve else "#3B4F7A")
    fig = go.Figure(go.Bar(x=rk[col], y=rk["entidad"], orientation="h", marker_color=rk["color"],
                           text=rk[col].map(lambda v: f"{v:.0%}" if col == "letalidad" else
                                            f"{v:,.2f}" if v < 100 else f"{v:,.0f}"),
                           textposition="outside"))
    fig.update_layout(title=f"Ranking nacional 2024: {eleccion}", height=820, xaxis_title="",
                      yaxis_title="", margin=dict(l=10, r=40, t=50, b=10))
    mostrar(fig)
    st.markdown('<div class="nota">💡 Cambia entre "Muertes totales" y "Muertes por 100 mil habitantes": '
                'los estados más poblados dejan de encabezar la lista y aparecen los de mayor riesgo real '
                'por persona. La Ciudad de México no tiene km de red federal libre de peaje en la base '
                'de infraestructura.</div>', unsafe_allow_html=True)

# ====================================================================== 5. PRIORIDAD
with tabs[5]:
    st.markdown("### 🎯 ¿A qué estados atender primero? · 2024")
    st.caption("Índice de prioridad (0–100) = 40% riesgo promedio estimado por el modelo + 40% muertes "
               "por 100 mil habitantes + 20% letalidad. Es una herramienta de apoyo para ordenar "
               "la atención, no un dato oficial.")
    a, b = st.columns([1.25, 1])
    with a:
        t = PRIORIDAD[["lugar", "entidad", "indice", "prob_media", "meses_alto_riesgo",
                       "tasa_muertes_100k", "letalidad", "muertos", "factor_principal"]].copy()
        t["prob_media"] *= 100
        t["letalidad"] *= 100
        tabla(t, height=640, column_config={
            "lugar": st.column_config.NumberColumn("#", width="small"),
            "entidad": "Estado",
            "indice": st.column_config.ProgressColumn("Índice", min_value=0, max_value=100, format="%.0f"),
            "prob_media": st.column_config.NumberColumn("Riesgo prom.", format="%.0f%%"),
            "meses_alto_riesgo": st.column_config.NumberColumn("Meses 🔴"),
            "tasa_muertes_100k": st.column_config.NumberColumn("Muertes/100k", format="%.2f"),
            "letalidad": st.column_config.NumberColumn("Letalidad", format="%.0f%%"),
            "muertos": st.column_config.NumberColumn("Muertes"),
            "factor_principal": "Factor principal (vs. nacional)"})
    with b:
        sc = PRIORIDAD.copy()
        sc["sel"] = sc["cve"].map(lambda c: estado if c == cve else "Otros estados")
        fig = px.scatter(sc, x="tasa_muertes_100k", y="prob_media", size="muertos", color="indice",
                         color_continuous_scale=[[0, VERDE], [.5, AMBAR], [1, ROJO]],
                         hover_name="entidad", size_max=42,
                         labels={"tasa_muertes_100k": "Muertes por 100 mil hab.",
                                 "prob_media": "Riesgo promedio estimado", "indice": "Índice"},
                         title="Mapa de prioridad (tamaño = muertes)")
        sel = sc[sc["cve"] == cve]
        fig.add_annotation(x=float(sel["tasa_muertes_100k"].iloc[0]), y=float(sel["prob_media"].iloc[0]),
                           text=f"<b>{estado}</b>", showarrow=True, arrowcolor="#fff",
                           font=dict(color="#fff"))
        for r in sc.head(5).itertuples():
            if r.cve != cve:
                fig.add_annotation(x=r.tasa_muertes_100k, y=r.prob_media, text=r.entidad,
                                   showarrow=False, yshift=16, font=dict(size=11, color="#C9D3E6"))
        fig.update_layout(height=640, yaxis_tickformat=".0%")
        mostrar(fig)

# ====================================================================== 6. PLAN IA
MODELOS_PREFERIDOS = ["llama-3.3-70b-versatile", "openai/gpt-oss-120b",
                      "meta-llama/llama-4-maverick-17b-128e-instruct", "openai/gpt-oss-20b",
                      "llama-3.1-8b-instant"]
EXCLUIR = ("whisper", "guard", "tts", "playai", "orpheus", "prompt")


def api_key():
    try:
        return st.secrets["GROQ_API_KEY"]
    except Exception:
        return os.environ.get("GROQ_API_KEY")


@st.cache_data(ttl=3600, show_spinner=False)
def detectar_modelo_groq(key: str) -> str:
    from groq import Groq
    activos = [m.id for m in Groq(api_key=key).models.list().data if getattr(m, "active", True)]
    for m in MODELOS_PREFERIDOS:
        if m in activos:
            return m
    otros = [m for m in activos if not any(x in m.lower() for x in EXCLUIR)]
    if not otros:
        raise RuntimeError("No hay modelos de texto activos en Groq.")
    return otros[0]


with tabs[6]:
    st.markdown(f"### 🤖 Plan de acción para {estado} · {mes} (datos 2024)")
    st.caption("Groq recibe la predicción, el perfil completo de las 5 bases (factores de riesgo, días, "
               "horas, víctimas, población e infraestructura) y las políticas que simulaste, y propone "
               "acciones concretas.")
    key = api_key()
    clave_plan = (k, acc, her, round(dan, 2), tuple(politicas.values()))
    contexto = lg.contexto_groq(PERFIL, D, cve, mes, {"accidentes": acc, "heridos": her, "danios": dan},
                                proba, pred, PRIORIDAD, UMBRAL, politicas)
    if not key:
        st.info("Agrega `GROQ_API_KEY` en `.streamlit/secrets.toml` (local) o en *Secrets* de Streamlit "
                "Community Cloud para activar esta sección.")
    else:
        try:
            modelo_groq = detectar_modelo_groq(key)
            st.caption(f"Modelo activo detectado automáticamente: `{modelo_groq}`")
        except Exception as e:
            modelo_groq = None
            st.error(f"No se pudo conectar con Groq: {e}")
        if modelo_groq and st.button("✨ Generar plan de acción", type="primary"):
            from groq import Groq
            with st.spinner("Analizando las 5 bases y redactando el plan…"):
                try:
                    r = Groq(api_key=key).chat.completions.create(
                        model=modelo_groq, temperature=0.5, max_tokens=1400,
                        messages=[{"role": "system", "content":
                                   "Eres consultor experto en seguridad vial y políticas públicas en "
                                   "México. Propones acciones concretas, viables y medibles alineadas con "
                                   "la Ley General de Movilidad y Seguridad Vial. Respondes en español y "
                                   "solo con las cifras del contexto."},
                                  {"role": "user", "content": contexto}])
                    st.session_state["plan"] = (clave_plan, r.choices[0].message.content)
                except Exception as e:
                    st.error(f"Error al generar el plan: {e}")
        if st.session_state.get("plan", (None,))[0] == clave_plan:
            plan = st.session_state["plan"][1]
            st.markdown(plan)
            st.download_button("⬇️ Descargar plan (.md)", plan,
                               file_name=f"plan_{estado}_{mes}.md".replace(" ", "_"))
    with st.expander("Ver la información que se envía a Groq"):
        st.code(contexto, language="markdown")

# ====================================================================== 7. MODELO Y DATOS
with tabs[7]:
    m, comp_m = paquete["metricas"], paquete["comparacion"]
    st.markdown("### 🧠 El modelo")
    k1, k2, k3, k4 = st.columns(4)
    k1.markdown(kpi("Accuracy (prueba 20%)", f"{m['accuracy_test']:.1%}", "requisito ≥ 80%", VERDE),
                unsafe_allow_html=True)
    k2.markdown(kpi("Validación cruzada", f"{m['accuracy_cv_media']:.1%}",
                    f"± {m['accuracy_cv_std']:.1%} (5 particiones)"), unsafe_allow_html=True)
    k3.markdown(kpi("Meses críticos detectados", f"{paquete['recall_critico']:.0%}",
                    "de los meses críticos reales (prueba)"), unsafe_allow_html=True)
    k4.markdown(kpi("Línea base", f"{m['linea_base']:.1%}", "responder siempre 'no crítico'"),
                unsafe_allow_html=True)
    st.write("")
    a, b = st.columns(2)
    with a:
        cmp = pd.DataFrame({"Versión": ["v1 · solo SICT (7 var.)"] * 2 + ["v2 · SICT + ATUS (16 var.)"] * 2,
                            "Medida": ["Validación cruzada", "Prueba"] * 2,
                            "Accuracy": [comp_m["v1_solo_sict"]["cv"], comp_m["v1_solo_sict"]["test"],
                                         comp_m["v2_sict_atus"]["cv"], comp_m["v2_sict_atus"]["test"]]})
        fig = px.bar(cmp, x="Medida", y="Accuracy", color="Versión", barmode="group", text_auto=".1%",
                     color_discrete_sequence=[GRIS, AMBAR], title="Antes vs. después de integrar ATUS")
        fig.update_layout(height=360, yaxis=dict(tickformat=".0%", range=[0.6, 0.92]), xaxis_title="")
        mostrar(fig)
        cm = m["matriz_confusion"]
        fig = px.imshow(cm, text_auto=True, color_continuous_scale=["#17233F", AMBAR],
                        x=["Pred: no crítico", "Pred: crítico"], y=["Real: no crítico", "Real: crítico"],
                        title="Matriz de confusión (77 meses de prueba)")
        fig.update_layout(height=330, coloraxis_showscale=False)
        mostrar(fig)
    with b:
        imp = pd.Series(paquete["importancias"]).rename(index=paquete["etiquetas"]).sort_values()
        fuente = ["INEGI ATUS" if "%" in i or "ATUS" in i else "SICT" for i in imp.index]
        fig = px.bar(x=imp.values, y=imp.index, orientation="h", color=fuente,
                     color_discrete_map={"SICT": AZUL, "INEGI ATUS": AMBAR},
                     title="¿Qué variables usa más el modelo?")
        fig.update_layout(height=700, xaxis_title="Importancia", yaxis_title="", legend_title="Fuente")
        mostrar(fig)
    st.markdown("### 🗂️ Las 5 bases de datos (todas del año 2024)")
    tabla(pd.DataFrame(lg.FUENTES, columns=["Base", "Institución", "Dónde", "Nivel", "Para qué se usa",
                                            "Enlace"]),
          column_config={"Enlace": st.column_config.LinkColumn("Enlace", display_text="Abrir")})
    st.markdown("""
<div class="nota">
<b>Notas metodológicas.</b> Todas las bases corresponden a 2024 y se unen por entidad federativa
(y por mes en el caso de ATUS). ATUS cubre accidentes en zonas urbanas y suburbanas, por lo que se usa
como perfil descriptivo y sus cifras no se suman a las de la SICT. Objetivo del modelo: mes crítico =
{u} o más muertes (SICT). RandomForestClassifier (300 árboles, profundidad 8), 80/20 estratificado.
Con un solo año de datos (384 registros), las predicciones son orientativas.
</div>""".format(u=UMBRAL), unsafe_allow_html=True)

# ====================================================================== 9. ACERCA DEL PROYECTO
INTEGRANTES = ["Evelyn Paola Rendón García", "Yuriana Cervera Mendivil"]
CURSO = "Proyecto Final ISOF CLASS"
DOCENTE = "Dra. Aiblis Susej Herrera Palafox"
VERSION = "2.0"

with tabs[8]:
    st.markdown('<p style="color:#F2A93B;font-weight:700;letter-spacing:1px;margin:0">ACERCA</p>',
                unsafe_allow_html=True)
    st.markdown("## Acerca del proyecto")
    izq, der = st.columns([1.6, 1])
    with izq:
        st.markdown("""
**SemáforoVial MX** es una plataforma para que autoridades de movilidad, seguridad vial y
gobiernos estatales entiendan **dónde, cuándo y por qué** ocurren las muertes por accidentes de
tránsito en México, y qué acciones pueden reducirlas.

Integra tres componentes:

1. **Datos abiertos oficiales:** cinco bases de 2024 de la SICT, CONAPO (datos.gob.mx) e INEGI,
   unidas por estado y mes.
2. **Aprendizaje automático:** un modelo Random Forest que estima el riesgo de que un estado tenga
   un mes crítico (10 o más muertes), un simulador de escenarios y un simulador de políticas para
   calcular cuántas vidas se podrían salvar.
3. **Inteligencia artificial:** planes de acción generados con Groq a partir del perfil de cada
   estado, alineados con la Ley General de Movilidad y Seguridad Vial.

Es un proyecto académico: no es un producto oficial de la SICT, CONAPO ni INEGI, ni cuenta con su aval.
""")
    with der:
        lista = "".join(f"<li>{n}</li>" for n in INTEGRANTES)
        st.markdown(f"""
<div class="acerca-box">
  <h4>Integrantes</h4>
  <ul>{lista}</ul>
  <p><b>Curso:</b> {CURSO}</p>
  <p><b>Docente:</b> {DOCENTE}</p>
  <p><b>Categoría:</b> Movilidad (datos.gob.mx)</p>
  <p><b>Año de los datos:</b> 2024</p>
  <p><b>Versión:</b> {VERSION}</p>
</div>""", unsafe_allow_html=True)

    st.markdown("### Tecnología")
    st.markdown("Python · pandas · Streamlit · scikit-learn (Random Forest) · Plotly · "
                "Groq (modelos de lenguaje) · datos.gob.mx · INEGI")
    st.markdown("### Créditos de datos")
    st.markdown("\n".join(
        f"- Fuente: {inst}, *{base}*, {donde}. [Ver fuente]({url})"
        for base, inst, donde, _, _, url in lg.FUENTES))
    st.markdown("- Contornos de los estados: GeoJSON público de los estados de México (cuando hay internet).")

st.markdown(f"""
<div class="pie">
Fuentes: SICT (Accidentes de tránsito por mes y por día de la semana; Red Federal pavimentada 2024),
CONAPO (Población a inicio de año), INEGI (ATUS 2024), vía datos.gob.mx e inegi.org.mx.<br>
SemáforoVial MX, versión {VERSION}. {" y ".join(INTEGRANTES)}. {CURSO} · {DOCENTE}.
Proyecto académico; no es una publicación oficial de la SICT, CONAPO ni INEGI.
</div>""", unsafe_allow_html=True)
