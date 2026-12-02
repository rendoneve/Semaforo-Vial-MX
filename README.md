# 🚦 SemáforoVial MX 2.0: del pronóstico a la acción

**Trabajo Final Integral – ISOF CLASS** · Categoría **Movilidad** · [datos.gob.mx](https://www.datos.gob.mx)

Aplicación que predice si un estado tendrá un **mes crítico en mortalidad vial** (10 o más personas fallecidas) y explica **dónde, cuándo y por qué** intervenir. Integra **5 bases de datos oficiales de 2024** y genera planes de acción con **Groq API**.

## 🗂️ Bases de datos (2024)

| # | Base | Institución | Nivel | Para qué se usa |
|---|---|---|---|---|
| 1 | [Accidentes de tránsito por mes](https://www.datos.gob.mx/dataset/accidentes_transito) | SICT · datos.gob.mx | Estado × mes | Base del modelo |
| 2 | [Accidentes de tránsito por día de la semana](https://www.datos.gob.mx/dataset/accidentes_transito) | SICT · datos.gob.mx | Estado | Días y condiciones de luz de los accidentes mortales |
| 3 | [Población a inicio de año](https://www.datos.gob.mx/dataset/proyecciones-de-poblacion) | CONAPO · datos.gob.mx | Estado | Tasas por 100 mil habitantes |
| 4 | [Red Federal pavimentada 2024](https://www.datos.gob.mx/dataset/red_federal_pavimentada) | SICT · datos.gob.mx | Tramo | Km de red federal y accidentes por cada 100 km |
| 5 | [ATUS 2024](https://www.inegi.org.mx/programas/accidentes/default.html) | INEGI | Accidente (374,949) | Tipo, causa, hora, alcohol, cinturón, motocicletas, víctimas |

> ATUS cubre zonas urbanas y suburbanas: se usa como **perfil descriptivo** y sus cifras no se suman a las de la SICT.

## 🧠 Modelo

| | v1 (solo SICT) | **v2 (SICT + ATUS)** |
|---|---|---|
| Variables | 7 | **16** |
| Validación cruzada (5 particiones) | 83.1% | **84.6%** |
| accuracy_score (prueba 20%) | 83.1% | **83.1%** |
| Meses críticos detectados (prueba) | 65% | **74%** |

- **y:** `mes_critico` = 1 si hubo ≥ 10 muertes en el estado y mes (30% de los meses).
- **X:** accidentes, daños, heridos, mes, vacaciones, costo y heridos por accidente (SICT) + accidentes urbanos y % con motocicleta, atropellamientos, alcohol, noche, fin de semana, suburbana, salida del camino y sin cinturón (ATUS, mismo estado y mes).
- **Algoritmo:** `RandomForestClassifier(n_estimators=300, max_depth=8)`.
- El semáforo y el calendario de la app usan **validación cruzada**: cada mes lo estima un modelo que no lo vio al entrenar.

## 📱 La app (8 secciones)

1. **🚦 Pronóstico:** semáforo, calendario de riesgo de 12 meses, hallazgos clave y simulador de políticas (vidas que se salvarían).
1. **🗺️ Mapa de riesgo:** México coloreado por riesgo en cada mes (con animación de los 12 meses) y mapa de calor estado × mes. Usa los contornos reales de los estados si hay internet (se guardan en `data/mexico_estados.geojson`); si no, un mapa de mosaico.
2. **🔍 ¿Por qué?:** factores de riesgo del estado contra el promedio nacional, tipos de accidente más mortales, víctimas y causas.
3. **🕐 ¿Cuándo?:** día de la semana, luz (día/noche), hora del día y mes a mes.
4. **📊 Contexto:** población, red federal y ranking nacional con 5 métricas (el ranking cambia al ajustar por habitante).
5. **🎯 Prioridad nacional:** índice 0–100 para decidir qué estados atender primero.
6. **🤖 Plan con IA:** Groq (con detección dinámica de modelo) redacta un plan con acciones, horarios, responsables e indicadores.
7. **🧠 Modelo y datos:** métricas, antes y después, importancia de variables y fuentes.

## 🗂️ Estructura
```
semaforovial-mx/
├── app.py                 # Interfaz Streamlit
├── logica.py              # Cálculos (comparativos, índice, contexto para Groq)
├── preparar_datos.py      # Une las 5 bases → data/procesado/
├── entrenar_modelo.py     # Entrena y exporta modelo/modelo_accidentes.pkl
├── data/raw/              # Bases originales
├── data/procesado/        # Bases integradas (las que usa la app)
├── modelo/modelo_accidentes.pkl
├── .streamlit/config.toml # Tema visual
└── requirements.txt
```

## ▶️ Ejecutar (Windows)
```powershell
cd C:\Users\Eveboba\Documents\Proyectos\semaforovial-mx
.venv\Scripts\activate
pip install -r requirements.txt
python preparar_datos.py      # solo si cambian los datos crudos
python entrenar_modelo.py
streamlit run app.py
```

## ☁️ Despliegue
GitHub → [share.streamlit.io](https://share.streamlit.io) → `app.py` → en **Secrets** pegar `GROQ_API_KEY = "gsk_..."`.
`data/procesado/` y `modelo/` sí se suben. Los dos archivos crudos más pesados (población y ATUS) están en `.gitignore`.
