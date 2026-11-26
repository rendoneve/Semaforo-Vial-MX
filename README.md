# 🚦 SemáforoVial MX

**Trabajo Final Integral – ISOF CLASS** · Categoría **Movilidad** · [datos.gob.mx](https://www.datos.gob.mx)

Aplicación que predice si un mes será **crítico en mortalidad vial** (10 o más personas fallecidas) para una entidad federativa y genera recomendaciones de seguridad vial con **Groq API**.

## 📊 Datos
- **Dataset:** *Accidentes de tránsito por mes* (SICT), datos.gob.mx → Movilidad.
- **Archivo:** `data/accidentes_mes.csv`: 384 registros (32 entidades × 12 meses).
- **Columnas originales:** `entidad_federativa, mes, accidentes, danios_materiales_millones, heridos, muertos`.

## 🧹 Limpieza (pandas)
Normalización de texto y acentos en los nombres de estados, conversión numérica, eliminación de nulos, duplicados, negativos y meses inválidos.

## 🧠 Modelo (scikit-learn)
| | |
|---|---|
| **Variables de entrada (X)** | `accidentes`, `danios_materiales_millones`, `heridos`, `mes_num`, `vacaciones`, `costo_promedio_accidente`, `heridos_por_accidente` (7 columnas) |
| **Variable objetivo (y)** | `mes_critico` = 1 si `muertos ≥ 10`, 0 si no (30% de los meses son críticos) |
| **Algoritmo** | `RandomForestClassifier(n_estimators=300, max_depth=8)` |
| **accuracy_score (prueba 20%)** | **83.1%** |
| **Validación cruzada 5-fold** | 83.1% ± 3.9% |
| **Línea base** (siempre "no crítico") | 70.1% |

`muertos` **no** se usa como entrada: es la variable que define el objetivo.

## 🗂️ Estructura
```
semaforovial-mx/
├── app.py                      # Dashboard Streamlit + Groq
├── entrenar_modelo.py          # Limpieza + entrenamiento + exportación .pkl
├── data/accidentes_mes.csv     # Dataset oficial
├── data/accidentes_limpio.csv  # Dataset limpio (lo genera el script)
├── modelo/modelo_accidentes.pkl  # (lo genera el script)
├── requirements.txt
└── .streamlit/secrets.toml.example
```

## ▶️ Ejecutar localmente (Windows)
```powershell
cd C:\Users\Eveboba\Documents\Proyectos\semaforovial-mx
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
python entrenar_modelo.py
copy .streamlit\secrets.toml.example .streamlit\secrets.toml   # y pega tu GROQ_API_KEY
streamlit run app.py
```

## ☁️ Despliegue en Streamlit Community Cloud
1. Sube el proyecto a GitHub (`secrets.toml` queda fuera gracias a `.gitignore`). Sube también `modelo/modelo_accidentes.pkl`.
2. Entra a [share.streamlit.io](https://share.streamlit.io) → **Create app** → elige el repo, rama `main` y archivo `app.py`.
3. En **Advanced settings → Secrets** pega `GROQ_API_KEY = "gsk_..."`.
4. Deploy.

## 🎤 Guion de exposición (4 min)
1. **Categoría y dataset (45 s):** Movilidad; accidentes de tránsito por mes de la SICT; 32 estados × 12 meses. Problema: anticipar meses con muchas muertes viales.
2. **Variables y precisión (1 min):** 7 variables de entrada; y = mes crítico (≥ 10 muertes); Random Forest con 83.1% de precisión contra 70.1% de la línea base; las variables más importantes son accidentes, daños y heridos.
3. **Propuesta de Groq (1 min):** detecta el modelo activo y genera diagnóstico, 5 acciones con indicador, impacto social y una campaña.
4. **Demo en vivo (1 min 15 s):** Sinaloa, marzo → probabilidad; subir los heridos → ver cómo cambia el riesgo → generar la propuesta.
