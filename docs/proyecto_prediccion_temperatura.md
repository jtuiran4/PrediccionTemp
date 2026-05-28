# 🌡️ Predicción de Temperatura mediante Regresión Logística Binaria
### Dataset: Solar Irradiance & Temperature (2014)

---

## 1. Descripción General del Proyecto

Este proyecto tiene como objetivo desarrollar un sistema de predicción meteorológica basado en el algoritmo de **Regresión Logística Binaria**, utilizando datos históricos de temperatura e irradiancia solar registrados por hora.

La variable central del análisis es la **temperatura**, expresada en grados Celsius, que será discretizada en dos categorías para aplicar el modelo de clasificación binaria. La irradiancia solar actúa como predictor principal, junto con variables temporales como el año, mes, día y hora del registro.

El proyecto contempla las siguientes etapas:

1. Selección y exploración del dataset
2. Limpieza y transformación de los datos
3. Análisis Exploratorio de Datos (EDA)
4. Entrenamiento del modelo de Regresión Logística Binaria
5. Evaluación del modelo con métricas de clasificación
6. Despliegue en un panel web interactivo

---

## 2. Dataset

| Atributo | Detalle |
|---|---|
| **Nombre** | Solar Irradiance & Temperature Dataset |
| **Archivo** | Dataset proporcionado (Excel/CSV) |
| **Período** | 2014 |
| **Frecuencia** | Horaria |
| **Columnas** | 6 (Year, Month, Day, Hour, Temperature, Irradiance) |
| **Variable objetivo** | `Temperature (C)` |

---

## 3. Descripción de Columnas

| # | Columna | Tipo original | Descripción |
|---|---|---|---|
| 1 | `Year` | `int64` | Año del registro. |
| 2 | `Month` | `int64` | Mes del registro (1–12). |
| 3 | `Day` | `int64` | Día del mes del registro (1–31). |
| 4 | `Hour` | `int64` | Hora del día del registro (0–23). |
| 5 | `Temperature` | `float64` | **Temperatura del aire en grados Celsius.** Variable objetivo del proyecto. |
| 6 | `Irradiance` | `float64` | Irradiancia solar en W/m². Valores 0 en horas nocturnas. |

---

## 4. Variable Objetivo

La variable objetivo del modelo es **`Temperature`**.

Dado que es una variable continua, se realizará una **discretización binaria** para aplicar Regresión Logística Binaria:

| Categoría | Rango de Temperatura | Descripción |
|---|---|---|
| 🔵 **Baja (0)** | `Temperature < umbral` | Temperatura fría o moderada |
| 🔴 **Alta (1)** | `Temperature ≥ umbral` | Temperatura cálida o elevada |

> El umbral de clasificación se determinará durante el EDA, utilizando la **mediana** de la distribución de temperatura como punto de corte inicial.

```python
umbral = df["Temperature"].median()

def clasificar_temperatura(t):
    return 1 if t >= umbral else 0

df["temp_cat"] = df["Temperature"].apply(clasificar_temperatura)
```

---

## 5. Variables de Entrada (Features)

Las siguientes columnas serán usadas como variables predictoras del modelo:

| Variable | Columna | Justificación |
|---|---|---|
| Irradiancia solar | `Irradiance` | Principal fuente de calentamiento atmosférico |
| Mes | `Month` | Captura la variación estacional de temperatura |
| Día | `Day` | Variación intramensual |
| Hora | `Hour` | Ciclo diurno de temperatura (máximo en horas del mediodía) |

> `Year` será descartado si el dataset contiene un único año, ya que no aporta variabilidad.

---

## 6. Problemas de Calidad del Dataset

| Problema | Columna afectada | Cantidad estimada | Acción a tomar |
|---|---|---|---|
| Valores nulos | Por verificar | Por detectar | Imputar con media/mediana o eliminar filas |
| Filas duplicadas | Todo el dataset | Por detectar | Eliminar con `drop_duplicates()` |
| Tipo de dato incorrecto | Por verificar | Por revisar | Convertir con `pd.to_numeric()` o `pd.to_datetime()` |
| Ceros en Irradiancia nocturna | `Irradiance` | Horas sin sol | Son valores válidos (noche), no se eliminan |
| Outliers | `Temperature`, `Irradiance` | Por detectar | Analizar con IQR o Z-score |

---

## 7. Plan de Trabajo

```
📁 dataset.csv / .xlsx
        │
        ▼
┌─────────────────────┐
│  1. Carga de datos  │
│     pd.read_csv()   │
│     pd.read_excel() │
└────────┬────────────┘
         │
         ▼
┌───────────────────────────┐
│  2. Limpieza de datos     │
│  · Eliminar duplicados    │
│  · Tratar valores nulos   │
│  · Corregir tipos de dato │
│  · Detectar outliers      │
└────────┬──────────────────┘
         │
         ▼
┌──────────────────────────────┐
│  3. EDA                      │
│  · Distribución Temperature  │
│  · Distribución Irradiance   │
│  · Correlaciones             │
│  · Análisis por hora/mes     │
│  · Visualizaciones           │
└────────┬─────────────────────┘
         │
         ▼
┌──────────────────────────────────┐
│  4. Transformación               │
│  · Definir umbral (mediana)      │
│  · Discretizar Temperature (0/1) │
│  · Escalar variables numéricas   │
└────────┬─────────────────────────┘
         │
         ▼
┌──────────────────────────────────┐
│  5. Entrenamiento                │
│  · Train/Test split (80/20)      │
│  · LogisticRegression (sklearn)  │
│  · Ajuste de hiperparámetros     │
│  · Validación cruzada (k-fold)   │
└────────┬─────────────────────────┘
         │
         ▼
┌──────────────────────────────────┐
│  6. Evaluación                   │
│  · Accuracy, F1, Recall          │
│  · Curva ROC y AUC               │
│  · Matriz de confusión           │
│  · Coeficientes del modelo       │
└────────┬─────────────────────────┘
         │
         ▼
┌──────────────────────────────────┐
│  7. Dashboard web interactivo    │
│  · Ingreso de parámetros         │
│  · Predicción en tiempo real     │
│  · Visualización de métricas     │
└──────────────────────────────────┘
```

---

## 8. Tecnologías a Utilizar

| Categoría | Herramienta |
|---|---|
| Lenguaje | Python 3.10+ |
| Manipulación de datos | `pandas`, `numpy` |
| Visualización | `matplotlib`, `seaborn` |
| Machine Learning | `scikit-learn` |
| Exportación del modelo | `joblib` |
| Backend API | `Flask` o `FastAPI` |
| Frontend / Dashboard | HTML + CSS + JavaScript |

---

## 9. Resultados Esperados

- Un modelo de Regresión Logística Binaria capaz de predecir si la temperatura será **Alta o Baja** a partir de variables como la irradiancia solar, la hora del día y el mes.
- Precisión estimada superior al **80%**, aprovechando la fuerte correlación entre irradiancia solar y temperatura diurna.
- Un panel web donde el usuario ingrese irradiancia, hora, mes y día, y obtenga la predicción del nivel de temperatura junto con la probabilidad de pertenencia a cada clase y los coeficientes que justifican la decisión del modelo.

---

*Documento generado como parte del proyecto de Machine Learning — Regresión Logística Binaria aplicada a datos de temperatura e irradiancia solar.*
