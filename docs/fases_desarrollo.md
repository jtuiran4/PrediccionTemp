# Fases de Desarrollo — Predicción de Temperatura por Regresión Logística Binaria

---

## Fase 1: Carga y Exploración Inicial del Dataset

**Objetivo:** Conocer la estructura y calidad del dataset antes de procesarlo.

**Tareas:**
- Cargar el archivo CSV/Excel con `pandas` (`read_csv` o `read_excel`)
- Inspeccionar estructura: `shape`, `dtypes`, `head()`, `info()`
- Identificar columnas, tipos de dato y valores faltantes (`isnull().sum()`)
- Detectar filas duplicadas (`duplicated().sum()`)
- Generar estadísticas descriptivas (`describe()`)

**Entregable:** Reporte preliminar del estado del dataset (dimensiones, nulos, duplicados, tipos).

---

## Fase 2: Limpieza y Preprocesamiento

**Objetivo:** Garantizar que el dataset esté libre de inconsistencias antes del análisis.

**Tareas:**
- Eliminar filas duplicadas (`drop_duplicates()`)
- Tratar valores nulos: imputar con media/mediana o eliminar según el caso
- Corregir tipos de dato incorrectos (`pd.to_numeric()`, `astype()`)
- Validar rangos esperados por columna (Mes 1–12, Hora 0–23, Irradiancia ≥ 0)
- Detectar y documentar outliers con IQR o Z-score en `Temperature` e `Irradiance`
- Descartar la columna `Year` si el dataset contiene un único año

**Entregable:** Dataset limpio listo para análisis, con log de cambios aplicados.

---

## Fase 3: Análisis Exploratorio de Datos (EDA)

**Objetivo:** Comprender la distribución de las variables y sus relaciones para orientar el modelado.

**Tareas:**
- Distribución de `Temperature`: histograma, boxplot, cálculo de la mediana (umbral)
- Distribución de `Irradiance`: histograma, análisis de ceros nocturnos
- Correlación entre variables (`heatmap` con `seaborn`)
- Análisis de temperatura por hora del día (ciclo diurno)
- Análisis de temperatura por mes (variación estacional)
- Dispersión `Irradiance` vs `Temperature`

**Entregable:** Conjunto de visualizaciones y conclusiones que justifican la elección del umbral y los features del modelo.

---

## Fase 4: Transformación y Preparación del Modelo

**Objetivo:** Construir las variables finales que alimentarán el modelo de clasificación.

**Tareas:**
- Definir umbral binario = mediana de `Temperature`
- Crear variable objetivo `temp_cat` (0 = Baja, 1 = Alta)
- Seleccionar features: `Irradiance`, `Month`, `Day`, `Hour`
- Escalar variables numéricas con `StandardScaler`
- Dividir dataset en entrenamiento y prueba (80% / 20%, estratificado)

**Entregable:** Arrays `X_train`, `X_test`, `y_train`, `y_test` listos para entrenamiento.

---

## Fase 5: Entrenamiento del Modelo

**Objetivo:** Ajustar el modelo de Regresión Logística Binaria y optimizar sus hiperparámetros.

**Tareas:**
- Instanciar `LogisticRegression` de `scikit-learn`
- Entrenar el modelo sobre `X_train` / `y_train`
- Aplicar validación cruzada k-fold (k=5 o k=10)
- Explorar ajuste de hiperparámetros: `C` (regularización), `solver`, `max_iter`
- Exportar el modelo entrenado con `joblib`

**Entregable:** Modelo entrenado (`modelo.pkl`) y resultados de validación cruzada.

---

## Fase 6: Evaluación del Modelo

**Objetivo:** Medir el desempeño del modelo con métricas de clasificación y verificar que supera el umbral de aceptación (>80% de accuracy).

**Tareas:**
- Calcular métricas sobre el conjunto de prueba:
  - Accuracy, Precisión, Recall, F1-Score
  - Matriz de confusión (`ConfusionMatrixDisplay`)
  - Curva ROC y AUC (`roc_curve`, `roc_auc_score`)
- Analizar coeficientes del modelo para interpretar el peso de cada feature
- Documentar resultados y conclusiones del modelo

**Entregable:** Informe de evaluación con métricas, gráficas y análisis de coeficientes.

---

## Fase 7: Desarrollo del Backend (API)

**Objetivo:** Exponer el modelo entrenado como servicio web para recibir predicciones en tiempo real.

**Tareas:**
- Crear API REST con Flask o FastAPI
- Endpoint `POST /predict`: recibe `Irradiance`, `Month`, `Day`, `Hour`; devuelve clase predicha y probabilidades
- Endpoint `GET /metrics`: devuelve métricas de evaluación del modelo
- Cargar el modelo exportado (`joblib.load`)
- Aplicar el mismo escalado usado en entrenamiento sobre los inputs recibidos

**Entregable:** API funcional ejecutándose localmente, documentada con ejemplos de request/response.

---

## Fase 8: Desarrollo del Frontend (Dashboard)

**Objetivo:** Crear una interfaz web interactiva para que el usuario realice predicciones sin conocimientos técnicos.

**Tareas:**
- Formulario de entrada: campos para Irradiancia, Hora, Mes y Día
- Llamada a la API mediante `fetch` (JavaScript)
- Visualización del resultado: clase predicha (Alta/Baja) y probabilidades
- Panel de métricas del modelo: Accuracy, F1, AUC
- Visualización de la curva ROC y matriz de confusión (estática o dinámica)
- Diseño responsivo con HTML + CSS

**Entregable:** Dashboard web operativo, conectado al backend y probado en navegador.

---

## Resumen de Fases

| # | Fase | Herramientas clave | Estado |
|---|---|---|---|
| 1 | Carga y exploración inicial | `pandas` | Completada |
| 2 | Limpieza y preprocesamiento | `pandas`, `numpy` | Completada |
| 3 | Análisis Exploratorio (EDA) | `matplotlib`, `seaborn` | Completada |
| 4 | Transformación y preparación | `scikit-learn`, `pandas` | Completada |
| 5 | Entrenamiento del modelo | `scikit-learn`, `joblib` | Completada |
| 6 | Evaluación del modelo | `scikit-learn`, `matplotlib` | Completada |
| 7 | Backend / API | `Flask` o `FastAPI` | Completada |
| 8 | Frontend / Dashboard | HTML, CSS, JavaScript | Completada |

---

*Documento de planificación — Proyecto de Machine Learning: Regresión Logística Binaria aplicada a datos de temperatura e irradiancia solar.*
