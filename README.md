# 🤖 ML Studio

Plataforma interactiva para entrenamiento, evaluación y predicción de modelos de Machine Learning.  
Construida con **Python · Streamlit · Pandas · NumPy · Scikit-learn**.

---

## 📁 Estructura del proyecto

```
modelo IA/
├── app.py            # Aplicación principal (punto de entrada)
├── data_utils.py     # Carga, vista previa y preprocesamiento de datos
├── model_utils.py    # Catálogo de modelos y pipeline de entrenamiento
├── metrics_utils.py  # Cálculo y visualización de métricas
├── predict_utils.py  # Interfaz dinámica de predicción
├── requirements.txt  # Dependencias del proyecto
└── README.md         # Este archivo
```

---

## ⚙️ Requisitos previos

- Python **3.10 o superior**
- `pip` actualizado

---

## 🚀 Instalación y ejecución

### 1. Clona o copia el proyecto

```bash
cd "modelo IA"
```

### 2. (Recomendado) Crea un entorno virtual

```bash
python -m venv .venv
source .venv/bin/activate        # macOS / Linux
# .venv\Scripts\activate         # Windows
```

### 3. Instala las dependencias

```bash
pip install -r requirements.txt
```

### 4. Ejecuta la aplicación

```bash
streamlit run app.py
```

La app se abrirá automáticamente en tu navegador en `http://localhost:8501`.

---

## 🧭 Flujo de uso

| Paso | Acción |
|------|--------|
| 1 | **Carga** tu dataset `.csv` o `.xlsx` desde el panel lateral |
| 2 | **Explora** la vista previa: filas, columnas, nulos y estadísticas |
| 3 | **Selecciona** la variable objetivo (target) |
| 4 | **Elige** el tipo de problema: Clasificación o Regresión |
| 5 | **Escoge** el algoritmo de Machine Learning |
| 6 | Pulsa **"Entrenar y Validar"** para ajustar el modelo |
| 7 | Revisa las **métricas** y gráficos generados |
| 8 | Ve a la sección **"Predicción"**, introduce valores y pulsa **"Predecir"** |

---

## 🧠 Modelos disponibles

### Clasificación
`Logistic Regression` · `Decision Tree` · `Random Forest` · `Gradient Boosting` · `KNN` · `SVM` · `Naive Bayes`

### Regresión
`Linear Regression` · `Decision Tree Regressor` · `Random Forest Regressor` · `Gradient Boosting Regressor` · `KNN Regressor` · `SVR` · `Ridge Regression`

---

## 📊 Métricas calculadas

| Clasificación | Regresión |
|---------------|-----------|
| Accuracy | MAE |
| Precision | MSE |
| Recall | RMSE |
| F1 Score | R² |
| Matriz de Confusión | Gráfico Real vs Predicho |

---

## 🔧 Preprocesamiento automático

- Detección de variables **numéricas** y **categóricas**
- Imputación de valores faltantes (mediana para numéricas, moda para categóricas)
- Codificación **Label Encoding** para variables categóricas
- División automática **80% train / 20% test**

---

## 📦 Dependencias principales

| Librería | Versión mínima |
|----------|---------------|
| streamlit | 1.32.0 |
| pandas | 2.0.0 |
| numpy | 1.26.0 |
| scikit-learn | 1.4.0 |
| matplotlib | 3.8.0 |
| openpyxl | 3.1.0 |

---

## 💡 Notas

- Los archivos Excel (`.xlsx`) requieren `openpyxl`, incluido en `requirements.txt`.
- El estado del modelo entrenado se mantiene en sesión. Al recargar la página, el modelo se pierde.
- Para datasets muy grandes, el entrenamiento puede tardar algunos segundos según el algoritmo.
