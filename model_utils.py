"""
Utilidades para obtener y entrenar modelos de Machine Learning.
"""

import numpy as np
from sklearn.model_selection import train_test_split

# Clasificación
from sklearn.linear_model     import LogisticRegression
from sklearn.tree             import DecisionTreeClassifier
from sklearn.ensemble         import RandomForestClassifier, GradientBoostingClassifier
from sklearn.neighbors        import KNeighborsClassifier
from sklearn.svm              import SVC
from sklearn.naive_bayes      import GaussianNB

# Regresión
from sklearn.linear_model     import LinearRegression, Ridge
from sklearn.tree             import DecisionTreeRegressor
from sklearn.ensemble         import RandomForestRegressor, GradientBoostingRegressor
from sklearn.neighbors        import KNeighborsRegressor
from sklearn.svm              import SVR

from data_utils import preprocesar


# ─────────────────────────────────────────────────────────────────────────────
# Catálogo de modelos
# ─────────────────────────────────────────────────────────────────────────────
MODELOS_CLASIFICACION = {
    "Logistic Regression":  LogisticRegression(max_iter=1000, random_state=42),
    "Decision Tree":        DecisionTreeClassifier(random_state=42),
    "Random Forest":        RandomForestClassifier(n_estimators=100, random_state=42),
    "Gradient Boosting":    GradientBoostingClassifier(random_state=42),
    "KNN":                  KNeighborsClassifier(),
    "SVM":                  SVC(probability=True, random_state=42),
    "Naive Bayes":          GaussianNB(),
}

MODELOS_REGRESION = {
    "Linear Regression":            LinearRegression(),
    "Decision Tree Regressor":      DecisionTreeRegressor(random_state=42),
    "Random Forest Regressor":      RandomForestRegressor(n_estimators=100, random_state=42),
    "Gradient Boosting Regressor":  GradientBoostingRegressor(random_state=42),
    "KNN Regressor":                KNeighborsRegressor(),
    "SVR":                          SVR(),
    "Ridge Regression":             Ridge(),
}


def obtener_modelo(nombre: str, tipo: str):
    """Devuelve la instancia del modelo según nombre y tipo de problema."""
    catalogo = MODELOS_CLASIFICACION if tipo == "Clasificación" else MODELOS_REGRESION
    modelo = catalogo.get(nombre)
    if modelo is None:
        raise ValueError(f"Modelo '{nombre}' no encontrado para tipo '{tipo}'.")
    # Clonar para evitar estado residual entre entrenamientos
    from sklearn.base import clone
    return clone(modelo)


# ─────────────────────────────────────────────────────────────────────────────
# Entrenamiento
# ─────────────────────────────────────────────────────────────────────────────
def entrenar_modelo(df, target: str, tipo: str, nombre_modelo: str) -> dict:
    """
    Ejecuta el pipeline completo:
      1. Preprocesa el dataset.
      2. Divide en train/test (80/20).
      3. Entrena el modelo seleccionado.

    Retorna un dict con: modelo, X_test, y_test, predictoras,
    categoricas, encoder_map, imputer_num, imputer_cat, error.
    """
    resultado = {
        "modelo": None, "X_test": None, "y_test": None,
        "predictoras": None, "categoricas": None,
        "encoder_map": None, "imputer_num": None, "imputer_cat": None,
        "error": None,
    }

    try:
        # ── Preprocesamiento ────────────────────────────────────────────────
        X, y, predictoras, categoricas, encoder_map, imputer_num, imputer_cat = \
            preprocesar(df, target, fit=True)

        if X.shape[1] == 0:
            resultado["error"] = "No hay variables predictoras disponibles."
            return resultado

        # ── División train / test (80/20) ───────────────────────────────────
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42
        )

        # ── Obtener y entrenar modelo ────────────────────────────────────────
        modelo = obtener_modelo(nombre_modelo, tipo)
        modelo.fit(X_train, y_train)

        resultado.update({
            "modelo":      modelo,
            "X_test":      X_test,
            "y_test":      y_test,
            "predictoras": predictoras,
            "categoricas": categoricas,
            "encoder_map": encoder_map,
            "imputer_num": imputer_num,
            "imputer_cat": imputer_cat,
        })

    except Exception as e:
        resultado["error"] = str(e)

    return resultado
