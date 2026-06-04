"""
Utilidades para carga y visualización de datasets.
"""

import streamlit as st
import pandas as pd
import numpy as np
from io import BytesIO


# ─────────────────────────────────────────────────────────────────────────────
# Carga de dataset
# ─────────────────────────────────────────────────────────────────────────────
def cargar_dataset(archivo) -> tuple[pd.DataFrame | None, str | None]:
    """
    Lee un archivo CSV o Excel subido por el usuario.
    Devuelve (DataFrame, None) o (None, mensaje_error).
    """
    try:
        nombre = archivo.name.lower()
        if nombre.endswith(".csv"):
            df = pd.read_csv(archivo)
        elif nombre.endswith((".xlsx", ".xls")):
            df = pd.read_excel(archivo)
        else:
            return None, "Formato no soportado. Usa CSV o XLSX."

        if df.empty:
            return None, "El archivo está vacío."

        return df, None
    except Exception as e:
        return None, f"Error al leer el archivo: {e}"


# ─────────────────────────────────────────────────────────────────────────────
# Vista previa del dataset
# ─────────────────────────────────────────────────────────────────────────────
def vista_previa(df: pd.DataFrame) -> None:
    """Muestra estadísticas básicas y las primeras filas del dataset."""

    # ── KPIs rápidos ────────────────────────────────────────────────────────
    total_nulos = int(df.isnull().sum().sum())
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("📋 Filas", f"{df.shape[0]:,}")
    col2.metric("📐 Columnas", df.shape[1])
    col3.metric("🔢 Numéricas", int((df.dtypes != "object").sum()))
    col4.metric("⚠️ Valores nulos", total_nulos)

    # ── Tabla de primeras filas ──────────────────────────────────────────────
    with st.expander("🔍 Ver primeras 10 filas", expanded=True):
        st.dataframe(df.head(10), use_container_width=True)

    # ── Tipos de columnas ────────────────────────────────────────────────────
    with st.expander("📌 Información de columnas"):
        info = pd.DataFrame({
            "Columna": df.columns,
            "Tipo":    df.dtypes.astype(str).values,
            "Nulos":   df.isnull().sum().values,
            "% Nulos": (df.isnull().mean() * 100).round(2).values,
            "Únicos":  df.nunique().values,
        })
        st.dataframe(info, use_container_width=True, hide_index=True)

    # ── Estadísticas descriptivas ────────────────────────────────────────────
    with st.expander("📈 Estadísticas descriptivas (numéricas)"):
        st.dataframe(df.describe().T.round(4), use_container_width=True)


# ─────────────────────────────────────────────────────────────────────────────
# Preprocesamiento
# ─────────────────────────────────────────────────────────────────────────────
def preprocesar(
    df: pd.DataFrame,
    target: str,
    imputer_num=None,
    imputer_cat=None,
    encoder_map: dict | None = None,
    fit: bool = True,
) -> tuple:
    """
    Preprocesa el DataFrame:
    - Separa features de target.
    - Detecta columnas numéricas y categóricas.
    - Imputa valores faltantes.
    - Codifica variables categóricas con Label Encoding.

    Cuando fit=True  → ajusta los transformadores y los devuelve.
    Cuando fit=False → aplica transformadores ya ajustados.

    Retorna:
        X_proc, y, predictoras, categoricas, encoder_map, imputer_num, imputer_cat
    """
    from sklearn.impute import SimpleImputer
    from sklearn.preprocessing import LabelEncoder

    # Separar X e y
    X = df.drop(columns=[target]).copy()
    y = df[target].copy()

    # Clasificar columnas
    numericas   = X.select_dtypes(include=[np.number]).columns.tolist()
    categoricas = X.select_dtypes(exclude=[np.number]).columns.tolist()

    # ── Imputar numéricos (mediana) ──────────────────────────────────────────
    if numericas:
        if fit:
            imputer_num = SimpleImputer(strategy="median")
            X[numericas] = imputer_num.fit_transform(X[numericas])
        else:
            X[numericas] = imputer_num.transform(X[numericas])

    # ── Imputar categóricos (moda) ───────────────────────────────────────────
    if categoricas:
        if fit:
            imputer_cat = SimpleImputer(strategy="most_frequent")
            X[categoricas] = imputer_cat.fit_transform(X[categoricas])
        else:
            X[categoricas] = imputer_cat.transform(X[categoricas])

        # Label Encoding
        if fit:
            encoder_map = {}
            for col in categoricas:
                le = LabelEncoder()
                X[col] = le.fit_transform(X[col].astype(str))
                encoder_map[col] = le
        else:
            for col in categoricas:
                le = encoder_map[col]
                # Manejar categorías no vistas → asignar 0
                X[col] = X[col].astype(str).apply(
                    lambda v: le.transform([v])[0] if v in le.classes_ else 0
                )

    return (
        X,
        y,
        X.columns.tolist(),
        categoricas,
        encoder_map,
        imputer_num,
        imputer_cat,
    )
