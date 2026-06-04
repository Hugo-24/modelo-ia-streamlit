"""
Utilidades para la interfaz de predicción de nuevos datos.
"""

import streamlit as st
import pandas as pd
import numpy as np


# ─────────────────────────────────────────────────────────────────────────────
# Interfaz de predicción
# ─────────────────────────────────────────────────────────────────────────────
def interfaz_prediccion(
    df: pd.DataFrame,
    modelo,
    predictoras: list[str],
    categoricas: list[str],
    encoder_map: dict,
    imputer_num,
    imputer_cat,
    tipo_problema: str,
) -> None:
    """
    Genera automáticamente los campos de entrada para cada variable predictora
    y muestra la predicción al pulsar el botón.
    """
    st.markdown(
        '<div class="section-header">🔮 Predicción con Nuevos Datos</div>',
        unsafe_allow_html=True,
    )

    st.markdown(
        "<p style='color:#94a3b8;font-size:.9rem;margin-bottom:16px;'>"
        "Introduce valores para las variables predictoras y obtén una predicción.</p>",
        unsafe_allow_html=True,
    )

    # ── Generar controles dinámicos ──────────────────────────────────────────
    n_cols = 3
    cols_grid = st.columns(n_cols)
    valores_usuario: dict = {}

    for idx, col_name in enumerate(predictoras):
        with cols_grid[idx % n_cols]:
            if col_name in categoricas:
                # Selector con las categorías únicas del dataset
                opciones = sorted(df[col_name].dropna().astype(str).unique().tolist())
                valores_usuario[col_name] = st.selectbox(
                    f"📌 {col_name}",
                    opciones,
                    key=f"pred_{col_name}",
                )
            else:
                # Numérico: usa la mediana como valor por defecto
                mediana = float(df[col_name].median()) if df[col_name].notna().any() else 0.0
                minimo  = float(df[col_name].min())    if df[col_name].notna().any() else 0.0
                maximo  = float(df[col_name].max())    if df[col_name].notna().any() else 1.0
                valores_usuario[col_name] = st.number_input(
                    f"🔢 {col_name}",
                    value=mediana,
                    min_value=minimo,
                    max_value=maximo,
                    key=f"pred_{col_name}",
                    format="%.4f",
                )

    # ── Botón de predicción ──────────────────────────────────────────────────
    st.markdown("<br>", unsafe_allow_html=True)
    _, btn_col, _ = st.columns([2, 2, 2])
    with btn_col:
        predecir = st.button("🔮 Predecir", use_container_width=True, key="btn_predecir")

    if predecir:
        try:
            # Construir DataFrame con una sola fila
            fila = pd.DataFrame([valores_usuario])

            # ── Imputar numéricos ────────────────────────────────────────────
            numericas = [c for c in predictoras if c not in categoricas]
            if numericas and imputer_num is not None:
                fila[numericas] = imputer_num.transform(fila[numericas])

            # ── Imputar y codificar categóricos ─────────────────────────────
            if categoricas and imputer_cat is not None:
                fila[categoricas] = imputer_cat.transform(fila[categoricas])
                for col_name in categoricas:
                    le = encoder_map[col_name]
                    val_str = str(fila[col_name].iloc[0])
                    fila[col_name] = le.transform([val_str])[0] \
                        if val_str in le.classes_ else 0

            # ── Predicción ───────────────────────────────────────────────────
            pred = modelo.predict(fila[predictoras])[0]

            # ── Mostrar resultado ────────────────────────────────────────────
            st.markdown("<br>", unsafe_allow_html=True)
            if tipo_problema == "Clasificación":
                # Intentar obtener probabilidad
                prob_txt = ""
                if hasattr(modelo, "predict_proba"):
                    proba = modelo.predict_proba(fila[predictoras])[0]
                    prob_max = float(np.max(proba))
                    prob_txt = f"<p style='color:#94a3b8;font-size:.9rem;margin-top:4px;'>Confianza: {prob_max:.1%}</p>"

                st.markdown(f"""
                <div style='background:linear-gradient(135deg,#1e2535,#252d3d);
                border:2px solid #7c3aed;border-radius:16px;padding:28px;text-align:center;
                box-shadow:0 8px 32px rgba(124,58,237,.3);'>
                    <p style='color:#94a3b8;font-size:.85rem;margin:0 0 6px 0;'>
                    🎯 Clase Predicha</p>
                    <h2 style='color:#a78bfa;margin:0;font-size:2.4rem;font-weight:700;'>
                    {pred}</h2>
                    {prob_txt}
                </div>
                """, unsafe_allow_html=True)

            else:
                st.markdown(f"""
                <div style='background:linear-gradient(135deg,#1e2535,#252d3d);
                border:2px solid #7c3aed;border-radius:16px;padding:28px;text-align:center;
                box-shadow:0 8px 32px rgba(124,58,237,.3);'>
                    <p style='color:#94a3b8;font-size:.85rem;margin:0 0 6px 0;'>
                    📈 Valor Predicho</p>
                    <h2 style='color:#a78bfa;margin:0;font-size:2.4rem;font-weight:700;'>
                    {float(pred):,.4f}</h2>
                </div>
                """, unsafe_allow_html=True)

        except Exception as e:
            st.error(f"❌ Error al predecir: {e}")
