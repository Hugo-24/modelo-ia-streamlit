"""
Utilidades para calcular y mostrar métricas de evaluación.
"""

import streamlit as st
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
from sklearn.metrics import (
    # Clasificación
    accuracy_score, precision_score, recall_score, f1_score, confusion_matrix,
    # Regresión
    mean_absolute_error, mean_squared_error, r2_score,
)


# ─────────────────────────────────────────────────────────────────────────────
# Paleta de colores consistente con la UI
# ─────────────────────────────────────────────────────────────────────────────
_BG    = "#0f1117"
_CARD  = "#1e2535"
_PURP  = "#7c3aed"
_TEXT  = "#e2e8f0"
_MUTED = "#64748b"


def _config_matplotlib():
    """Aplica estilo oscuro a todas las figuras de matplotlib."""
    plt.rcParams.update({
        "figure.facecolor":  _BG,
        "axes.facecolor":    _CARD,
        "axes.edgecolor":    "#2d3748",
        "axes.labelcolor":   _TEXT,
        "xtick.color":       _MUTED,
        "ytick.color":       _MUTED,
        "text.color":        _TEXT,
        "grid.color":        "#2d3748",
        "grid.linestyle":    "--",
        "grid.alpha":        0.5,
        "font.family":       "sans-serif",
    })


# ─────────────────────────────────────────────────────────────────────────────
# Clasificación
# ─────────────────────────────────────────────────────────────────────────────
def _metricas_clasificacion(modelo, X_test, y_test, nombre_modelo: str):
    y_pred = modelo.predict(X_test)
    avg    = "weighted" if len(np.unique(y_test)) > 2 else "binary"

    acc  = accuracy_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred, average=avg, zero_division=0)
    rec  = recall_score(y_test, y_pred, average=avg, zero_division=0)
    f1   = f1_score(y_test, y_pred, average=avg, zero_division=0)
    cm   = confusion_matrix(y_test, y_pred)

    # ── KPIs ────────────────────────────────────────────────────────────────
    st.markdown(
        f'<div class="section-header">📊 Métricas de Clasificación — {nombre_modelo}</div>',
        unsafe_allow_html=True,
    )
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("🎯 Accuracy",  f"{acc:.4f}")
    c2.metric("🔬 Precision", f"{prec:.4f}")
    c3.metric("📡 Recall",    f"{rec:.4f}")
    c4.metric("⚖️ F1 Score",  f"{f1:.4f}")

    # ── Matriz de confusión ──────────────────────────────────────────────────
    _config_matplotlib()
    fig, ax = plt.subplots(figsize=(6, 4))
    cmap = mcolors.LinearSegmentedColormap.from_list(
        "purp", [_CARD, _PURP], N=256
    )
    im = ax.imshow(cm, cmap=cmap)
    plt.colorbar(im, ax=ax)
    labels = np.unique(y_test)
    ax.set_xticks(range(len(labels))); ax.set_yticks(range(len(labels)))
    ax.set_xticklabels(labels, fontsize=9)
    ax.set_yticklabels(labels, fontsize=9)
    ax.set_xlabel("Predicho", fontsize=10)
    ax.set_ylabel("Real",     fontsize=10)
    ax.set_title("Matriz de Confusión", fontsize=12, color=_TEXT, pad=12)
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(
                j, i, str(cm[i, j]),
                ha="center", va="center",
                color="white", fontsize=11, fontweight="bold",
            )
    plt.tight_layout()

    with st.expander("🔲 Matriz de Confusión", expanded=True):
        st.pyplot(fig)
    plt.close(fig)


# ─────────────────────────────────────────────────────────────────────────────
# Regresión
# ─────────────────────────────────────────────────────────────────────────────
def _metricas_regresion(modelo, X_test, y_test, nombre_modelo: str):
    y_pred = modelo.predict(X_test)

    mae  = mean_absolute_error(y_test, y_pred)
    mse  = mean_squared_error(y_test, y_pred)
    rmse = np.sqrt(mse)
    r2   = r2_score(y_test, y_pred)

    # ── KPIs ────────────────────────────────────────────────────────────────
    st.markdown(
        f'<div class="section-header">📊 Métricas de Regresión — {nombre_modelo}</div>',
        unsafe_allow_html=True,
    )
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("📉 MAE",  f"{mae:.4f}")
    c2.metric("📉 MSE",  f"{mse:.4f}")
    c3.metric("📉 RMSE", f"{rmse:.4f}")
    c4.metric("📈 R²",   f"{r2:.4f}")

    # ── Gráfico Real vs Predicho ─────────────────────────────────────────────
    _config_matplotlib()
    fig, ax = plt.subplots(figsize=(7, 4))

    y_arr  = np.array(y_test)
    y_parr = np.array(y_pred)

    ax.scatter(y_arr, y_parr, alpha=0.55, color=_PURP, edgecolors="none", s=40)
    mn = min(y_arr.min(), y_parr.min())
    mx = max(y_arr.max(), y_parr.max())
    ax.plot([mn, mx], [mn, mx], color="#a78bfa", linewidth=1.5, linestyle="--", label="Ideal")
    ax.set_xlabel("Valor Real",     fontsize=10)
    ax.set_ylabel("Valor Predicho", fontsize=10)
    ax.set_title("Real vs Predicho", fontsize=12, color=_TEXT, pad=12)
    ax.legend(fontsize=9)
    ax.grid(True)
    plt.tight_layout()

    with st.expander("📉 Real vs Predicho", expanded=True):
        st.pyplot(fig)
    plt.close(fig)


# ─────────────────────────────────────────────────────────────────────────────
# Entrada pública
# ─────────────────────────────────────────────────────────────────────────────
def mostrar_metricas(modelo, X_test, y_test, tipo_problema: str, nombre_modelo: str):
    """Dispatcher: llama a la función de métricas adecuada según el tipo."""
    try:
        if tipo_problema == "Clasificación":
            _metricas_clasificacion(modelo, X_test, y_test, nombre_modelo)
        else:
            _metricas_regresion(modelo, X_test, y_test, nombre_modelo)
    except Exception as e:
        st.error(f"❌ Error al calcular métricas: {e}")
