"""
Aplicación principal de Machine Learning
Permite cargar datasets, entrenar modelos, evaluar métricas y realizar predicciones.
"""

import streamlit as st
import pandas as pd
import numpy as np

from data_utils import cargar_dataset, vista_previa, preprocesar
from model_utils import obtener_modelo, entrenar_modelo
from metrics_utils import mostrar_metricas
from predict_utils import interfaz_prediccion

# ─────────────────────────────────────────────────────────────────────────────
# Configuración de la página
# ─────────────────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="ML Studio",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─────────────────────────────────────────────────────────────────────────────
# Estilos personalizados
# ─────────────────────────────────────────────────────────────────────────────
st.markdown("""
<style>
    /* ── Google Font ── */
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');
    html, body, [class*="css"] { font-family: 'Inter', sans-serif; }

    /* ── Fondo oscuro ── */
    .stApp { background: #0f1117; color: #e2e8f0; }

    /* ── Sidebar ── */
    section[data-testid="stSidebar"] {
        background: linear-gradient(180deg, #1a1f2e 0%, #0f1117 100%);
        border-right: 1px solid #2d3748;
    }

    /* ── Métricas ── */
    [data-testid="stMetric"] {
        background: linear-gradient(135deg, #1e2535 0%, #252d3d 100%);
        border: 1px solid #2d3748;
        border-radius: 12px;
        padding: 16px 20px;
        box-shadow: 0 4px 12px rgba(0,0,0,0.3);
    }
    [data-testid="stMetricValue"] { color: #7c3aed; font-size: 2rem; font-weight: 700; }
    [data-testid="stMetricLabel"] { color: #94a3b8; font-size: .8rem; }

    /* ── Botón principal ── */
    .stButton > button {
        background: linear-gradient(135deg, #7c3aed, #6d28d9);
        color: white;
        border: none;
        border-radius: 10px;
        padding: 10px 28px;
        font-weight: 600;
        transition: all .3s ease;
        box-shadow: 0 4px 14px rgba(124,58,237,.4);
    }
    .stButton > button:hover {
        transform: translateY(-2px);
        box-shadow: 0 6px 20px rgba(124,58,237,.6);
    }

    /* ── Inputs ── */
    .stSelectbox > div > div,
    .stNumberInput > div > div > input,
    .stTextInput > div > div > input {
        background: #1e2535 !important;
        border: 1px solid #2d3748 !important;
        border-radius: 8px !important;
        color: #e2e8f0 !important;
    }

    /* ── Dataframe ── */
    .stDataFrame { border-radius: 10px; overflow: hidden; }

    /* ── Sección encabezados ── */
    .section-header {
        background: linear-gradient(135deg, #1e2535, #252d3d);
        border-left: 4px solid #7c3aed;
        border-radius: 0 8px 8px 0;
        padding: 10px 16px;
        margin: 20px 0 12px 0;
        font-size: 1rem;
        font-weight: 600;
        color: #c4b5fd;
    }

    /* ── Badges ── */
    .badge {
        display: inline-block;
        padding: 4px 12px;
        border-radius: 20px;
        font-size: .75rem;
        font-weight: 600;
    }
    .badge-purple { background: #4c1d95; color: #c4b5fd; }
    .badge-blue   { background: #1e3a5f; color: #93c5fd; }
    .badge-green  { background: #064e3b; color: #6ee7b7; }
</style>
""", unsafe_allow_html=True)

# ─────────────────────────────────────────────────────────────────────────────
# Inicializar estado de sesión
# ─────────────────────────────────────────────────────────────────────────────
for key, val in {
    "df": None,
    "modelo_entrenado": None,
    "X_test": None,
    "y_test": None,
    "tipo_problema": None,
    "target": None,
    "predictoras": None,
    "categoricas": None,
    "encoder_map": None,
    "imputer_num": None,
    "imputer_cat": None,
    "nombre_modelo": None,
}.items():
    if key not in st.session_state:
        st.session_state[key] = val

# ─────────────────────────────────────────────────────────────────────────────
# Encabezado principal
# ─────────────────────────────────────────────────────────────────────────────
col_logo, col_titulo = st.columns([1, 8])
with col_logo:
    st.markdown("# 🤖")
with col_titulo:
    st.markdown("""
    <h1 style='margin:0; font-size:2.2rem; background:linear-gradient(135deg,#a78bfa,#818cf8);
    -webkit-background-clip:text;-webkit-text-fill-color:transparent;font-weight:700;'>
    ML Studio</h1>
    <p style='margin:0;color:#64748b;font-size:.95rem;'>
    Plataforma de entrenamiento, evaluación y predicción de modelos de Machine Learning</p>
    """, unsafe_allow_html=True)

st.markdown("<hr style='border-color:#2d3748;margin:16px 0;'>", unsafe_allow_html=True)

# ═══════════════════════════════════════════════════════════════════════════
# SIDEBAR — Configuración
# ═══════════════════════════════════════════════════════════════════════════
with st.sidebar:
    st.markdown("""
    <div style='text-align:center;padding:12px 0;'>
        <span style='font-size:2.5rem;'>⚙️</span>
        <h2 style='color:#a78bfa;margin:4px 0;font-size:1.1rem;'>Configuración</h2>
    </div>
    """, unsafe_allow_html=True)
    st.markdown("<hr style='border-color:#2d3748;'>", unsafe_allow_html=True)

    # ── 1. Carga de dataset ──────────────────────────────────────────────────
    st.markdown("**📂 Cargar Dataset**")
    archivo = st.file_uploader(
        "Sube tu archivo (.csv o .xlsx)",
        type=["csv", "xlsx"],
        help="Formatos soportados: CSV y Excel",
    )

    if archivo:
        with st.spinner("Cargando dataset..."):
            df, error = cargar_dataset(archivo)
        if error:
            st.error(f"❌ {error}")
        else:
            st.session_state.df = df
            st.success(f"✅ {df.shape[0]:,} filas · {df.shape[1]} columnas")

    # ── 2. Configuración del modelo ──────────────────────────────────────────
    if st.session_state.df is not None:
        df = st.session_state.df
        st.markdown("<hr style='border-color:#2d3748;'>", unsafe_allow_html=True)
        st.markdown("**🎯 Variable Objetivo**")
        target = st.selectbox("Columna target", df.columns.tolist(), key="sel_target")

        st.markdown("**🔬 Tipo de Problema**")
        tipo = st.radio(
            "Selecciona el tipo",
            ["Clasificación", "Regresión"],
            horizontal=True,
        )

        # Algoritmos disponibles
        algoritmos = {
            "Clasificación": [
                "Logistic Regression",
                "Decision Tree",
                "Random Forest",
                "Gradient Boosting",
                "KNN",
                "SVM",
                "Naive Bayes",
            ],
            "Regresión": [
                "Linear Regression",
                "Decision Tree Regressor",
                "Random Forest Regressor",
                "Gradient Boosting Regressor",
                "KNN Regressor",
                "SVR",
                "Ridge Regression",
            ],
        }

        st.markdown("**🧠 Algoritmo**")
        algoritmo = st.selectbox("Modelo a usar", algoritmos[tipo])

        st.markdown("<hr style='border-color:#2d3748;'>", unsafe_allow_html=True)
        entrenar_btn = st.button("🚀 Entrenar y Validar", use_container_width=True)

# ═══════════════════════════════════════════════════════════════════════════
# CONTENIDO PRINCIPAL
# ═══════════════════════════════════════════════════════════════════════════
if st.session_state.df is None:
    # Pantalla de bienvenida
    st.markdown("<br>", unsafe_allow_html=True)
    c1, c2, c3 = st.columns(3)
    for col, icon, title, desc in [
        (c1, "📤", "Carga tu Dataset", "Sube archivos CSV o Excel con tus datos"),
        (c2, "⚙️", "Configura el Modelo", "Selecciona target, tipo de problema y algoritmo"),
        (c3, "📊", "Obtén Resultados", "Métricas, gráficos y predicciones en segundos"),
    ]:
        with col:
            st.markdown(f"""
            <div style='background:linear-gradient(135deg,#1e2535,#252d3d);
            border:1px solid #2d3748;border-radius:16px;padding:28px 20px;text-align:center;
            box-shadow:0 4px 20px rgba(0,0,0,.3);'>
                <div style='font-size:2.5rem;margin-bottom:12px;'>{icon}</div>
                <h3 style='color:#a78bfa;margin:0 0 8px 0;font-size:1rem;'>{title}</h3>
                <p style='color:#64748b;font-size:.85rem;margin:0;'>{desc}</p>
            </div>
            """, unsafe_allow_html=True)
    st.stop()

# ── Dataset cargado ──────────────────────────────────────────────────────────
df = st.session_state.df

# Vista previa
st.markdown('<div class="section-header">📊 Vista Previa del Dataset</div>', unsafe_allow_html=True)
vista_previa(df)

# ── Entrenar modelo ──────────────────────────────────────────────────────────
if "entrenar_btn" in dir() and entrenar_btn:
    with st.spinner(f"Entrenando {algoritmo}..."):
        resultado = entrenar_modelo(df, target, tipo, algoritmo)

    if resultado["error"]:
        st.error(f"❌ {resultado['error']}")
    else:
        # Guardar en sesión
        st.session_state.modelo_entrenado = resultado["modelo"]
        st.session_state.X_test           = resultado["X_test"]
        st.session_state.y_test           = resultado["y_test"]
        st.session_state.tipo_problema    = tipo
        st.session_state.target           = target
        st.session_state.predictoras      = resultado["predictoras"]
        st.session_state.categoricas      = resultado["categoricas"]
        st.session_state.encoder_map      = resultado["encoder_map"]
        st.session_state.imputer_num      = resultado["imputer_num"]
        st.session_state.imputer_cat      = resultado["imputer_cat"]
        st.session_state.nombre_modelo    = algoritmo
        st.success(f"✅ Modelo **{algoritmo}** entrenado correctamente.")

# ── Métricas ─────────────────────────────────────────────────────────────────
if st.session_state.modelo_entrenado is not None:
    mostrar_metricas(
        st.session_state.modelo_entrenado,
        st.session_state.X_test,
        st.session_state.y_test,
        st.session_state.tipo_problema,
        st.session_state.nombre_modelo,
    )

    # ── Predicción ───────────────────────────────────────────────────────────
    interfaz_prediccion(
        df                = df,
        modelo            = st.session_state.modelo_entrenado,
        predictoras       = st.session_state.predictoras,
        categoricas       = st.session_state.categoricas,
        encoder_map       = st.session_state.encoder_map,
        imputer_num       = st.session_state.imputer_num,
        imputer_cat       = st.session_state.imputer_cat,
        tipo_problema     = st.session_state.tipo_problema,
    )
