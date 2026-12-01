# -*- coding: utf-8 -*-
"""
app.py - Plataforma de preprocesamiento, limpieza, imputación y ajuste de atípicos
para datos académicos (estructura: id_estudiante, facultad, horario_estudio, ...).

Ejecutar con:  streamlit run app.py
"""
import io
import re
import unicodedata

import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st
from sklearn.impute import KNNImputer
from sklearn.preprocessing import MinMaxScaler, StandardScaler

# --------------------------------------------------------------------------- #
# Configuración general
# --------------------------------------------------------------------------- #
st.set_page_config(
    page_title="Preprocesamiento de datos académicos",
    page_icon="🧪",
    layout="wide",
    initial_sidebar_state="expanded",
)

PALETAS = {
    "Plotly": px.colors.qualitative.Plotly,
    "Pastel": px.colors.qualitative.Pastel,
    "Bold": px.colors.qualitative.Bold,
    "Dark24": px.colors.qualitative.Dark24,
    "Viridis": px.colors.sequential.Viridis,
    "Blues": px.colors.sequential.Blues,
}

# Vocabulario numérico en español para corregir celdas tipo "cuatro punto cinco"
NUM_PALABRAS = {
    "cero": 0, "un": 1, "uno": 1, "una": 1, "dos": 2, "tres": 3, "cuatro": 4,
    "cinco": 5, "seis": 6, "siete": 7, "ocho": 8, "nueve": 9, "diez": 10,
    "once": 11, "doce": 12, "trece": 13, "catorce": 14, "quince": 15,
    "dieciseis": 16, "dieciséis": 16, "diecisiete": 17, "dieciocho": 18,
    "diecinueve": 19, "veinte": 20, "treinta": 30, "cuarenta": 40,
    "cincuenta": 50, "sesenta": 60, "setenta": 70, "ochenta": 80,
    "noventa": 90, "cien": 100, "ciento": 100,
}

DATOS_EJEMPLO = """id_estudiante,facultad,horario_estudio,participacion_clase,asistencia_pct,horas_biblioteca_virtual,clics_material_extra,uso_tutorias,nota_corte1,nota_corte2,nota_final,comentario_retro
E096,Salud,Tarde,Alta,95.2,13.8,29.0,No,3.2,3.5,3.4,Me gustaron mucho las lecturas propuestas durante el semestre.
E016,Ingeniería,Mañana,Media,80.4,6.5,9.0,No,4.9,5.0,5.0,Sentí que el contenido fue relevante para mi formación profesional.
E032,Ingeniería,Noche,Media,93.9,11.4,22.0,No,Cuatro punto cinco,2.7,2.8,La app de la plataforma fallaba seguido.
E069,Salud,Mañana,Nula,78.8,,23.0,No,3.4,3.6,3.5,El profesor estuvo siempre disponible para resolver dudas.
E117,Humanidades,Noche,Baja,69.4,3.8,19.0,Sí,Dos punto cinco,2.4,2.3,El computador que uso es compartido.
E091,Salud,Mañana,Alta,90.8,24.3,20.0,Sí,Tres,4.0,4.0,Me sentí cómodo participando durante las sesiones.
"""

# --------------------------------------------------------------------------- #
# Funciones auxiliares
# --------------------------------------------------------------------------- #
def quitar_acentos(texto):
    if not isinstance(texto, str):
        return texto
    return "".join(
        c for c in unicodedata.normalize("NFD", texto)
        if unicodedata.category(c) != "Mn"
    )


def texto_a_numero(valor):
    """Convierte 'Cuatro punto cinco' -> 4.5, 'Tres' -> 3.0, 'dos punto cinco' -> 2.5."""
    if valor is None or (isinstance(valor, float) and np.isnan(valor)):
        return np.nan
    if isinstance(valor, (int, float)):
        return float(valor)
    s = str(valor).strip().lower().replace(",", ".")
    try:
        return float(s)
    except ValueError:
        pass
    tokens = re.sub(r"[^a-zñáéíóúü\s-]", " ", s).split()
    neg = False
    if tokens and tokens[0] in ("menos", "-"):
        neg, tokens = True, tokens[1:]
    if not tokens or any(t not in NUM_PALABRAS for t in tokens if t != "punto"):
        if tokens and "punto" not in tokens:
            return np.nan
    if "punto" in tokens:
        i = tokens.index("punto")
        ent = sum(NUM_PALABRAS.get(t, 0) for t in tokens[:i])
        dec = "".join(str(NUM_PALABRAS.get(t, -1)) for t in tokens[i + 1:])
        try:
            val = float(f"{ent}.{dec}")
        except ValueError:
            return np.nan
    else:
        val = float(sum(NUM_PALABRAS.get(t, 0) for t in tokens))
    return -val if neg else val


def detectar_tipos(df):
    """Sugiere un tipo para cada columna de forma automática."""
    tipos = {}
    n = len(df)
    for c in df.columns:
        if pd.api.types.is_numeric_dtype(df[c]):
            tipos[c] = "Numérico"
        elif pd.api.types.is_datetime64_any_dtype(df[c]):
            tipos[c] = "Fecha"
        else:
            muestra = df[c].dropna().astype(str)
            convertidas = muestra.map(texto_a_numero)
            frac_num = convertidas.notna().mean() if len(muestra) else 0
            if frac_num > 0.8:
                tipos[c] = "Numérico"
            else:
                nunique = df[c].nunique(dropna=True)
                tipos[c] = "Categoría" if nunique <= max(10, int(0.05 * n)) else "Texto"
    return tipos


def aplicar_tipos(df, tipos, reporte):
    out = df.copy()
    for c, t in tipos.items():
        if c not in out.columns:
            continue
        if t == "Numérico":
            antes = out[c].copy()
            convertidas = out[c].map(
                lambda x: texto_a_numero(x) if isinstance(x, str) else x
            )
            out[c] = pd.to_numeric(convertidas, errors="coerce")
            n_txt = int((antes.astype(str) != out[c].astype(str)).sum()
                        - out[c].isna().sum() + antes.isna().sum())
            corregidos = int((pd.to_numeric(antes, errors="coerce").isna()
                              & out[c].notna()).sum())
            if corregidos > 0:
                reporte.append(f"📝 '{c}': {corregidos} valores texto→número corregidos "
                               f"(ej. 'Cuatro punto cinco' → 4.5).")
        elif t == "Categoría":
            out[c] = out[c].astype("category")
        elif t == "Texto":
            out[c] = out[c].astype("string")
        elif t == "Fecha":
            out[c] = pd.to_datetime(out[c], errors="coerce")
    return out


def limpiar_texto(df, quitar_tildes=False):
    out = df.copy()
    cols = out.select_dtypes(include=["object", "string", "category"]).columns
    for c in cols:
        s = out[c].astype("string").str.strip().str.replace(r"\s+", " ", regex=True)
        if quitar_tildes:
            s = s.map(lambda x: quitar_acentos(x) if isinstance(x, str) else x)
        if str(out[c].dtype) == "category":
            s = s.astype("category")
        out[c] = s
    return out


def imputar(df, estrategias, constantes, knn_k, reporte):
    out = df.copy()
    cols_eliminar = [c for c, e in estrategias.items() if e == "Eliminar filas"]
    cols_knn = [c for c, e in estrategias.items() if e == "KNN (solo numérico)"]
    cols_knn = [c for c in cols_knn if c in out.columns
                and pd.api.types.is_numeric_dtype(out[c])]
    for c, e in estrategias.items():
        if c not in out.columns or e in ("Sin cambios", "Eliminar filas", "KNN (solo numérico)"):
            continue
        n_miss = int(out[c].isna().sum())
        if n_miss == 0:
            continue
        if e == "Media" and pd.api.types.is_numeric_dtype(out[c]):
            out[c] = out[c].fillna(out[c].mean())
        elif e == "Mediana" and pd.api.types.is_numeric_dtype(out[c]):
            out[c] = out[c].fillna(out[c].median())
        elif e == "Moda":
            moda = out[c].mode(dropna=True)
            if len(moda):
                out[c] = out[c].fillna(moda.iloc[0])
        elif e == "Constante":
            out[c] = out[c].fillna(constantes.get(c, 0))
        reporte.append(f"🩹 '{c}': {n_miss} faltantes imputados con **{e}**.")
    if cols_knn:
        num_cols = [c for c in out.columns if pd.api.types.is_numeric_dtype(out[c])]
        antes = out[num_cols].isna().sum().sum()
        imp = KNNImputer(n_neighbors=knn_k)
        out[num_cols] = imp.fit_transform(out[num_cols])
        reporte.append(f"🩹 KNN (k={knn_k}): {int(antes)} faltantes imputados en "
                       f"{len(cols_knn)} columna(s): {', '.join(cols_knn)}.")
    if cols_eliminar:
        out = out.dropna(subset=[c for c in cols_eliminar if c in out.columns])
        reporte.append(f"🗑️ Filas eliminadas por faltantes en: {', '.join(cols_eliminar)}.")
    return out.reset_index(drop=True)

# --------------------------------------------------------------------------- #
# Detección y ajuste de atípicos
# --------------------------------------------------------------------------- #
def detectar_atipicos(serie, metodo, umbral):
    """Devuelve (índices_atípicos, limite_inf, limite_sup)."""
    s = serie.dropna()
    if len(s) < 4 or s.std() == 0:
        return s.index[[False] * len(s)], np.nan, np.nan
    if metodo.startswith("IQR"):
        q1, q3 = s.quantile(0.25), s.quantile(0.75)
        iqr = q3 - q1
        lo, hi = q1 - umbral * iqr, q3 + umbral * iqr
    else:  # Z-score
        mu, sd = s.mean(), s.std()
        lo, hi = mu - umbral * sd, mu + umbral * sd
    mask = (s < lo) | (s > hi)
    return s.index[mask], lo, hi


def ajustar_atipicos(df, columnas, metodo, umbral, accion, sufijo="_atipico", reporte=None):
    out = df.copy()
    if reporte is None:
        reporte = []
    for c in columnas:
        if c not in out.columns or not pd.api.types.is_numeric_dtype(out[c]):
            continue
        idx, lo, hi = detectar_atipicos(out[c], metodo, umbral)
        n = len(idx)
        if n == 0:
            continue
        if accion == "Winsorizar (cap a los límites)":
            out.loc[idx, c] = np.where(out.loc[idx, c] < lo, lo, hi)
        elif accion == "Eliminar filas":
            out = out.drop(index=idx)
        elif accion.startswith("Marcar"):
            out[f"{c}{sufijo}"] = out.index.isin(idx)
        reporte.append(f"⚠️ '{c}': {n} atípicos ({accion.split(' ')[0].lower()}), "
                       f"límites [{lo:.2f}, {hi:.2f}] (umbral {umbral}).")
    return out.reset_index(drop=True), reporte


def escalar(df, columnas, metodo, reporte):
    out = df.copy()
    cols = [c for c in columnas if c in out.columns and pd.api.types.is_numeric_dtype(out[c])]
    if not cols or metodo == "Sin escalado":
        return out
    if metodo == "Estandarización (z-score)":
        out[cols] = StandardScaler().fit_transform(out[cols])
    elif metodo == "Min-Max (0-1)":
        out[cols] = MinMaxScaler().fit_transform(out[cols])
    reporte.append(f"📏 Escalado '{metodo}' aplicado a: {', '.join(cols)}.")
    return out

# --------------------------------------------------------------------------- #
# Carga del archivo (botón o arrastrar y soltar)
# --------------------------------------------------------------------------- #
st.title("🧪 Plataforma de preprocesamiento de datos académicos")
st.caption("Carga un archivo CSV/Excel con la misma estructura, explora el EDA y "
           "configura la limpieza, imputación y ajuste de atípicos desde los menús.")

with st.expander("📂 1. Cargar archivo (botón o arrastrando el archivo sobre la zona punteada)"):
    archivo = st.file_uploader(
        "Arrastra el archivo aquí o haz clic para seleccionarlo",
        type=["csv", "xlsx", "xls"],
        help="Streamlit permite arrastrar y soltar (drag & drop) directamente "
             "sobre el botón, además de seleccionar con el clic.",
    )
    usar_ejemplo = st.checkbox("Usar datos de ejemplo incluidos", value=False)

@st.cache_data(show_spinner=False)
def leer_archivo(nombre, contenido):
    if nombre.endswith(".csv"):
        return pd.read_csv(io.BytesIO(contenido), encoding="utf-8-sig")
    return pd.read_excel(io.BytesIO(contenido))


if archivo is not None:
    try:
        df_crudo = leer_archivo(archivo.name, archivo.getvalue())
        st.success(f"✅ Archivo **{archivo.name}** cargado: {df_crudo.shape[0]} filas × "
                   f"{df_crudo.shape[1]} columnas.")
    except Exception as e:
        st.error(f"No se pudo leer el archivo: {e}")
        st.stop()
elif usar_ejemplo:
    df_crudo = pd.read_csv(io.StringIO(DATOS_EJEMPLO))
    st.info("📘 Mostrando datos de ejemplo (6 filas). Carga tu archivo para trabajar con todos los datos.")
else:
    st.info("👆 Carga un archivo con la estructura esperada para comenzar.")
    st.stop()

# --------------------------------------------------------------------------- #
# Barra lateral: configuración del pipeline
# --------------------------------------------------------------------------- #
tipos_detectados = detectar_tipos(df_crudo)
num_cols = [c for c, t in tipos_detectados.items() if t == "Numérico"]
cat_cols = [c for c, t in tipos_detectados.items() if t in ("Categoría", "Texto")]

st.sidebar.header("⚙️ Configuración del pipeline")

with st.sidebar.expander("🧬 Tipos de columna", expanded=False):
    st.caption("Cambia el tipo detectado automáticamente si lo necesitas.")
    tipos_usuario = {}
    for c in df_crudo.columns:
        tipos_usuario[c] = st.selectbox(
            c, ["Automático"] + ["Numérico", "Categoría", "Texto", "Fecha"],
            index=0, key=f"tipo_{c}",
        )
tipos_finales = {c: (tipos_detectados[c] if tipos_usuario[c] == "Automático"
                     else tipos_usuario[c]) for c in df_crudo.columns}

with st.sidebar.expander("🧹 Limpieza de texto y duplicados"):
    opt_strip = st.checkbox("Quitar espacios extra y normalizar", value=True)
    opt_tildes = st.checkbox("Quitar tildes en texto/categorías", value=False)
    opt_dup = st.checkbox("Eliminar filas duplicadas", value=True)

cols_con_faltantes = [c for c in df_crudo.columns if df_crudo[c].isna().sum() > 0]
estrategias, constantes = {}, {}
with st.sidebar.expander("🩹 Imputación de faltantes"):
    if not cols_con_faltantes:
        st.caption("✔ No se detectaron valores faltantes.")
    for c in cols_con_faltantes:
        es_num = tipos_finales[c] == "Numérico"
        opciones = (["Sin cambios", "Media", "Mediana", "Moda", "Constante",
                     "KNN (solo numérico)", "Eliminar filas"] if es_num else
                    ["Sin cambios", "Moda", "Constante", "Eliminar filas"])
        estrategias[c] = st.selectbox(
            f"{c}  ({df_crudo[c].isna().sum()} faltantes)", opciones, key=f"imp_{c}")
        if estrategias[c] == "Constante":
            constantes[c] = st.text_input(f"Valor constante para {c}", value="0",
                                          key=f"const_{c}")
    knn_k = st.slider("k para KNN", 1, 15, 5, key="knn_k")

with st.sidebar.expander("⚠️ Atípicos"):
    cols_atip = st.multiselect("Columnas numéricas a revisar", num_cols, default=num_cols)
    metodo_atip = st.selectbox("Método", ["IQR (rango intercuartílico)", "Z-score"], key="m_atip")
    umbral = st.slider("Umbral (factor IQR / nº de desviaciones)", 0.5, 5.0, 1.5, 0.1)
    accion_atip = st.selectbox(
        "Acción", ["Winsorizar (cap a los límites)", "Eliminar filas",
                   "Marcar columna indicadora", "Solo detectar"])

with st.sidebar.expander("📏 Escalado"):
    metodo_esc = st.selectbox("Método", ["Sin escalado", "Estandarización (z-score)",
                                         "Min-Max (0-1)"])
    cols_esc = st.multiselect("Columnas numéricas a escalar",
                              [c for c in num_cols if c not in cols_atip or True],
                              default=num_cols)

with st.sidebar.expander("🎨 Visualización"):
    paleta = st.selectbox("Paleta de colores", list(PALETAS), index=0)
    nbins = st.slider("Nº de bins (histogramas)", 5, 60, 20)
    top_n = st.slider("Top-N categorías (barras)", 3, 30, 10)

COLOR = PALETAS[paleta]

# --------------------------------------------------------------------------- #
# Ejecución del pipeline
# --------------------------------------------------------------------------- #
reporte = []
df = limpiar_texto(df_crudo, quitar_tildes=opt_tildes) if opt_strip or opt_tildes else df_crudo.copy()
if opt_dup:
    n_dup = int(df.duplicated().sum())
    if n_dup:
        df = df.drop_duplicates().reset_index(drop=True)
        reporte.append(f"🗑️ {n_dup} filas duplicadas eliminadas.")

df = aplicar_tipos(df, tipos_finales, reporte)
df = imputar(df, estrategias, constantes, knn_k, reporte)
if accion_atip != "Solo detectar" and cols_atip:
    df, reporte = ajustar_atipicos(df, cols_atip, metodo_atip, umbral, accion_atip, reporte=reporte)
df = escalar(df, cols_esc, metodo_esc, reporte)

num_cols_proc = [c for c in df.columns if pd.api.types.is_numeric_dtype(df[c])]
cat_cols_proc = [c for c in df.columns
                 if str(df[c].dtype) in ("category", "string", "object")]

# --------------------------------------------------------------------------- #
# Pestañas: Datos / EDA / Gráficas / Limpieza / Procesados
# --------------------------------------------------------------------------- #
tab1, tab2, tab3, tab4, tab5 = st.tabs(
    ["🗃️ Datos crudos", "📊 EDA", "📈 Gráficas y tendencias",
     "🧪 Limpieza y atípicos", "✅ Datos procesados"])

with tab1:
    st.subheader("Vista previa del archivo cargado")
    c1, c2, c3 = st.columns(3)
    c1.metric("Filas", df_crudo.shape[0])
    c2.metric("Columnas", df_crudo.shape[1])
    c3.metric("Celdas faltantes", int(df_crudo.isna().sum().sum()))
    st.dataframe(df_crudo.head(15), use_container_width=True)
    with st.expander("Diccionario de columnas y tipos detectados"):
        st.dataframe(pd.DataFrame({
            "columna": df_crudo.columns,
            "tipo_detectado": [tipos_detectados[c] for c in df_crudo.columns],
            "tipo_final": [tipos_finales[c] for c in df_crudo.columns],
            "faltantes": [int(df_crudo[c].isna().sum()) for c in df_crudo.columns],
            "únicos": [int(df_crudo[c].nunique(dropna=True)) for c in df_crudo.columns],
        }), use_container_width=True)
    if df_crudo.isna().sum().sum():
        falt = df_crudo.isna().sum().sort_values(ascending=False)
        falt = falt[falt > 0]
        fig = px.bar(x=falt.index, y=falt.values, labels={"x": "Columna", "y": "Faltantes"},
                     title="Valores faltantes por columna", color_discrete_sequence=COLOR)
        st.plotly_chart(fig, use_container_width=True)

with tab2:
    st.subheader("Análisis exploratorio (EDA)")
    st.markdown("**Estadísticas de columnas numéricas**")
    st.dataframe(df[num_cols_proc].describe().T if num_cols_proc else pd.DataFrame(),
                 use_container_width=True)
    if cat_cols_proc:
        st.markdown("**Frecuencias de columnas categóricas**")
        col_cat = st.selectbox("Columna", cat_cols_proc, key="eda_cat")
        freq = df[col_cat].value_counts().head(top_n).reset_index()
        freq.columns = [col_cat, "frecuencia"]
        st.dataframe(freq, use_container_width=True)
    if len(num_cols_proc) >= 2:
        st.markdown("**Correlación entre variables numéricas**")
        corr = df[num_cols_proc].corr(numeric_only=True)
        fig = px.imshow(corr, text_auto=".2f", color_continuous_scale="RdBu_r",
                        zmin=-1, zmax=1, title="Matriz de correlación")
        st.plotly_chart(fig, use_container_width=True)
        corr_flat = corr.abs().where(~np.eye(len(corr), dtype=bool)).stack().sort_values(ascending=False)
        st.write("Pares más correlacionados:")
        st.dataframe(corr_flat.head(5).rename("|corr|").reset_index()
                     .rename(columns={"level_0": "var1", "level_1": "var2"}),
                     use_container_width=True)

with tab3:
    st.subheader("Gráficas y tendencias (sobre datos procesados)")
    g1, g2 = st.tabs(["Distribuciones", "Relaciones y comparaciones"])
    with g1:
        col_h = st.selectbox("Columna numérica", num_cols_proc, key="hist_col")
        col_color = st.selectbox("Colorear por (opcional)", ["(ninguna)"] + cat_cols_proc,
                                 key="hist_color")
        fig = px.histogram(df, x=col_h, nbins=nbins,
                           color=None if col_color == "(ninguna)" else col_color,
                           color_discrete_sequence=COLOR, barmode="overlay",
                           opacity=0.75, title=f"Histograma de {col_h}")
        st.plotly_chart(fig, use_container_width=True)
        fig = px.box(df, y=col_h, color=None if col_color == "(ninguna)" else col_color,
                     color_discrete_sequence=COLOR, title=f"Boxplot de {col_h}")
        st.plotly_chart(fig, use_container_width=True)
    with g2:
        if len(num_cols_proc) >= 2:
            cx, cy = st.columns(2)
            x = cx.selectbox("Eje X", num_cols_proc, index=0, key="sx")
            y = cy.selectbox("Eje Y", num_cols_proc, index=min(1, len(num_cols_proc) - 1), key="sy")
            col_s = st.selectbox("Color / agrupar", ["(ninguna)"] + cat_cols_proc, key="scatter_color")
            fig = px.scatter(df, x=x, y=y, color=None if col_s == "(ninguna)" else col_s,
                             color_discrete_sequence=COLOR, trendline="ols",
                             title=f"{y} vs {x}")
            st.plotly_chart(fig, use_container_width=True)
        if cat_cols_proc:
            col_b = st.selectbox("Columna categórica (barras)", cat_cols_proc, key="bar_col")
            media_sobre = st.selectbox("Valor mostrado",
                                       ["Frecuencia"] + num_cols_proc, key="bar_val")
            if media_sobre == "Frecuencia":
                conteo = df[col_b].value_counts().head(top_n).reset_index()
                conteo.columns = [col_b, "frecuencia"]
                fig = px.bar(conteo, x=col_b, y="frecuencia", color_discrete_sequence=COLOR,
                             title=f"Frecuencia de {col_b}")
            else:
                agr = df.groupby(col_b, observed=True)[media_sobre].mean().sort_values(
                    ascending=False).head(top_n).reset_index()
                fig = px.bar(agr, x=col_b, y=media_sobre, color_discrete_sequence=COLOR,
                             title=f"{media_sobre} promedio por {col_b}")
            st.plotly_chart(fig, use_container_width=True)

with tab4:
    st.subheader("Reporte de limpieza, imputación y atípicos")
    if reporte:
        for r in reporte:
            st.write("•", r)
    else:
        st.info("No se aplicaron cambios todavía. Ajusta las opciones en la barra lateral.")
    if cols_atip and accion_atip != "Solo detectar":
        st.markdown("**Atípicos detectados por columna**")
        res = []
        for c in cols_atip:
            if c in df_crudo.columns:
                idx, lo, hi = detectar_atipicos(
                    pd.to_numeric(df_crudo[c], errors="coerce"), metodo_atip, umbral)
                res.append({"columna": c, "n_atípicos": len(idx),
                            "límite_inf": round(lo, 2) if not np.isnan(lo) else None,
                            "límite_sup": round(hi, 2) if not np.isnan(hi) else None})
        st.dataframe(pd.DataFrame(res), use_container_width=True)
    st.markdown("**Faltantes: antes vs después**")
    comp = pd.DataFrame({
        "columna": df_crudo.columns,
        "antes": [int(df_crudo[c].isna().sum()) for c in df_crudo.columns],
        "después": [int(df[c].isna().sum()) if c in df.columns else "eliminada"
                    for c in df_crudo.columns],
    })
    st.dataframe(comp, use_container_width=True)

with tab5:
    st.subheader("Resultado final del pipeline")
    c1, c2, c3 = st.columns(3)
    c1.metric("Filas finales", df.shape[0], delta=df.shape[0] - df_crudo.shape[0])
    c2.metric("Columnas finales", df.shape[1], delta=df.shape[1] - df_crudo.shape[1])
    c3.metric("Faltantes restantes", int(df.isna().sum().sum()))
    st.dataframe(df.head(20), use_container_width=True)
    csv = df.to_csv(index=False).encode("utf-8-sig")
    st.download_button("⬇️ Descargar CSV procesado", csv, "datos_procesados.csv",
                       "text/csv")
    buf = io.BytesIO()
    with pd.ExcelWriter(buf, engine="openpyxl") as w:
        df.to_excel(w, index=False, sheet_name="procesados")
    st.download_button("⬇️ Descargar Excel procesado", buf.getvalue(),
                       "datos_procesados.xlsx",
                       "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet")

st.sidebar.markdown("---")
st.sidebar.caption("Pipeline: limpieza → tipos → imputación → atípicos → escalado. "
                   "Todos los cambios se reflejan al instante en las pestañas.")
