# ============================================================
#  Airbnb Seattle — Dashboard Analítico Interactivo
#  Maestría en Ciencia de Datos e Inteligencia Artificial
#  MIA09. Sistemas de soporte a la decisión
#  Alumno: Sebastián Vicente Ramírez Pérez
# ============================================================

import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import seaborn as sns
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import warnings
import io

warnings.filterwarnings("ignore")

# ── Scikit-learn ──────────────────────────────────────────────────────────────
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.ensemble import (RandomForestRegressor, GradientBoostingRegressor, 
                              RandomForestClassifier)
from sklearn.cluster import KMeans
from sklearn.metrics import (mean_squared_error, mean_absolute_error, 
                             r2_score, silhouette_score, classification_report, 
                             accuracy_score)

# ══════════════════════════════════════════════════════════════════════════════
#  PAGE CONFIG
# ══════════════════════════════════════════════════════════════════════════════
st.set_page_config(
    page_title="Airbnb Seattle — Dashboard Analítico",
    page_icon="🏠",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ══════════════════════════════════════════════════════════════════════════════
#  ESTILOS
# ══════════════════════════════════════════════════════════════════════════════
st.markdown("""
<style>
/* Encabezado principal */
.main-header {
    background: linear-gradient(135deg, #065A82 0%, #1C7293 60%, #21295C 100%);
    padding: 28px 36px;
    border-radius: 12px;
    margin-bottom: 28px;
    text-align: center;
    box-shadow: 0 4px 20px rgba(6,90,130,0.25);
}
.main-header h1 { color: #FFFFFF; font-size: 2.2rem; margin: 0 0 6px 0; }
.main-header p  { color: #B3D9F2; font-size: 0.95rem; margin: 0; }

/* Tarjetas KPI */
.kpi-card {
    background: #f8fbfd;
    border-left: 5px solid #065A82;
    border-radius: 8px;
    padding: 18px 22px;
    margin-bottom: 12px;
    box-shadow: 0 2px 8px rgba(0,0,0,0.06);
}
.kpi-card .kpi-value { font-size: 2rem; font-weight: 700; color: #065A82; }
.kpi-card .kpi-label { font-size: 0.82rem; color: #666; margin-top: 2px; }

/* Secciones */
.section-title {
    font-size: 1.25rem;
    font-weight: 700;
    color: #065A82;
    border-bottom: 2px solid #1C7293;
    padding-bottom: 6px;
    margin: 22px 0 14px 0;
}

/* Sidebar */
[data-testid="stSidebar"] { background: #F0F7FB; }
[data-testid="stSidebar"] .sidebar-title {
    font-size: 1.05rem; font-weight: 700; color: #065A82;
}

/* Botones */
.stButton > button {
    background: #065A82; color: white; border-radius: 6px;
    border: none; padding: 8px 20px; font-weight: 600;
}
.stButton > button:hover { background: #1C7293; }

/* Insight boxes */
.insight-box {
    background: #EBF5FB;
    border-left: 4px solid #1C7293;
    padding: 12px 16px;
    border-radius: 0 8px 8px 0;
    margin: 10px 0;
    font-size: 0.88rem;
}
</style>
""", unsafe_allow_html=True)

# ══════════════════════════════════════════════════════════════════════════════
#  PALETA DE COLORES GLOBAL
# ══════════════════════════════════════════════════════════════════════════════
C1, C2, C3, C4, C5 = "#065A82", "#1C7293", "#21295C", "#F9A825", "#00B4D8"
PALETTE = [C1, C2, C3, C4, C5]

# ══════════════════════════════════════════════════════════════════════════════
#  CARGA DE DATOS — CON CACHÉ
# ══════════════════════════════════════════════════════════════════════════════
@st.cache_data(show_spinner=False)
def load_data(cal_file, lst_file, rev_file):
    # Carga, limpia y devuelve los tres DataFrames.
    # ── CALENDAR ──────────────────────────────────────────────────────────────
    cal = pd.read_csv(cal_file)
    cal["date"] = pd.to_datetime(cal["date"])
    cal["price_clean"] = (
        cal["price"].str.replace(r"[\$,]", "", regex=True).astype(float)
    )
    cal["available_bin"] = cal["available"].map({"t": 1, "f": 0})
    cal["month"] = cal["date"].dt.month
    cal["month_name"] = cal["date"].dt.strftime("%b %Y")
    cal["day_of_week"] = cal["date"].dt.dayofweek
    cal["day_name"] = cal["date"].dt.day_name()
    cal_clean = cal.dropna(subset=["price_clean"])

    # ── LISTINGS ──────────────────────────────────────────────────────────────
    lst = pd.read_csv(lst_file, low_memory=False)
    lst["price_clean"] = (
        lst["price"].str.replace(r"[\$,]", "", regex=True).astype(float)
    )

    num_cols = [
        "price_clean", "accommodates", "bathrooms", "bedrooms", "beds",
        "review_scores_rating", "review_scores_accuracy",
        "review_scores_cleanliness", "review_scores_checkin",
        "review_scores_communication", "review_scores_location",
        "review_scores_value", "reviews_per_month", "number_of_reviews",
        "availability_365", "minimum_nights",
    ]
    for c in num_cols:
        if c in lst.columns:
            lst[c] = pd.to_numeric(lst[c], errors="coerce").fillna(lst[c].median() if pd.api.types.is_numeric_dtype(lst[c]) else 0)

    # One-Hot Encoding room_type
    if "room_type" in lst.columns:
        dummies = pd.get_dummies(lst["room_type"], prefix="rt", drop_first=True)
        lst = pd.concat([lst, dummies], axis=1)

    # ── REVIEWS ───────────────────────────────────────────────────────────────
    rev = pd.read_csv(rev_file)
    rev["date"] = pd.to_datetime(rev["date"])
    rev_clean = rev.dropna(subset=["comments"])

    return cal_clean, lst, rev_clean


# ══════════════════════════════════════════════════════════════════════════════
#  SIDEBAR — CARGA Y FILTROS
# ══════════════════════════════════════════════════════════════════════════════
with st.sidebar:
    st.markdown("### 📂 Carga de Datasets")
    st.markdown("Sube los tres archivos CSV de Airbnb Seattle.")

    cal_file = st.file_uploader("📅 calendar.csv", type="csv", key="cal")
    lst_file = st.file_uploader("🏠 listings.csv", type="csv", key="lst")
    rev_file = st.file_uploader("💬 reviews.csv", type="csv", key="rev")

    use_demo = st.checkbox("🧪 Usar datos de demostración", value=True)

# ══════════════════════════════════════════════════════════════════════════════
#  DATOS DE DEMOSTRACIÓN (si no se cargan archivos)
# ══════════════════════════════════════════════════════════════════════════════
@st.cache_data(show_spinner=False)
def make_demo_data():
    # Genera datos sintéticos representativos de Seattle Airbnb.
    rng = np.random.default_rng(42)
    n_listings = 3818
    n_days = 365
    n_total_cal = n_listings * n_days

    # Listings
    room_types = rng.choice(
        ["Entire home/apt", "Private room", "Shared room"],
        size=n_listings, p=[0.666, 0.304, 0.030]
    )
    neighbourhoods = rng.choice(
        ["Broadway", "Belltown", "Wallingford", "Fremont", "Minor",
         "University District", "First Hill", "Central Business District",
         "Lower Queen Anne", "Eastlake"],
        size=n_listings,
        p=[0.13, 0.085, 0.055, 0.055, 0.055, 0.04, 0.04, 0.04, 0.04, 0.46],
    )
    accommodates = rng.integers(1, 17, size=n_listings)
    bedrooms = np.clip(rng.integers(0, 7, size=n_listings), 0, 6)
    bathrooms = np.clip(rng.integers(1, 6, size=n_listings), 1, 5)
    beds = np.maximum(bedrooms, rng.integers(1, 8, size=n_listings))
    base_price = (
        50 + accommodates * 15 + bedrooms * 10 + bathrooms * 8
        + rng.normal(0, 20, size=n_listings)
    )
    base_price = np.clip(base_price, 20, 1000)
    for i, rt in enumerate(room_types):
        if rt == "Shared room":
            base_price[i] *= 0.5
        elif rt == "Private room":
            base_price[i] *= 0.7

    review_rating = np.clip(rng.normal(92, 5, size=n_listings), 60, 100)
    review_value   = np.clip(rng.normal(9.0, 0.6, size=n_listings), 6, 10)
    n_reviews      = rng.integers(0, 300, size=n_listings)
    avail_365      = rng.integers(0, 366, size=n_listings)
    rev_per_month  = np.clip(n_reviews / 12, 0, 25)
    min_nights     = rng.choice([1, 2, 3, 5, 7, 30], size=n_listings, p=[0.4, 0.2, 0.15, 0.1, 0.1, 0.05])
    property_types = rng.choice(
        ["House", "Apartment", "Condominium", "Townhouse", "Loft", "Guesthouse", "Bed and Breakfast", "Other"],
        size=n_listings, p=[0.30, 0.40, 0.10, 0.05, 0.05, 0.03, 0.03, 0.04]
    )
    is_superhost = rng.choice(["t", "f"], size=n_listings, p=[0.204, 0.796])

    lst = pd.DataFrame({
        "id": np.arange(1, n_listings + 1),
        "name": [f"Alojamiento #{i}" for i in range(1, n_listings + 1)],
        "room_type": room_types,
        "neighbourhood_cleansed": neighbourhoods,
        "property_type": property_types,
        "accommodates": accommodates, "bedrooms": bedrooms,
        "bathrooms": bathrooms, "beds": beds,
        "price_clean": base_price.round(2),
        "review_scores_rating": review_rating.round(1),
        "review_scores_accuracy": np.clip(rng.normal(9.2, 0.5, n_listings), 7, 10).round(1),
        "review_scores_cleanliness": np.clip(rng.normal(9.1, 0.6, n_listings), 7, 10).round(1),
        "review_scores_checkin": np.clip(rng.normal(9.5, 0.4, n_listings), 7, 10).round(1),
        "review_scores_communication": np.clip(rng.normal(9.6, 0.3, n_listings), 7, 10).round(1),
        "review_scores_location": np.clip(rng.normal(9.3, 0.5, n_listings), 7, 10).round(1),
        "review_scores_value": review_value.round(1),
        "number_of_reviews": n_reviews,
        "availability_365": avail_365,
        "minimum_nights": min_nights,
        "reviews_per_month": rev_per_month.round(2),
        "host_is_superhost": is_superhost,
        "latitude": rng.uniform(47.49, 47.73, n_listings).round(6),
        "longitude": rng.uniform(-122.43, -122.25, n_listings).round(6),
    })
    # One-Hot
    dummies = pd.get_dummies(lst["room_type"], prefix="rt", drop_first=True)
    lst = pd.concat([lst, dummies], axis=1)

    # Calendar
    listing_ids = np.repeat(np.arange(1, n_listings + 1), n_days)
    dates = pd.date_range("2016-01-01", periods=n_days, freq="D")
    dates_rep = np.tile(dates, n_listings)
    season_factor = np.where(
        pd.DatetimeIndex(dates_rep).month.isin([6, 7, 8]), 1.25,
        np.where(pd.DatetimeIndex(dates_rep).month.isin([12, 1, 2]), 0.85, 1.0)
    )
    prices_base = lst.loc[listing_ids - 1, "price_clean"].values
    cal_prices = prices_base * season_factor * rng.uniform(0.9, 1.1, n_total_cal)
    cal_prices = np.clip(cal_prices, 20, 1000).round(2)
    available = rng.choice(["t", "f"], size=n_total_cal, p=[0.33, 0.67])

    cal = pd.DataFrame({
        "listing_id": listing_ids,
        "date": dates_rep,
        "available": available,
        "price_clean": cal_prices,
        "available_bin": np.where(available == "t", 1, 0),
        "month": pd.DatetimeIndex(dates_rep).month,
        "month_name": pd.DatetimeIndex(dates_rep).strftime("%b %Y"),
        "day_of_week": pd.DatetimeIndex(dates_rep).dayofweek,
        "day_name": pd.DatetimeIndex(dates_rep).day_name(),
    })

    # Reviews
    n_rev = 84849
    rev_listing_ids = rng.integers(1, n_listings + 1, size=n_rev)
    rev_dates = pd.to_datetime(
        rng.integers(
            pd.Timestamp("2016-01-01").value,
            pd.Timestamp("2017-01-01").value,
            size=n_rev,
        )
    )
    rev = pd.DataFrame({
        "listing_id": rev_listing_ids,
        "id": np.arange(n_rev),
        "date": rev_dates,
        "reviewer_id": rng.integers(10000, 99999, size=n_rev),
        "reviewer_name": [f"Huésped_{i}" for i in range(n_rev)],
        "comments": [f"Excelente estancia en el alojamiento #{lid}." for lid in rev_listing_ids],
    })
    return cal, lst, rev


# ══════════════════════════════════════════════════════════════════════════════
#  OBTENER DATOS
# ══════════════════════════════════════════════════════════════════════════════
data_ready = False
if cal_file and lst_file and rev_file:
    with st.spinner("Cargando y procesando datos…"):
        calendar, listings, reviews = load_data(cal_file, lst_file, rev_file)
    data_ready = True
elif use_demo:
    with st.spinner("Generando datos de demostración…"):
        calendar, listings, reviews = make_demo_data()
    data_ready = True

# ══════════════════════════════════════════════════════════════════════════════
#  ENCABEZADO PRINCIPAL
# ══════════════════════════════════════════════════════════════════════════════
st.markdown("""
<div class="main-header">
  <h1>🏠 Airbnb Seattle — Dashboard Analítico Interactivo</h1>
  <p>Maestría en Inteligencia Artificial y Ciencia de Datos · MIA09 Actividad Final · Sebastián Vicente Ramírez Pérez</p>
</div>
""", unsafe_allow_html=True)

if not data_ready:
    st.info("👈 Carga los tres archivos CSV o activa los **datos de demostración** en el panel lateral.")
    st.stop()

# ══════════════════════════════════════════════════════════════════════════════
#  SIDEBAR FILTROS (después de cargar datos)
# ══════════════════════════════════════════════════════════════════════════════
with st.sidebar:
    st.markdown("---")
    st.markdown("### 🔧 Filtros Globales")

    if "room_type" in listings.columns:
        all_rt = sorted(listings["room_type"].dropna().unique().tolist())
        sel_rt = st.multiselect("Tipo de habitación", all_rt, default=all_rt)
    else:
        sel_rt = []

    if "neighbourhood_cleansed" in listings.columns:
        all_nb = sorted(listings["neighbourhood_cleansed"].dropna().unique().tolist())
        sel_nb = st.multiselect("Vecindario (top)", all_nb[:20], default=all_nb[:20])
    else:
        sel_nb = []

    price_min, price_max = float(listings["price_clean"].min()), float(listings["price_clean"].max())
    sel_price = st.slider(
        "Rango de precio por noche (USD)",
        min_value=price_min, max_value=min(price_max, 500.0),
        value=(price_min, min(price_max, 500.0)), step=5.0
    )

    st.markdown("---")
    st.markdown("### ℹ️ Información del Dataset")
    st.metric("📅 Registros calendar", f"{len(calendar):,}")
    st.metric("🏠 Alojamientos", f"{len(listings):,}")
    st.metric("💬 Reseñas", f"{len(reviews):,}")

# Aplicar filtros
mask = pd.Series(True, index=listings.index)
if sel_rt:
    mask &= listings["room_type"].isin(sel_rt)
if sel_nb and "neighbourhood_cleansed" in listings.columns:
    mask &= listings["neighbourhood_cleansed"].isin(sel_nb)
mask &= listings["price_clean"].between(sel_price[0], sel_price[1])
lst_f = listings[mask]

# ══════════════════════════════════════════════════════════════════════════════
#  NAVEGACIÓN POR PESTAÑAS
# ══════════════════════════════════════════════════════════════════════════════
tabs = st.tabs([
    "📊 Resumen",
    "📅 Calendario & Precios",
    "🗺️ Mapa Geográfico",
    "🔬 EDA Avanzado",
    "🤖 Modelos ML",
    "📥 Exportar",
])

# ══════════════════════════════════════════════════════════════════════════════
#  TAB 0 — RESUMEN / KPIs
# ══════════════════════════════════════════════════════════════════════════════
with tabs[0]:
    st.markdown('<div class="section-title">📊 KPIs Principales</div>', unsafe_allow_html=True)

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Alojamientos filtrados", f"{len(lst_f):,}", f"{len(lst_f)/len(listings)*100:.1f}% del total")
    k2.metric("Precio promedio / noche", f"${lst_f['price_clean'].mean():.0f}", f"Mediana ${lst_f['price_clean'].median():.0f}")
    k3.metric("Rating promedio", f"{lst_f['review_scores_rating'].mean():.1f}/100")
    k4.metric("Reviews totales", f"{len(reviews):,}")

    st.markdown("---")
    c1, c2 = st.columns(2)

    with c1:
        st.markdown('<div class="section-title">Distribución de Tipo de Habitación</div>', unsafe_allow_html=True)
        rt_counts = lst_f["room_type"].value_counts()
        fig_pie = px.pie(
            values=rt_counts.values, names=rt_counts.index,
            color_discrete_sequence=PALETTE,
            hole=0.35,
        )
        fig_pie.update_traces(textposition="outside", textinfo="percent+label")
        fig_pie.update_layout(showlegend=False, margin=dict(t=20, b=20))
        st.plotly_chart(fig_pie, use_container_width=True)

    with c2:
        st.markdown('<div class="section-title">Top 10 Vecindarios</div>', unsafe_allow_html=True)
        top_nb = lst_f["neighbourhood_cleansed"].value_counts().head(10)
        fig_nb = px.bar(
            x=top_nb.values, y=top_nb.index, orientation="h",
            color_discrete_sequence=[C1],
            labels={"x": "Número de Listados", "y": "Vecindario"},
        )
        fig_nb.update_layout(yaxis={"categoryorder": "total ascending"}, margin=dict(t=20, b=20))
        st.plotly_chart(fig_nb, use_container_width=True)

    st.markdown("---")
    st.markdown('<div class="section-title">Distribución de Precios</div>', unsafe_allow_html=True)
    fig_hist = px.histogram(
        lst_f[lst_f["price_clean"] <= 500], x="price_clean", nbins=60,
        color_discrete_sequence=[C1],
        labels={"price_clean": "Precio por noche (USD)", "count": "Frecuencia"},
    )
    fig_hist.add_vline(x=lst_f["price_clean"].mean(), line_dash="dash",
                       line_color=C4, annotation_text=f"Media: ${lst_f['price_clean'].mean():.0f}")
    fig_hist.add_vline(x=lst_f["price_clean"].median(), line_dash="dot",
                       line_color=C5, annotation_text=f"Mediana: ${lst_f['price_clean'].median():.0f}")
    fig_hist.update_layout(margin=dict(t=20, b=20))
    st.plotly_chart(fig_hist, use_container_width=True)

    st.markdown(
        '<div class="insight-box">💡 <b>Insight:</b> La distribución de precios está sesgada a la derecha '
        '(Media > Mediana), lo que indica la presencia de alojamientos premium que elevan el promedio. '
        'El 80% de los alojamientos se encuentran por debajo de los $200/noche.</div>',
        unsafe_allow_html=True,
    )

# ══════════════════════════════════════════════════════════════════════════════
#  TAB 1 — CALENDARIO & PRECIOS
# ══════════════════════════════════════════════════════════════════════════════
with tabs[1]:
    st.markdown('<div class="section-title">📅 Análisis de Precios y Disponibilidad en el Tiempo</div>', unsafe_allow_html=True)

    # Precio mensual promedio
    monthly = calendar.groupby("month_name")["price_clean"].agg(["mean", "median"]).reset_index()
    monthly["date_sort"] = pd.to_datetime(monthly["month_name"], format="%b %Y")
    monthly = monthly.sort_values("date_sort")

    fig_monthly = go.Figure()
    fig_monthly.add_trace(go.Bar(
        x=monthly["month_name"], y=monthly["mean"],
        name="Precio Promedio", marker_color=C1, opacity=0.8
    ))
    fig_monthly.add_trace(go.Scatter(
        x=monthly["month_name"], y=monthly["median"],
        name="Mediana", mode="lines+markers",
        line=dict(color=C4, width=2.5), marker=dict(size=6)
    ))
    fig_monthly.update_layout(
        title="Precio Promedio Mensual (USD)",
        xaxis_title="Mes", yaxis_title="Precio (USD)",
        legend=dict(orientation="h", y=1.02, x=0.5, xanchor="center"),
        hovermode="x unified", margin=dict(t=60, b=40),
    )
    st.plotly_chart(fig_monthly, use_container_width=True)

    st.markdown(
        '<div class="insight-box">💡 Pico de precios en <b>junio-agosto</b> (temporada turística alta). '
        'Los precios de diciembre-febrero son los más bajos del año.</div>',
        unsafe_allow_html=True,
    )

    # Disponibilidad por día de la semana
    st.markdown("---")
    day_order = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
    day_es    = ["Lunes", "Martes", "Miércoles", "Jueves", "Viernes", "Sábado", "Domingo"]

    avail_day = (
        calendar.groupby(["day_name", "available"])
        .size().unstack(fill_value=0)
        .reindex(day_order)
    )
    if "t" in avail_day.columns and "f" in avail_day.columns:
        avail_day["pct_occ"] = avail_day["f"] / (avail_day["f"] + avail_day["t"]) * 100
        fig_avail = px.bar(
            x=day_es, y=avail_day["pct_occ"].values,
            labels={"x": "Día", "y": "% Ocupación"},
            color=avail_day["pct_occ"].values,
            color_continuous_scale=["#B3D9F2", "#065A82"],
            title="% Ocupación por Día de la Semana",
        )
        fig_avail.update_layout(coloraxis_showscale=False, margin=dict(t=60, b=40))
        st.plotly_chart(fig_avail, use_container_width=True)

    # Ganancias del top listing
    st.markdown("---")
    st.markdown("### 💰 Ganancias Diarias del Listing con Mayores Ingresos")
    top_id = calendar.groupby("listing_id")["price_clean"].sum().idxmax()
    df_top = calendar[calendar["listing_id"] == top_id].groupby("date")["price_clean"].sum().reset_index()
    fig_earn = px.area(df_top, x="date", y="price_clean",
                       labels={"date": "Fecha", "price_clean": "Ingreso (USD)"},
                       color_discrete_sequence=[C1])
    fig_earn.update_traces(fill="tozeroy", fillcolor="rgba(6,90,130,0.15)")
    fig_earn.update_layout(title=f"Listing #{int(top_id)} — Ingresos Diarios", margin=dict(t=60, b=40))
    st.plotly_chart(fig_earn, use_container_width=True)

# ══════════════════════════════════════════════════════════════════════════════
#  TAB 2 — MAPA GEOGRÁFICO
# ══════════════════════════════════════════════════════════════════════════════
with tabs[2]:
    st.markdown('<div class="section-title">🗺️ Distribución Geográfica de Alojamientos</div>', unsafe_allow_html=True)

    if "latitude" in lst_f.columns and "longitude" in lst_f.columns:
        map_df = lst_f[["latitude", "longitude", "price_clean", "room_type",
                         "neighbourhood_cleansed", "review_scores_rating"]].dropna()
        map_df = map_df.rename(columns={
            "price_clean": "Precio (USD)",
            "room_type": "Tipo",
            "neighbourhood_cleansed": "Vecindario",
            "review_scores_rating": "Rating",
        })

        map_mode = st.radio("Vista del mapa", ["Dispersión", "Mapa de Calor"], horizontal=True)

        if map_mode == "Dispersión":
            fig_map = px.scatter_mapbox(
                map_df.sample(min(2000, len(map_df)), random_state=42),
                lat="latitude", lon="longitude",
                color="Precio (USD)", size="Precio (USD)",
                hover_data=["Tipo", "Vecindario", "Rating"],
                color_continuous_scale="Blues",
                size_max=12, zoom=11,
                mapbox_style="carto-positron",
                title="Alojamientos en Seattle (muestra 2,000)",
            )
        else:
            fig_map = px.density_mapbox(
                map_df, lat="latitude", lon="longitude",
                z="Precio (USD)", radius=14, zoom=11,
                color_continuous_scale="Blues",
                mapbox_style="carto-positron",
                title="Mapa de Calor — Concentración de Alojamientos",
            )
        fig_map.update_layout(margin=dict(t=60, b=0), height=550)
        st.plotly_chart(fig_map, use_container_width=True)
    else:
        st.info("Las columnas de latitud/longitud no están disponibles en el dataset cargado.")

# ══════════════════════════════════════════════════════════════════════════════
#  TAB 3 — EDA AVANZADO
# ══════════════════════════════════════════════════════════════════════════════
with tabs[3]:
    st.markdown('<div class="section-title">🔬 Exploración Avanzada de Datos</div>', unsafe_allow_html=True)

    eda_opt = st.selectbox("Selecciona análisis", [
        "Matriz de Correlación",
        "Precio por Tipo de Propiedad",
        "Distribución de Review Scores",
        "Boxplot: Precio por Tipo de Habitación",
        "Análisis de Outliers",
    ])

    num_cols_eda = [
        "price_clean", "accommodates", "bathrooms", "bedrooms", "beds",
        "review_scores_rating", "review_scores_value",
        "number_of_reviews", "availability_365", "reviews_per_month",
    ]

    if eda_opt == "Matriz de Correlación":
        corr = lst_f[num_cols_eda].corr()
        mask = np.triu(np.ones_like(corr, dtype=bool), k=1)

        fig_corr, ax = plt.subplots(figsize=(10, 8))
        sns.heatmap(
            corr, mask=~mask, annot=True, fmt=".2f",
            cmap="RdBu_r", center=0, square=True,
            linewidths=0.5, ax=ax, vmin=-1, vmax=1,
            xticklabels=[c.replace("_", "\n") for c in num_cols_eda],
            yticklabels=[c.replace("_", "\n") for c in num_cols_eda],
        )
        ax.set_title("Matriz de Correlación de Pearson", fontsize=14, fontweight="bold", pad=15)
        plt.tight_layout()
        st.pyplot(fig_corr)

        price_corr = corr["price_clean"].drop("price_clean").sort_values(ascending=False)
        st.markdown("#### Correlaciones con el Precio")
        corr_df = pd.DataFrame({
            "Variable": price_corr.index,
            "Correlación": price_corr.values.round(4),
            "Fuerza": ["Fuerte" if abs(v) > 0.5 else "Moderada" if abs(v) > 0.3 else "Débil" for v in price_corr.values],
            "Dirección": ["↑ Positiva" if v > 0 else "↓ Negativa" for v in price_corr.values],
        })
        st.dataframe(corr_df, use_container_width=True)

    elif eda_opt == "Precio por Tipo de Propiedad":
        if "property_type" in lst_f.columns:
            prop = lst_f.groupby("property_type").agg(
                precio_medio=("price_clean", "mean"),
                n=("price_clean", "count")
            ).sort_values("n", ascending=False).head(8).reset_index()

            fig_prop = px.bar(
                prop, x="property_type", y="precio_medio",
                color="precio_medio", color_continuous_scale="Blues",
                text=prop["n"].apply(lambda v: f"n={v:,}"),
                labels={"property_type": "Tipo de Propiedad", "precio_medio": "Precio Promedio (USD)"},
                title="Precio Promedio por Tipo de Propiedad",
            )
            fig_prop.update_traces(textposition="outside")
            fig_prop.update_layout(coloraxis_showscale=False, xaxis_tickangle=-30, margin=dict(t=60, b=80))
            st.plotly_chart(fig_prop, use_container_width=True)

    elif eda_opt == "Distribución de Review Scores":
        rev_cols = [
            "review_scores_rating", "review_scores_accuracy",
            "review_scores_cleanliness", "review_scores_checkin",
            "review_scores_communication", "review_scores_location",
            "review_scores_value",
        ]
        rev_labels = ["Rating", "Precisión", "Limpieza", "Check-in",
                      "Comunicación", "Ubicación", "Valor"]

        fig_rev = make_subplots(rows=2, cols=4, subplot_titles=rev_labels)
        for i, (col, lbl) in enumerate(zip(rev_cols, rev_labels)):
            r, c = divmod(i, 4)
            fig_rev.add_trace(
                go.Histogram(x=lst_f[col], nbinsx=20, marker_color=PALETTE[i % len(PALETTE)],
                             name=lbl, showlegend=False),
                row=r + 1, col=c + 1,
            )
        fig_rev.update_layout(
            title_text="Distribución de Review Scores",
            height=500, margin=dict(t=80, b=20),
        )
        st.plotly_chart(fig_rev, use_container_width=True)

    elif eda_opt == "Boxplot: Precio por Tipo de Habitación":
        fig_box = px.box(
            lst_f[lst_f["price_clean"] <= 500],
            x="room_type", y="price_clean",
            color="room_type",
            color_discrete_sequence=PALETTE,
            labels={"room_type": "Tipo de Habitación", "price_clean": "Precio (USD)"},
            title="Distribución de Precio por Tipo de Habitación",
        )
        fig_box.update_layout(showlegend=False, margin=dict(t=60, b=20))
        st.plotly_chart(fig_box, use_container_width=True)

    elif eda_opt == "Análisis de Outliers":
        st.markdown("#### Precios extremos detectados")
        q1 = lst_f["price_clean"].quantile(0.25)
        q3 = lst_f["price_clean"].quantile(0.75)
        iqr = q3 - q1
        outliers = lst_f[lst_f["price_clean"] > q3 + 1.5 * iqr]
        st.metric("Outliers de precio", f"{len(outliers):,}",
                  f"{len(outliers)/len(lst_f)*100:.1f}% de los listados")

        fig_out = px.scatter(
            lst_f[lst_f["price_clean"] <= 800],
            x="accommodates", y="price_clean",
            color="room_type", color_discrete_sequence=PALETTE,
            opacity=0.4, size_max=10,
            labels={"accommodates": "Capacidad (personas)", "price_clean": "Precio (USD)"},
            title="Precio vs Capacidad (outliers ≤ $800)",
        )
        fig_out.add_hline(y=q3 + 1.5 * iqr, line_dash="dash",
                          line_color="red", annotation_text="Límite IQR")
        st.plotly_chart(fig_out, use_container_width=True)

# ══════════════════════════════════════════════════════════════════════════════
#  TAB 4 — MODELOS ML
# ══════════════════════════════════════════════════════════════════════════════
with tabs[4]:
    st.markdown('<div class="section-title">🤖 Modelos de Machine Learning</div>', unsafe_allow_html=True)

    ml_mode = st.radio(
        "Selecciona modelo",
        ["📈 Regresión — Predicción de Precio",
         "🏅 Clasificación — Predicción Superhost",
         "🔵 Clustering — Segmentación"],
        horizontal=True,
    )

    # ── Features comunes ──────────────────────────────────────────────────────
    features_reg = [
        "accommodates", "bathrooms", "bedrooms", "beds",
        "review_scores_rating", "review_scores_value",
        "number_of_reviews", "availability_365", "minimum_nights",
        "reviews_per_month",
    ]
    # Añadir dummies si existen
    for d in ["rt_Private room", "rt_Shared room"]:
        if d in listings.columns:
            features_reg.append(d)

    features_reg = [f for f in features_reg if f in lst_f.columns]

    # ── REGRESIÓN ─────────────────────────────────────────────────────────────
    if "Regresión" in ml_mode:
        st.markdown("### 📈 Predicción de Precio por Noche")

        with st.expander("⚙️ Configuración", expanded=True):
            test_size = st.slider("Tamaño del conjunto de prueba", 0.1, 0.4, 0.2, 0.05)
            sel_models = st.multiselect(
                "Modelos a entrenar",
                ["Linear Regression", "Ridge", "Lasso", "Random Forest", "Gradient Boosting"],
                default=["Linear Regression", "Random Forest", "Gradient Boosting"],
            )

        if st.button("🚀 Entrenar Modelos de Regresión"):
            with st.spinner("Entrenando modelos…"):
                X = lst_f[features_reg].dropna()
                y = lst_f.loc[X.index, "price_clean"]
                X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=test_size, random_state=42)

                sc = StandardScaler()
                X_tr_sc = sc.fit_transform(X_tr)
                X_te_sc = sc.transform(X_te)

                model_map = {
                    "Linear Regression": (LinearRegression(), True),
                    "Ridge": (Ridge(alpha=1.0), True),
                    "Lasso": (Lasso(alpha=1.0), True),
                    "Random Forest": (RandomForestRegressor(n_estimators=100, max_depth=10, random_state=42), False),
                    "Gradient Boosting": (GradientBoostingRegressor(n_estimators=100, max_depth=5, random_state=42), False),
                }

                results = {}
                for nm in sel_models:
                    if nm not in model_map:
                        continue
                    mdl, scaled = model_map[nm]
                    Xtr_u = X_tr_sc if scaled else X_tr
                    Xte_u = X_te_sc if scaled else X_te
                    mdl.fit(Xtr_u, y_tr)
                    y_pred = mdl.predict(Xte_u)
                    rmse = np.sqrt(mean_squared_error(y_te, y_pred))
                    mae  = mean_absolute_error(y_te, y_pred)
                    r2   = r2_score(y_te, y_pred)
                    results[nm] = {"RMSE": rmse, "MAE": mae, "R²": r2, "model": mdl}

                res_df = pd.DataFrame(results).T.drop(columns="model").astype(float).round(4)
                st.markdown("#### Resultados Comparativos")
                st.dataframe(res_df.style.highlight_max(subset=["R²"], color="#C8E6C9")
                                       .highlight_min(subset=["RMSE", "MAE"], color="#C8E6C9"),
                             use_container_width=True)

                # Gráfica R²
                fig_r2 = px.bar(
                    x=list(results.keys()), y=[v["R²"] for v in results.values()],
                    color=[v["R²"] for v in results.values()],
                    color_continuous_scale="Blues",
                    text=[f"{v['R²']:.3f}" for v in results.values()],
                    labels={"x": "Modelo", "y": "R²"},
                    title="Comparación R² por Modelo",
                )
                fig_r2.update_traces(textposition="outside")
                fig_r2.update_layout(coloraxis_showscale=False, yaxis_range=[0, 1], margin=dict(t=60, b=40))
                st.plotly_chart(fig_r2, use_container_width=True)

                # Importancia de variables (Random Forest si entrenado)
                if "Random Forest" in results:
                    rf = results["Random Forest"]["model"]
                    imp = pd.Series(rf.feature_importances_, index=features_reg).sort_values(ascending=True)
                    fig_imp = px.bar(
                        x=imp.values, y=imp.index, orientation="h",
                        color=imp.values, color_continuous_scale="Blues",
                        labels={"x": "Importancia", "y": "Variable"},
                        title="Importancia de Variables (Random Forest)",
                    )
                    fig_imp.update_layout(coloraxis_showscale=False, margin=dict(t=60, b=20), height=400)
                    st.plotly_chart(fig_imp, use_container_width=True)

    # ── CLASIFICACIÓN ─────────────────────────────────────────────────────────
    elif "Clasificación" in ml_mode:
        st.markdown("### 🏅 Predicción: ¿Es el Anfitrión un Superhost?")

        if "host_is_superhost" not in lst_f.columns:
            st.warning("La columna `host_is_superhost` no está disponible.")
        else:
            features_cls = [f for f in features_reg if f in lst_f.columns]
            df_cls = lst_f[["host_is_superhost"] + features_cls].dropna(subset=["host_is_superhost"])
            df_cls = df_cls.copy()
            df_cls["is_superhost"] = df_cls["host_is_superhost"].map({"t": 1, "f": 0})
            df_cls = df_cls.dropna(subset=["is_superhost"])

            col_a, col_b = st.columns(2)
            n_sh  = (df_cls["is_superhost"] == 1).sum()
            n_nsh = (df_cls["is_superhost"] == 0).sum()
            col_a.metric("Superhosts", f"{n_sh:,}", f"{n_sh/len(df_cls)*100:.1f}%")
            col_b.metric("No Superhosts", f"{n_nsh:,}", f"{n_nsh/len(df_cls)*100:.1f}%")

            if st.button("🚀 Entrenar Clasificador"):
                with st.spinner("Entrenando Random Forest Classifier…"):
                    X_c = df_cls[features_cls]
                    y_c = df_cls["is_superhost"]
                    X_tc, X_ec, y_tc, y_ec = train_test_split(X_c, y_c, test_size=0.2,
                                                                random_state=42, stratify=y_c)
                    rfc = RandomForestClassifier(n_estimators=100, max_depth=10, random_state=42)
                    rfc.fit(X_tc, y_tc)
                    y_pred_c = rfc.predict(X_ec)
                    acc = accuracy_score(y_ec, y_pred_c)
                    report = classification_report(y_ec, y_pred_c,
                                                   target_names=["No Superhost", "Superhost"],
                                                   output_dict=True)

                    st.metric("Accuracy", f"{acc:.4f}")
                    rep_df = pd.DataFrame(report).T.round(3)
                    st.dataframe(rep_df, use_container_width=True)

                    # Importancia
                    imp_c = pd.Series(rfc.feature_importances_, index=features_cls).sort_values(ascending=True)
                    fig_ic = px.bar(
                        x=imp_c.values, y=imp_c.index, orientation="h",
                        color=imp_c.values, color_continuous_scale="Blues",
                        labels={"x": "Importancia", "y": "Variable"},
                        title="Variables Importantes para Predecir Superhost",
                    )
                    fig_ic.update_layout(coloraxis_showscale=False, margin=dict(t=60, b=20), height=400)
                    st.plotly_chart(fig_ic, use_container_width=True)

    # ── CLUSTERING ────────────────────────────────────────────────────────────
    elif "Clustering" in ml_mode:
        st.markdown("### 🔵 Segmentación de Alojamientos (K-Means)")

        k_range = st.slider("Rango de K a evaluar", 2, 8, (2, 6))

        if st.button("🚀 Ejecutar Clustering"):
            with st.spinner("Ejecutando K-Means…"):
                cluster_features = [
                    "price_clean", "accommodates", "bedrooms",
                    "review_scores_rating", "number_of_reviews", "availability_365",
                ]
                cluster_features = [f for f in cluster_features if f in lst_f.columns]
                df_clust = lst_f[cluster_features].dropna()

                sc_c = StandardScaler()
                X_cl = sc_c.fit_transform(df_clust)

                inertias, sils = [], []
                K_vals = range(k_range[0], k_range[1] + 1)
                for k in K_vals:
                    km = KMeans(n_clusters=k, random_state=42, n_init=10)
                    lbl = km.fit_predict(X_cl)
                    inertias.append(km.inertia_)
                    sils.append(silhouette_score(X_cl, lbl))

                fig_elbow = make_subplots(rows=1, cols=2,
                                          subplot_titles=["Método del Codo (Inercia)", "Silhouette Score"])
                fig_elbow.add_trace(go.Scatter(x=list(K_vals), y=inertias, mode="lines+markers",
                                               marker_color=C1, name="Inercia"), row=1, col=1)
                fig_elbow.add_trace(go.Scatter(x=list(K_vals), y=sils, mode="lines+markers",
                                               marker_color=C4, name="Silhouette"), row=1, col=2)
                fig_elbow.update_layout(title_text="Selección de K", showlegend=False, height=350, margin=dict(t=80))
                st.plotly_chart(fig_elbow, use_container_width=True)

                best_k = K_vals[sils.index(max(sils))]
                st.info(f"✅ K óptimo según Silhouette: **{best_k}** (score={max(sils):.4f})")

                k_final = st.number_input("K final a usar", min_value=2, max_value=8, value=3)
                km_f = KMeans(n_clusters=k_final, random_state=42, n_init=10)
                df_clust = df_clust.copy()
                df_clust["Cluster"] = km_f.fit_predict(X_cl)

                cluster_profile = df_clust.groupby("Cluster").mean().round(2)
                cluster_profile["n"] = df_clust.groupby("Cluster").size()
                st.markdown("#### Perfiles de Clusters")
                st.dataframe(cluster_profile, use_container_width=True)

                fig_cl = px.scatter(
                    df_clust[df_clust["price_clean"] <= 500],
                    x="accommodates", y="price_clean",
                    color=df_clust[df_clust["price_clean"] <= 500]["Cluster"].astype(str),
                    color_discrete_sequence=PALETTE,
                    opacity=0.5,
                    labels={"accommodates": "Capacidad", "price_clean": "Precio (USD)", "color": "Cluster"},
                    title="Segmentación: Precio vs Capacidad",
                )
                fig_cl.update_layout(margin=dict(t=60, b=20))
                st.plotly_chart(fig_cl, use_container_width=True)

# ══════════════════════════════════════════════════════════════════════════════
#  TAB 5 — EXPORTAR
# ══════════════════════════════════════════════════════════════════════════════
with tabs[5]:
    st.markdown('<div class="section-title">📥 Exportar Datos y Resultados</div>', unsafe_allow_html=True)

    col_e1, col_e2 = st.columns(2)

    with col_e1:
        st.markdown("#### 📊 Estadísticas Descriptivas")
        stats = lst_f[features_reg[:8]].describe().round(2)
        csv_stats = stats.to_csv().encode("utf-8")
        st.download_button(
            label="⬇️ Descargar estadísticas (CSV)",
            data=csv_stats,
            file_name="estadisticas_listings.csv",
            mime="text/csv",
        )

    with col_e2:
        st.markdown("#### 🏠 Dataset Listings Filtrado")
        export_cols = ["price_clean", "room_type", "neighbourhood_cleansed",
                       "accommodates", "bedrooms", "bathrooms", "review_scores_rating"]
        export_cols = [c for c in export_cols if c in lst_f.columns]
        csv_lst = lst_f[export_cols].to_csv(index=False).encode("utf-8")
        st.download_button(
            label="⬇️ Descargar listings filtrado (CSV)",
            data=csv_lst,
            file_name="listings_filtrado.csv",
            mime="text/csv",
        )

    st.markdown("---")
    st.markdown("#### 📈 Resumen del Análisis Exploratorio")
    summary = pd.DataFrame({
        "Métrica": [
            "Total alojamientos", "Precio promedio (USD)", "Precio mediana (USD)",
            "Rating promedio", "Reviews totales", "Vecindarios únicos",
        ],
        "Valor": [
            f"{len(lst_f):,}",
            f"${lst_f['price_clean'].mean():.2f}",
            f"${lst_f['price_clean'].median():.2f}",
            f"{lst_f['review_scores_rating'].mean():.1f}/100",
            f"{len(reviews):,}",
            f"{lst_f['neighbourhood_cleansed'].nunique() if 'neighbourhood_cleansed' in lst_f.columns else 'N/A'}",
        ],
    })
    st.dataframe(summary, use_container_width=True, hide_index=True)
    csv_sum = summary.to_csv(index=False).encode("utf-8")
    st.download_button("⬇️ Descargar resumen (CSV)", csv_sum, "resumen_analisis.csv", "text/csv")

    st.markdown("---")
    st.markdown("""
    <div class="insight-box">
    📌 <b>Fuente de datos:</b> Inside Airbnb — Seattle Open Data | Kaggle · Seattle Airbnb Dataset<br>
    🗓️ <b>Fecha:</b> Abril 2026 <br>
    👨‍🎓 <b>Proyecto:</b> MIA09 · Maestría en Inteligencia Artificial y Ciencia de Datos
    </div>
    """, unsafe_allow_html=True)
