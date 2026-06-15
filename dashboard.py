import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import numpy as np
from sklearn.linear_model import LinearRegression
from sqlalchemy import create_engine
from sqlalchemy.engine import URL

# ── Configuração da página ────────────────────────────────────────────────────
st.set_page_config(
    page_title="LeishBase Dashboard",
    page_icon="🦟",
    layout="wide",
)

# ── Carregamento de dados ─────────────────────────────────────────────────────
@st.cache_data
def load_data():
    db = st.secrets["database"]
    engine = create_engine(
        URL.create(
            drivername="postgresql+psycopg2",
            username=db["user"],
            password=db["password"],
            host=db["host"],
            port=int(db["port"]),
            database=db["dbname"],
        ),
        connect_args={"sslmode": "require"},
    )
    return pd.read_sql("""
        SELECT
            n.id, n.ano, n.quantidade,
            m.nome        AS municipio,
            e.sigla       AS estado,
            f.descricao   AS forma_clinica,
            c.descricao   AS caracterizacao
        FROM notificacao n
        LEFT JOIN municipio m     ON m.id = n.municipio_id
        LEFT JOIN estado e        ON e.id = m.estado_id
        LEFT JOIN forma_clinica f ON f.id = n.forma_clinica_id
        LEFT JOIN caracterizacao c ON c.id = n.caracterizacao_id
        ORDER BY n.ano ASC
    """, engine)

df = load_data()

# ── Sidebar — Filtros ─────────────────────────────────────────────────────────
st.sidebar.header("🔍 Filtros")

anos = sorted(df["ano"].unique())
ano_range = st.sidebar.slider(
    "Período", min_value=int(min(anos)), max_value=int(max(anos)),
    value=(int(min(anos)), int(max(anos)))
)

estados = ["Todos"] + sorted(df["estado"].dropna().unique())
estado_sel = st.sidebar.selectbox("Estado", estados)

formas = ["Todas"] + sorted(df["forma_clinica"].dropna().unique())
forma_sel = st.sidebar.selectbox("Forma Clínica", formas)

# ── Aplica filtros ────────────────────────────────────────────────────────────
mask = df["ano"].between(ano_range[0], ano_range[1])
if estado_sel != "Todos":
    mask &= df["estado"] == estado_sel
if forma_sel != "Todas":
    mask &= df["forma_clinica"] == forma_sel

dff = df[mask]

# ── Título ────────────────────────────────────────────────────────────────────
st.title("🦟 Dashboard — Leishmaniose (LeishBase)")
st.caption(f"Período selecionado: {ano_range[0]} – {ano_range[1]}  |  Estado: {estado_sel}  |  Forma clínica: {forma_sel}")

# ── KPIs ─────────────────────────────────────────────────────────────────────
total_casos   = int(dff["quantidade"].sum())
total_mun     = dff["municipio"].nunique()
total_especies = dff["caracterizacao"].dropna().nunique()
forma_top     = (dff.groupby("forma_clinica")["quantidade"].sum()
                    .idxmax() if not dff.empty else "—")

k1, k2, k3, k4 = st.columns(4)
k1.metric("🔢 Total de Casos", f"{total_casos:,}")
k2.metric("🏙️ Municípios Afetados", total_mun)
k3.metric("🧬 Espécies Identificadas", total_especies)
k4.metric("📋 Forma Clínica Predominante", forma_top)

st.divider()

# ── Linha 1: Evolução anual + Forma clínica ───────────────────────────────────
col1, col2 = st.columns(2)

with col1:
    st.subheader("📈 Evolução Anual de Casos")
    ev = dff.groupby("ano")["quantidade"].sum().reset_index()
    fig = px.bar(ev, x="ano", y="quantidade", text="quantidade",
                 color="quantidade", color_continuous_scale="Blues",
                 labels={"ano": "Ano", "quantidade": "Casos"})
    fig.update_traces(textposition="outside")
    fig.update_layout(showlegend=False, coloraxis_showscale=False,
                      xaxis=dict(tickmode="linear"))
    st.plotly_chart(fig, use_container_width=True)

with col2:
    st.subheader("🩺 Distribuição por Forma Clínica")
    fc = dff.groupby("forma_clinica")["quantidade"].sum().reset_index()
    fig2 = px.pie(fc, names="forma_clinica", values="quantidade",
                  hole=0.4, color_discrete_sequence=px.colors.qualitative.Set2)
    fig2.update_traces(textinfo="percent+label")
    st.plotly_chart(fig2, use_container_width=True)

# ── Linha 2: Mapa de calor + Top municípios ───────────────────────────────────
col3, col4 = st.columns(2)

with col3:
    st.subheader("🗺️ Heatmap — Forma Clínica × Ano")
    heat = (dff.groupby(["forma_clinica", "ano"])["quantidade"].sum()
               .unstack(fill_value=0))
    fig3 = px.imshow(heat, text_auto=True, color_continuous_scale="Blues",
                     labels={"x": "Ano", "y": "Forma Clínica", "color": "Casos"},
                     aspect="auto")
    st.plotly_chart(fig3, use_container_width=True)

with col4:
    st.subheader("🏆 Top 10 Municípios")
    top = (dff.groupby("municipio")["quantidade"].sum()
              .sort_values(ascending=False).head(10).reset_index())
    fig4 = px.bar(top, x="quantidade", y="municipio", orientation="h",
                  text="quantidade", color="quantidade",
                  color_continuous_scale="Oranges",
                  labels={"quantidade": "Casos", "municipio": "Município"})
    fig4.update_layout(yaxis={"categoryorder": "total ascending"},
                       coloraxis_showscale=False)
    st.plotly_chart(fig4, use_container_width=True)

# ── Linha 3: Espécies identificadas + Estado × Ano ───────────────────────────
col5, col6 = st.columns(2)

with col5:
    st.subheader("🧬 Casos por Espécie Identificada")
    esp = (dff.dropna(subset=["caracterizacao"])
              .groupby("caracterizacao")["quantidade"].sum()
              .sort_values(ascending=False).reset_index())
    fig5 = px.bar(esp, x="caracterizacao", y="quantidade", text="quantidade",
                  color="quantidade", color_continuous_scale="Teal",
                  labels={"caracterizacao": "Espécie", "quantidade": "Casos"})
    fig5.update_layout(xaxis_tickangle=-30, coloraxis_showscale=False)
    st.plotly_chart(fig5, use_container_width=True)

with col6:
    st.subheader("🗺️ Heatmap — Estado × Ano")
    heat2 = (dff.groupby(["estado", "ano"])["quantidade"].sum()
                .unstack(fill_value=0))
    fig6 = px.imshow(heat2, text_auto=True, color_continuous_scale="YlOrRd",
                     labels={"x": "Ano", "y": "Estado", "color": "Casos"},
                     aspect="auto")
    st.plotly_chart(fig6, use_container_width=True)

st.divider()

# ── IA: Previsão de casos para os próximos 2 anos ────────────────────────────
st.subheader("🤖 IA — Previsão de Casos (Regressão Linear)")
st.caption("Modelo simples treinado com os dados históricos filtrados para estimar os próximos 2 anos.")

serie = dff.groupby("ano")["quantidade"].sum().reset_index()

if len(serie) >= 3:
    X = serie["ano"].values.reshape(-1, 1)
    y = serie["quantidade"].values

    model = LinearRegression()
    model.fit(X, y)

    anos_hist  = serie["ano"].values
    anos_prev  = np.array([anos_hist[-1] + 1, anos_hist[-1] + 2])
    anos_plot  = np.concatenate([anos_hist, anos_prev])
    y_hist_fit = model.predict(X)
    y_prev     = model.predict(anos_prev.reshape(-1, 1)).clip(min=0)

    r2 = model.score(X, y)

    fig_ia = go.Figure()
    fig_ia.add_trace(go.Bar(
        x=anos_hist.astype(str), y=y,
        name="Casos Reais", marker_color="#1565C0", opacity=0.8
    ))
    fig_ia.add_trace(go.Scatter(
        x=anos_plot.astype(str),
        y=np.concatenate([y_hist_fit, y_prev]),
        mode="lines+markers+text",
        name="Tendência / Previsão",
        line=dict(color="#E53935", dash="dash", width=2),
        marker=dict(size=8),
        text=[f"{v:.0f}" for v in np.concatenate([y_hist_fit, y_prev])],
        textposition="top center"
    ))
    fig_ia.add_vrect(
        x0=str(anos_prev[0] - 1) + ".5" if len(anos_plot) > 1 else "0",
        x1=str(anos_prev[-1]),
        fillcolor="rgba(229, 83, 53, 0.08)", line_width=0,
        annotation_text="Previsão", annotation_position="top left"
    )
    fig_ia.update_layout(
        xaxis_title="Ano", yaxis_title="Número de Casos",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1)
    )

    ia1, ia2, ia3 = st.columns(3)
    ia1.metric(f"Previsão {int(anos_prev[0])}", f"{int(y_prev[0]):,} casos")
    ia2.metric(f"Previsão {int(anos_prev[1])}", f"{int(y_prev[1]):,} casos")
    ia3.metric("R² do modelo", f"{r2:.3f}",
               help="Quanto mais próximo de 1, melhor o ajuste da reta aos dados históricos.")

    st.plotly_chart(fig_ia, use_container_width=True)

    tendencia = "crescente 📈" if model.coef_[0] > 0 else "decrescente 📉"
    st.info(
        f"**Interpretação:** A tendência dos casos é **{tendencia}** "
        f"com variação média de **{abs(model.coef_[0]):.1f} casos/ano** "
        f"no período e filtros selecionados."
    )
else:
    st.warning("Selecione um período com pelo menos 3 anos para ativar a previsão.")

st.divider()
st.caption("Fonte: LeishBase  |  IA: Regressão Linear (scikit-learn)  |  Gráficos: Plotly")
