"""Gráficas interactivas (Plotly) del dashboard. Paleta validada para daltonismo."""
from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from scipy import stats

from analisis import ETIQUETAS, ORDEN_CONEXION, Tukey

AZUL, NARANJA, AQUA, AMARILLO = "#257de0", "#f47230", "#00b894", "#f2a600"
GRIS, GRIS_CLARO, TEXTO, TEXTO_2 = "#9c9c9c", "#d9d9d9", "#191919", "#666666"
ROJO = "#ec4647"
COLOR_CONEXION = dict(zip(ORDEN_CONEXION, [AZUL, NARANJA, AQUA, AMARILLO]))
COLOR_GRUPO = {"Cableada": AZUL, "Inalámbrica": NARANJA}
COLOR_SEGMENTO = {"competitivo": AZUL, "casual": NARANJA, "grinder": AQUA, "lag": ROJO}
SIMBOLO_SEGMENTO = {"competitivo": "circle", "casual": "square", "grinder": "diamond", "lag": "x"}
EXTRA = ["#6a4ce2", "#ee7fac", "#008a17", "#f2a600"]


def _estilo(fig: go.Figure, titulo: str, alto: int = 380, xt: str = "", yt: str = "") -> go.Figure:
    fig.update_layout(
        title=dict(text=titulo, font=dict(size=15, color=TEXTO), x=0, xanchor="left"),
        height=alto, margin=dict(l=10, r=10, t=60, b=10), plot_bgcolor="white", paper_bgcolor="white",
        font=dict(color=TEXTO_2, size=12), hoverlabel=dict(bgcolor="white", font_size=12),
        legend=dict(orientation="h", yanchor="bottom", y=1.0, xanchor="right", x=1, title=None),
        bargap=0.06,
    )
    fig.update_xaxes(title=xt, showgrid=False, linecolor=GRIS_CLARO, zeroline=False)
    fig.update_yaxes(title=yt, gridcolor="#f0f0f0", linecolor=GRIS_CLARO, zeroline=False)
    return fig


def histograma(df: pd.DataFrame, col: str, titulo: str) -> go.Figure:
    s = df[col].dropna()
    fig = go.Figure(go.Histogram(x=s, nbinsx=30, marker=dict(color=AZUL, line=dict(color="white", width=1)),
                                 hovertemplate="%{x}<br>%{y} jugadores<extra></extra>", name=ETIQUETAS[col]))
    for val, nombre, color, pos in [(s.mean(), "media", NARANJA, "top right"),
                                    (s.median(), "mediana", TEXTO, "top left")]:
        fig.add_vline(x=val, line=dict(color=color, width=2, dash="dash" if nombre == "media" else "solid"),
                      annotation_text=f"{nombre} {val:,.1f}", annotation_position=pos,
                      annotation_font_color=TEXTO)
    return _estilo(fig, titulo, xt=ETIQUETAS[col], yt="Jugadores")


def caja_por_conexion(df: pd.DataFrame, col: str, t: Tukey, titulo: str) -> go.Figure:
    fig = go.Figure()
    for c in ORDEN_CONEXION:
        s = df.loc[df.tipo_conexion == c, col].dropna()
        fig.add_trace(go.Box(y=s, name=c, marker_color=COLOR_CONEXION[c], boxpoints="outliers",
                             line=dict(width=1.5), hovertemplate=f"{c}<br>%{{y}}<extra></extra>"))
    if np.isfinite(t.superior):
        fig.add_hline(y=t.superior, line=dict(color=ROJO, width=1.5, dash="dot"),
                      annotation_text=f"Cerca superior de Tukey (global) {t.superior:,.1f}",
                      annotation_font_color=TEXTO, annotation_position="top left")
    fig.update_layout(showlegend=False)
    return _estilo(fig, titulo, yt=ETIQUETAS[col])


def antes_despues_hist(crudo: pd.Series, limpio: pd.Series, col: str, titulo: str) -> go.Figure:
    fig = go.Figure()
    rango = (min(crudo.min(), limpio.min()), max(crudo.max(), limpio.max()))
    bins = dict(start=rango[0], end=rango[1], size=(rango[1] - rango[0]) / 40)
    fig.add_trace(go.Histogram(x=crudo.dropna(), xbins=bins, name="Crudos", marker_color=GRIS,
                               opacity=0.55, hovertemplate="%{x}<br>%{y}<extra>Crudos</extra>"))
    fig.add_trace(go.Histogram(x=limpio, xbins=bins, name="Limpios", marker_color=AZUL, opacity=0.75,
                               hovertemplate="%{x}<br>%{y}<extra>Limpios</extra>"))
    fig.update_layout(barmode="overlay")
    return _estilo(fig, titulo, xt=ETIQUETAS[col], yt="Jugadores")


def dispersion_regresion(df: pd.DataFrame, reg, x: str, y: str, titulo: str) -> go.Figure:
    fig = go.Figure()
    for g, color in COLOR_GRUPO.items():
        d = df[df.grupo_conexion == g]
        fig.add_trace(go.Scatter(
            x=d[x], y=d[y], mode="markers", name=g,
            marker=dict(color=color, size=8, opacity=0.65, line=dict(color="white", width=1)),
            customdata=d[["jugador_id", "tipo_conexion"]],
            hovertemplate="Jugador %{customdata[0]}<br>%{customdata[1]}<br>"
                          f"{ETIQUETAS[x]}: %{{x}}<br>{ETIQUETAS[y]}: %{{y}}<extra></extra>"))
    xs = np.linspace(df[x].min(), df[x].max(), 50)
    fig.add_trace(go.Scatter(x=xs, y=reg.intercepto + reg.pendiente * xs, mode="lines", name="Recta OLS",
                             line=dict(color=TEXTO, width=2.5), hoverinfo="skip"))
    return _estilo(fig, titulo, alto=430, xt=ETIQUETAS[x], yt=ETIQUETAS[y])


def residuos(reg, titulo: str) -> go.Figure:
    fig = go.Figure(go.Scatter(x=reg.ajustados, y=reg.residuos, mode="markers",
                               marker=dict(color=AZUL, size=7, opacity=0.6, line=dict(color="white", width=1)),
                               hovertemplate="Ajustado %{x:.1f}<br>Residuo %{y:.1f}<extra></extra>"))
    fig.add_hline(y=0, line=dict(color=TEXTO, width=1.5))
    return _estilo(fig, titulo, alto=330, xt="Valor ajustado", yt="Residuo")


def qq(reg, titulo: str) -> go.Figure:
    (teo, obs), (m, b, _) = stats.probplot(reg.residuos, dist="norm")
    fig = go.Figure(go.Scatter(x=teo, y=obs, mode="markers", marker=dict(color=AZUL, size=6, opacity=0.6),
                               hovertemplate="Teórico %{x:.2f}<br>Observado %{y:.2f}<extra></extra>"))
    fig.add_trace(go.Scatter(x=teo, y=m * teo + b, mode="lines", line=dict(color=TEXTO, width=2), hoverinfo="skip"))
    fig.update_layout(showlegend=False)
    return _estilo(fig, titulo, alto=330, xt="Cuantil teórico normal", yt="Residuo observado")


def intervalo_t(t, titulo: str) -> go.Figure:
    fig = go.Figure()
    for nombre, media, n, color in [(t.grupo_a, t.media_a, t.n_a, COLOR_GRUPO.get(t.grupo_a, AZUL)),
                                    (t.grupo_b, t.media_b, t.n_b, COLOR_GRUPO.get(t.grupo_b, NARANJA))]:
        fig.add_trace(go.Bar(x=[nombre], y=[media], marker_color=color, name=nombre, width=0.5,
                             text=[f"{media:.1f}"], textposition="outside", textfont_color=TEXTO,
                             hovertemplate=f"{nombre}<br>Media %{{y:.2f}}<br>n = {n}<extra></extra>"))
    fig.update_layout(showlegend=False)
    fig.update_traces(marker_cornerradius=4)
    return _estilo(fig, titulo, alto=340, yt=ETIQUETAS[t.variable])


def silueta(sil: pd.DataFrame, k_mejor: int, titulo: str) -> go.Figure:
    fig = go.Figure(go.Scatter(x=sil.k, y=sil.silueta, mode="lines+markers", line=dict(color=GRIS, width=2),
                               marker=dict(size=9, color=[AZUL if k == k_mejor else GRIS for k in sil.k]),
                               hovertemplate="k = %{x}<br>Silueta %{y:.3f}<extra></extra>"))
    fila = sil[sil.k == k_mejor].iloc[0]
    fig.add_annotation(x=k_mejor, y=fila.silueta, text=f"k = {k_mejor}: {fila.silueta:.3f}",
                       showarrow=True, arrowhead=0, ay=-35, font=dict(color=TEXTO))
    fig.update_layout(showlegend=False)
    return _estilo(fig, titulo, alto=330, xt="Número de grupos k", yt="Coeficiente de silueta")


def segmentos(df: pd.DataFrame, titulo: str) -> go.Figure:
    fig = go.Figure()
    for (clave, nombre), d in df.groupby(["clave", "segmento"]):
        color = COLOR_SEGMENTO.get(clave, EXTRA[hash(clave) % len(EXTRA)])
        fig.add_trace(go.Scatter(
            x=d.ping_ms, y=d.tasa_victoria, mode="markers", name=f"{nombre} ({len(d)})",
            marker=dict(color=color, size=9 if clave == "lag" else 8, opacity=0.75,
                        symbol=SIMBOLO_SEGMENTO.get(clave, "triangle-up"), line=dict(color="white", width=1)),
            customdata=d[["horas_semana", "tasa_abandono", "tipo_conexion"]],
            hovertemplate=f"<b>{nombre}</b><br>Ping %{{x}} ms · Victoria %{{y}} %<br>"
                          "Horas/sem %{customdata[0]} · Abandono %{customdata[1]} %<br>%{customdata[2]}<extra></extra>"))
    return _estilo(fig, titulo, alto=450, xt=ETIQUETAS["ping_ms"], yt=ETIQUETAS["tasa_victoria"])


def perfil_segmentos(cent: pd.DataFrame, df: pd.DataFrame, titulo: str) -> go.Figure:
    """Mapa de calor divergente: centroides en z-score (cuántas desviaciones sobre la media)."""
    cols = ["ping_ms", "horas_semana", "tasa_victoria", "tasa_abandono"]
    z = (cent[cols] - df[cols].mean()) / df[cols].std(ddof=0)
    texto = cent[cols].round(1).astype(str)
    fig = go.Figure(go.Heatmap(
        z=z.values, x=[ETIQUETAS[c] for c in cols], y=cent.segmento, zmid=0, zmin=-2, zmax=2,
        colorscale=[[0, "#1757ac"], [0.5, "#efefef"], [1, "#c9302c"]], text=texto.values,
        texttemplate="%{text}", textfont=dict(color=TEXTO), xgap=2, ygap=2,
        colorbar=dict(title="z", thickness=10),
        hovertemplate="%{y}<br>%{x}: %{text}<br>z = %{z:.2f}<extra></extra>"))
    return _estilo(fig, titulo, alto=300)
