"""
Dashboard Streamlit - Práctica final INC-2505 (Unidad 6)
¿El lag nos está costando jugadores? Liga clasificatoria del Club de e-sports.

    streamlit run app.py
"""
import duckdb
import pandas as pd
import streamlit as st

import analisis as an
import graficas as gr

st.set_page_config(page_title="¿El lag nos cuesta jugadores? | INC-2505",
                   page_icon=":material/sports_esports:", layout="wide")


@st.cache_data(show_spinner="Cargando la telemetría con DuckDB...")
def preparar():
    crudos = an.cargar_crudos()
    lim = an.limpiar(crudos)
    sil = an.siluetas(lim.datos)
    return crudos, lim, sil


@st.cache_data
def segmentar(_datos: pd.DataFrame, k: int):
    return an.kmeans(_datos, k)


crudos, lim, sil = preparar()
limpios = lim.datos
k_mejor = int(sil.loc[sil.silueta.idxmax(), "k"])

# ---------------------------------------------------------------------------
# Barra lateral: filtros
# ---------------------------------------------------------------------------
st.sidebar.header("Filtros")
plataformas = st.sidebar.multiselect("Plataforma", ["PC", "Consola"], default=["PC", "Consola"])
conexiones = st.sidebar.multiselect("Tipo de conexión", an.ORDEN_CONEXION, default=an.ORDEN_CONEXION)
rango_horas = st.sidebar.slider("Horas de juego por semana", 0.0, 40.0, (0.0, 40.0), 0.5)
st.sidebar.caption("Los filtros se aplican a las gráficas descriptivas y a la prueba t y la regresión. "
                   "La limpieza y el K-means usan a los 480 jugadores para que los segmentos no cambien "
                   "al filtrar.")
st.sidebar.divider()
st.sidebar.caption(f"Datos: {len(crudos)} registros crudos → {len(limpios)} jugadores limpios. "
                   f"DuckDB {duckdb.__version__}. Datos simulados con intención para la práctica.")

filtro = (limpios.plataforma.isin(plataformas) & limpios.tipo_conexion.isin(conexiones)
          & limpios.horas_semana.between(*rango_horas))
df = limpios[filtro].reset_index(drop=True)
if len(df) < 10:
    st.warning("Con estos filtros quedan menos de 10 jugadores. Amplía los filtros para ver el análisis.")
    st.stop()

# ---------------------------------------------------------------------------
# Encabezado y KPI
# ---------------------------------------------------------------------------
st.title(":material/sports_esports: ¿El lag nos está costando jugadores?")
st.markdown("**Liga clasificatoria en línea del Club de e-sports · temporada otoño 2026.** "
            "Tablero para la mesa directiva del club: decide si vale la pena habilitar una sala con "
            "conexión cableada y qué hacer con cada tipo de jugador.")

t_global = an.prueba_t(limpios)
reg_global = an.regresion(limpios)
seg_mejor, cent_mejor = segmentar(limpios, k_mejor)
lag = cent_mejor[cent_mejor.clave == "lag"]
pct_lag = 100 * lag.jugadores.sum() / len(limpios) if len(lag) else 0
pct_inal = 100 * (df.grupo_conexion == "Inalámbrica").mean()

k1, k2, k3, k4 = st.columns(4)
k1.metric("Jugadores en la vista", f"{len(df)}", f"{pct_inal:.0f} % juega por WiFi o datos",
          delta_color="off", border=True)
k2.metric("Ping mediano", f"{df.ping_ms.median():.0f} ms",
          f"cableada {df[df.grupo_conexion == 'Cableada'].ping_ms.median():.0f} ms · "
          f"inalámbrica {df[df.grupo_conexion == 'Inalámbrica'].ping_ms.median():.0f} ms",
          delta_color="off", border=True)
k3.metric("Brecha de victorias", f"{t_global.diferencia:.1f} pts",
          f"IC 95 %: {t_global.ic_inf:.1f} a {t_global.ic_sup:.1f} · cableada vs inalámbrica",
          delta_color="off", border=True)
k4.metric("Jugadores frenados por el lag", f"{pct_lag:.0f} %",
          f"abandonan {lag.tasa_abandono.iloc[0]:.1f} % de sus partidas" if len(lag) else "",
          delta_color="inverse" if len(lag) else "off", border=True)

tabs = st.tabs([":material/description: 1. Situación y datos", ":material/bar_chart: 2. Exploración",
                ":material/cleaning_services: 3. Limpieza", ":material/functions: 4. Inferencia",
                ":material/hub: 5. Segmentos K-means", ":material/campaign: 6. Historia y decisión"])

# ---------------------------------------------------------------------------
# 1. Situación y datos (U1)
# ---------------------------------------------------------------------------
with tabs[0]:
    c1, c2 = st.columns([3, 2])
    with c1:
        st.subheader("La situación")
        st.markdown(
            "El Club de e-sports organiza cada semestre una **liga clasificatoria 1 vs 1 de un juego de "
            "peleas en línea**. En los juegos de peleas cada fotograma cuenta: con más de 100 ms de ping "
            "los golpes llegan tarde y el jugador pierde aunque sea mejor. Al cierre de la temporada, "
            "varios integrantes se quejaron del lag y algunos dejaron de jugar.\n\n"
            "**Pregunta de decisión:** ¿la latencia por el tipo de conexión está afectando el desempeño "
            "y la permanencia de los jugadores? Si es así, ¿conviene que el club habilite una sala con "
            "conexión cableada y qué acción toma con cada perfil de jugador?")
        st.subheader("¿Por qué este dataset sirve para la pregunta?")
        st.markdown(
            "Une la **telemetría del servidor** (ping, partidas, victorias, abandonos, ELO) con la "
            "**encuesta de cierre** (horas de juego por semana). Así podemos separar el efecto del ping "
            "del efecto de la práctica: alguien puede perder por lag o por jugar poco. "
            "Los datos se **simularon con intención** en DuckDB (semilla fija) a partir de cuatro perfiles "
            "de jugador y con los problemas de calidad típicos de estos registros: ping sin medir, picos "
            "de lag, encuestas sin responder, cuentas con partidas infladas y filas exportadas dos veces.")
    with c2:
        st.subheader("Ética y privacidad")
        st.markdown(
            "- **Seudonimización:** el número de control y el gamertag se reemplazan por un hash "
            "SHA-256 con sal (`jugador_id`); no se puede regresar al alumno.\n"
            "- **Minimización:** no se guardan nombre, correo, IP, ubicación ni datos del proveedor de "
            "internet; la IP solo se usa en el servidor para medir el ping y se descarta.\n"
            "- **Consentimiento:** la encuesta es voluntaria y avisa el uso de los datos.\n"
            "- **No estigmatizar:** los segmentos se presentan agregados; nunca se publica una lista de "
            "\"jugadores malos\" ni de cuentas sospechosas de bot.\n"
            "- **Riesgo identificado:** cruzar plataforma + conexión + horas podría reidentificar a alguien "
            "en grupos pequeños, por eso el tablero no muestra grupos de menos de 10 jugadores.")
    st.subheader("Diccionario de datos")
    dicc = pd.DataFrame([
        ("jugador_id", "Texto (hash)", "Identificador seudonimizado", "Servidor"),
        ("plataforma", "Categórica nominal", "PC o Consola", "Servidor"),
        ("tipo_conexion", "Categórica nominal", "Fibra óptica, Cable/DSL, WiFi, Datos móviles", "Servidor"),
        ("ping_ms", "Numérica continua", "Latencia típica en milisegundos", "Servidor"),
        ("horas_semana", "Numérica continua", "Horas de juego por semana", "Encuesta"),
        ("partidas", "Numérica discreta", "Partidas clasificatorias jugadas en la temporada", "Servidor"),
        ("tasa_victoria", "Numérica continua (%)", "Porcentaje de partidas ganadas", "Servidor"),
        ("tasa_abandono", "Numérica continua (%)", "Porcentaje de partidas abandonadas o desconectadas", "Servidor"),
        ("elo", "Numérica discreta", "Puntuación de habilidad al cierre", "Servidor"),
    ], columns=["Columna", "Tipo", "Descripción", "Fuente"])
    st.dataframe(dicc, hide_index=True, width="stretch")
    st.subheader("Perfil de calidad de los datos crudos (consulta SQL en DuckDB)")
    st.dataframe(an.perfil_calidad(crudos), hide_index=True, width="stretch")
    with st.expander("Ver los primeros 15 registros crudos"):
        st.dataframe(crudos.head(15), hide_index=True, width="stretch")

# ---------------------------------------------------------------------------
# 2. Exploración (U2)
# ---------------------------------------------------------------------------
with tabs[1]:
    st.subheader("Medidas de tendencia central y dispersión")
    vista = st.radio("Datos", ["Crudos (como llegaron)", "Limpios"], horizontal=True, key="vista_u2")
    base = crudos if vista.startswith("Crudos") else df
    st.dataframe(an.descriptiva(base), hide_index=True, width="stretch")

    var = st.selectbox("Variable a explorar", an.NUMERICAS, format_func=an.ETIQUETAS.get, index=0)
    t_var = an.tukey(base[var])
    c1, c2 = st.columns(2)
    s = base[var].dropna()
    sesgo = "a la derecha" if s.mean() > s.median() else "a la izquierda"
    c1.plotly_chart(gr.histograma(base, var, f"La media queda {'arriba' if s.mean() > s.median() else 'abajo'} "
                                              f"de la mediana: la distribución está sesgada {sesgo}"),
                    width="stretch")
    c2.plotly_chart(gr.caja_por_conexion(base, var, t_var, f"{an.ETIQUETAS[var]} por tipo de conexión"),
                    width="stretch")
    st.markdown(f"**Regla de Tukey para {an.ETIQUETAS[var].lower()}:** Q1 = {t_var.q1:,.1f}, "
                f"Q3 = {t_var.q3:,.1f}, IQR = {t_var.iqr:,.1f}. Cercas: [{t_var.inferior:,.1f}, "
                f"{t_var.superior:,.1f}] → **{t_var.n_atipicos} valores atípicos**.")
    st.subheader("Regla de Tukey en todas las variables (datos crudos)")
    st.dataframe(an.tabla_tukey(crudos), hide_index=True, width="stretch")
    st.info(
        "**Anomalías propias del problema.** Los atípicos de **ping** (más de 210 ms, hasta 958 ms) no son "
        "jugadores con mala conexión todo el tiempo: son *lag spikes* que el registro captó en un instante. "
        "Los atípicos de **partidas** (más de 1,144, hasta 7,191) equivalen a jugar más de 10 horas diarias "
        "toda la temporada: patrón de bot de farmeo o cuenta compartida.", icon=":material/search:")
    st.subheader("Comparación entre subgrupos")
    st.dataframe(an.descriptiva_por_conexion(df), hide_index=True, width="stretch")
    st.success("**Hallazgo accionable:** conforme empeora la conexión, el ping sube, la tasa de victoria baja "
               "y los abandonos se triplican (de fibra a datos móviles). Los jugadores por WiFi y datos son "
               f"{pct_inal:.0f} % de la vista: el problema no es marginal.", icon=":material/insights:")

# ---------------------------------------------------------------------------
# 3. Limpieza (U3)
# ---------------------------------------------------------------------------
with tabs[2]:
    st.subheader("Qué se hizo y por qué")
    a, b, c, d = st.columns(4)
    a.metric("Duplicados eliminados", lim.duplicados, border=True)
    b.metric("Picos de ping → faltante", lim.picos_ping, border=True)
    c.metric("Valores imputados (mediana)", lim.imputados_ping + lim.imputados_horas,
             f"{lim.imputados_ping} ping · {lim.imputados_horas} horas", delta_color="off", border=True)
    d.metric("Partidas topadas (capping)", lim.topados_partidas,
             f"tope {lim.limites_partidas[1]:,.0f}", delta_color="off", border=True)
    st.markdown(f"""
| Problema | Técnica | ¿Por qué esta y no otra? |
|---|---|---|
| Filas exportadas dos veces | Eliminar duplicados exactos (`SELECT DISTINCT`) | Contaría doble a un jugador y sesgaría todas las medias. |
| Ping sin medir y *lag spikes* (> {lim.limites_ping[1]:.0f} ms) | **Imputación por mediana de su tipo de conexión** | El pico no es el ping típico: toparlo dejaría un valor igual de falso ({lim.limites_ping[1]:.0f} ms). La mediana no se mueve con atípicos y la de su propia conexión respeta que fibra ≠ datos móviles. Medianas: {', '.join(f'{k} {v:.0f} ms' for k, v in lim.medianas_ping.items())}. |
| Horas sin responder | **Imputación por mediana global** ({lim.mediana_horas:.1f} h) | Las horas están sesgadas a la derecha (maratonistas); la media ({crudos.horas_semana.mean():.1f} h) inflaría el valor imputado. |
| Cuentas con miles de partidas | **Capping (winsorización)** en la cerca superior de Tukey ({lim.limites_partidas[1]:,.0f}) | El dato no es imposible, pero su magnitud distorsiona medias y centroides. Topar conserva al jugador sin dejar que domine. Eliminarlo perdería sus otras variables. |
| Variables en escalas distintas (ms, horas, %) | **Estandarización z-score** para K-means | K-means usa distancias: sin escalar, el ping (decenas a cientos) dominaría a la tasa de abandono (0 a 17). Se eligió z-score sobre min-max porque min-max depende de un solo máximo. |
| Experiencia relativa | **Escalado min-max** de partidas (0 a 1) | Índice legible para la mesa directiva: 1 = el jugador más activo. |
""")
    st.subheader("Cómo cambia el resultado con la limpieza")
    st.dataframe(an.antes_despues(crudos, limpios), hide_index=True, width="stretch")
    r_antes = an.antes_despues(crudos, limpios).iloc[-1]
    st.warning(f"**Sin limpiar, la relación ping-victoria casi desaparece** (r = {r_antes['datos crudos']:.2f}). "
               f"Tras quitar los picos de lag, r = {r_antes['datos limpios']:.2f}. Los picos de 900 ms con "
               "victorias normales escondían el efecto real: la limpieza cambia la conclusión.",
               icon=":material/warning:")
    var3 = st.radio("Variable", ["ping_ms", "partidas", "horas_semana"], format_func=an.ETIQUETAS.get,
                    horizontal=True)
    st.plotly_chart(gr.antes_despues_hist(crudos[var3], limpios[var3], var3,
                                          f"{an.ETIQUETAS[var3]}: antes (gris) y después (azul) de limpiar"),
                    width="stretch")
    with st.expander("Ver la estandarización z-score y el índice min-max"):
        st.dataframe(limpios[["jugador_id"] + an.VARS_KMEANS + [f"z_{c}" for c in an.VARS_KMEANS]
                             + ["partidas", "exp_minmax"]].head(12).round(3), hide_index=True, width="stretch")
        st.caption("Cada z tiene media 0 y desviación 1. z = 2 significa dos desviaciones arriba del promedio.")

# ---------------------------------------------------------------------------
# 4. Inferencia (U4)
# ---------------------------------------------------------------------------
with tabs[3]:
    st.subheader("Prueba t de Student (Welch): ¿ganan más los jugadores con conexión cableada?")
    var_t = st.selectbox("Variable a comparar", ["tasa_victoria", "tasa_abandono", "elo"],
                         format_func=an.ETIQUETAS.get)
    grupos = df.grupo_conexion.value_counts()
    if len(grupos) < 2 or grupos.min() < 5:
        st.info("Para la prueba t se necesitan jugadores cableados e inalámbricos en la vista (al menos 5 de cada uno).")
    else:
        t = an.prueba_t(df, var_t)
        c1, c2 = st.columns([2, 3])
        c1.plotly_chart(gr.intervalo_t(t, f"Media de {an.ETIQUETAS[var_t].lower()} por grupo"), width="stretch")
        decision = "Se rechaza H₀" if t.p < an.ALFA else "No se rechaza H₀"
        c2.markdown(f"""
**Hipótesis** (μ = media de {an.ETIQUETAS[var_t].lower()})
- H₀: μ cableada = μ inalámbrica  · H₁: μ cableada ≠ μ inalámbrica · α = 0.05

| | Cableada | Inalámbrica |
|---|---|---|
| n | {t.n_a} | {t.n_b} |
| Media | {t.media_a:.2f} | {t.media_b:.2f} |

- Diferencia de medias: **{t.diferencia:.2f}**, IC 95 %: **[{t.ic_inf:.2f}, {t.ic_sup:.2f}]**
- t = {t.t:.2f}, gl = {t.gl:.1f}, **p = {t.p:.2e}** → **{decision}**
- Tamaño del efecto d de Cohen = {t.d_cohen:.2f}

**Interpretación:** si el ping no importara, una diferencia así aparecería por azar con probabilidad
{t.p:.1e}. Con 95 % de confianza, la diferencia real está entre {t.ic_inf:.1f} y {t.ic_sup:.1f}; el intervalo
{"no incluye" if t.ic_inf > 0 or t.ic_sup < 0 else "incluye"} el cero.
""")
        with st.expander("Verificación de supuestos"):
            st.markdown(f"""
- **Independencia:** cada jugador aparece una vez (se eliminaron duplicados).
- **Varianzas:** Levene p = {t.levene_p:.3f}. Se usa Welch, que no exige varianzas iguales.
- **Normalidad:** Shapiro-Wilk p = {t.shapiro_a:.3f} (cableada) y {t.shapiro_b:.3f} (inalámbrica).
  Con n > 200 por grupo el teorema central del límite hace que la media sea aproximadamente normal,
  así que la prueba t es robusta aun si Shapiro rechaza.
""")

    st.divider()
    st.subheader("Regresión lineal simple y correlación de Pearson")
    x_var = st.selectbox("Variable explicativa (X)", ["ping_ms", "tasa_abandono", "horas_semana"],
                         format_func=an.ETIQUETAS.get)
    y_var = st.selectbox("Variable de respuesta (Y)", ["tasa_victoria", "elo"], format_func=an.ETIQUETAS.get)
    reg = an.regresion(df, x_var, y_var)
    fuerza = "fuerte" if abs(reg.r) >= 0.6 else "moderada" if abs(reg.r) >= 0.3 else "débil"
    signo = "negativa" if reg.r < 0 else "positiva"
    c1, c2 = st.columns([3, 2])
    c1.plotly_chart(gr.dispersion_regresion(
        df, reg, x_var, y_var,
        f"Relación {fuerza} y {signo}: r = {reg.r:.2f}, cada unidad de {an.ETIQUETAS[x_var].split(' (')[0].lower()} "
        f"cambia {reg.pendiente:+.3f} en {an.ETIQUETAS[y_var].split(' (')[0].lower()}"), width="stretch")
    c2.markdown(f"""
**Modelo:** {an.ETIQUETAS[y_var]} = {reg.intercepto:.2f} {reg.pendiente:+.4f} × {an.ETIQUETAS[x_var]}

- r de Pearson = **{reg.r:.3f}** ({fuerza}, {signo}) · R² = **{reg.r2:.3f}**
- p de la pendiente = {reg.p:.2e}
- IC 95 % de la pendiente: [{reg.ic_pend[0]:.4f}, {reg.ic_pend[1]:.4f}]
- n = {reg.n}

**Lectura:** el {100 * reg.r2:.0f} % de la variación en {an.ETIQUETAS[y_var].lower()} se asocia con
{an.ETIQUETAS[x_var].lower()}.
""")
    if x_var == "ping_ms" and y_var == "tasa_victoria":
        st.markdown(f"Con estos datos, **100 ms más de ping equivalen a {abs(100 * reg.pendiente):.0f} puntos "
                    "menos de tasa de victoria**.")
    c1, c2 = st.columns(2)
    c1.plotly_chart(gr.residuos(reg, "Residuos contra ajustados: sin patrón claro de embudo"), width="stretch")
    c2.plotly_chart(gr.qq(reg, f"Q-Q normal de los residuos (Shapiro p = {reg.shapiro_res:.3f})"), width="stretch")
    if x_var == "ping_ms":
        st.warning(f"""**Limitaciones: correlación no implica causalidad.**
- Quien juega por datos móviles también puede tener menos tiempo para practicar. Para revisarlo se calculó la
  **correlación parcial** ping-victoria controlando las horas de juego: r = {reg.r_parcial_horas:.2f}
  (simple: r = {reg.r:.2f}). {'Casi no cambia, así que las horas no explican la relación' if abs(reg.r - reg.r_parcial_horas) < 0.1 else 'Cambia de forma notable: las horas explican parte de la relación'}, pero puede haber otros confusores
  (equipo, monitor, experiencia previa).
- Los datos son observacionales: para probar causalidad, el club tendría que comparar a los mismos jugadores
  antes y después de pasar a la sala cableada.
- Los residuos no son perfectamente normales; con n = {reg.n} la inferencia sobre la pendiente sigue siendo
  confiable, pero los intervalos de predicción individuales serían aproximados.""", icon=":material/rule:")
    else:
        st.warning("**Correlación no implica causalidad.** Esta relación es observacional; puede haber "
                   "variables de confusión (por ejemplo, el ping o la experiencia previa).", icon=":material/rule:")

# ---------------------------------------------------------------------------
# 5. K-means (U5)
# ---------------------------------------------------------------------------
with tabs[4]:
    st.subheader("Selección de k con el coeficiente de silueta")
    c1, c2 = st.columns([2, 3])
    c1.plotly_chart(gr.silueta(sil, k_mejor, f"k = {k_mejor} da los grupos mejor separados"), width="stretch")
    c2.markdown(f"""
Se agrupó a los {len(limpios)} jugadores con **K-means** usando cuatro variables estandarizadas (z-score):
ping, horas por semana, tasa de victoria y tasa de abandono (20 inicializaciones, semilla 42).

El **coeficiente de silueta** mide qué tan cerca está cada jugador de su grupo comparado con el grupo vecino
(de -1 a 1). Se probó k de 2 a 8. **k = {k_mejor}** tiene la silueta más alta
({sil.silueta.max():.3f}), así que es el número de segmentos con mejor separación. Con k = {k_mejor + 1} la
silueta cae a {sil.loc[sil.k == k_mejor + 1, 'silueta'].iloc[0]:.3f}: partir más grupos ya no agrega perfiles distintos.
""")
    k = st.slider("Explora otro número de grupos", 2, 8, k_mejor,
                  help=f"El valor recomendado por la silueta es k = {k_mejor}.")
    seg, cent = segmentar(limpios, k)
    if k != k_mejor:
        st.caption(f"Estás viendo k = {k}. Los nombres y acciones están pensados para k = {k_mejor}.")
    st.plotly_chart(gr.segmentos(seg, "Los frenados por el lag forman un grupo propio: ping alto y pocas victorias"),
                    width="stretch")
    st.plotly_chart(gr.perfil_segmentos(cent, limpios, "Perfil de cada segmento (rojo = arriba del promedio, azul = abajo)"),
                    width="stretch")
    st.subheader("Segmentos y acción para cada uno")
    for _, fila in cent.sort_values("jugadores", ascending=False).iterrows():
        with st.container(border=True):
            a, b = st.columns([2, 3])
            a.markdown(f"**{fila.segmento}** · {fila.jugadores} jugadores ({100 * fila.jugadores / len(limpios):.0f} %)  \n"
                       f"{fila['descripción']}  \n"
                       f"Ping {fila.ping_ms:.0f} ms · {fila.horas_semana:.1f} h/sem · victoria {fila.tasa_victoria:.1f} % · "
                       f"abandono {fila.tasa_abandono:.1f} % · {fila['% cableada']:.0f} % cableados")
            b.markdown(f"**Acción:** {fila['acción propuesta']}")

# ---------------------------------------------------------------------------
# 6. Historia y decisión (U6)
# ---------------------------------------------------------------------------
with tabs[5]:
    lagf = cent_mejor[cent_mejor.clave == "lag"].iloc[0]
    comp = cent_mejor[cent_mejor.clave == "competitivo"].iloc[0]
    st.subheader("De los datos a la decisión")
    st.markdown(f"""
**1. Contexto.** La liga cerró la temporada con {len(limpios)} jugadores. El {100 * (limpios.grupo_conexion == 'Inalámbrica').mean():.0f} %
juega por WiFi o datos móviles.

**2. El detonante.** Al limpiar los datos apareció lo que los picos de lag escondían: la correlación entre
ping y victorias pasó de {an.antes_despues(crudos, limpios).iloc[-1]['datos crudos']:.2f} a **{reg_global.r:.2f}**.

**3. La evidencia.** Los jugadores con conexión cableada ganan **{t_global.diferencia:.1f} puntos más**
(IC 95 %: {t_global.ic_inf:.1f} a {t_global.ic_sup:.1f}; p < 0.001). Cada 100 ms de ping cuestan
**{abs(100 * reg_global.pendiente):.0f} puntos** de tasa de victoria, aun controlando las horas de práctica.

**4. El punto crítico.** K-means encontró un segmento de **{int(lagf.jugadores)} jugadores ({100 * lagf.jugadores / len(limpios):.0f} %)
frenados por el lag**: ping de {lagf.ping_ms:.0f} ms, ganan {lagf.tasa_victoria:.0f} % y abandonan
{lagf.tasa_abandono:.1f} % de sus partidas, {lagf.tasa_abandono / comp.tasa_abandono:.0f} veces más que los competitivos.
Solo el {lagf['% cableada']:.0f} % de ellos tiene conexión cableada. Son los que más riesgo tienen de dejar la liga.
""")
    st.subheader("Recomendación a la mesa directiva")
    with st.container(border=True):
        st.markdown(f"""
| Paso | Mensaje |
|---|---|
| **Resultado** | La conexión inalámbrica se asocia con {t_global.diferencia:.0f} puntos menos de victorias y el doble o triple de abandonos. |
| **Comparación** | Cableada {t_global.media_a:.1f} % de victorias contra {t_global.media_b:.1f} % inalámbrica. |
| **Interpretación** | Lo que sabemos: el ping explica el {100 * reg_global.r2:.0f} % de la variación en victorias. Lo que aún no sabemos: si el ping es la causa o si hay otros factores (equipo, experiencia). |
| **Propuesta** | Habilitar una **sala cableada** de 8 equipos en el laboratorio para las jornadas de liga, con prioridad al segmento *frenados por el lag*. |
| **Decisión solicitada** | Aprobar un piloto de 4 semanas y medir el ping, las victorias y los abandonos de esos jugadores antes y después. |
""")
    st.subheader("Plan por segmento")
    st.dataframe(cent_mejor[["segmento", "jugadores", "acción propuesta"]].sort_values("jugadores", ascending=False),
                 hide_index=True, width="stretch")
    st.caption("Cómo sabremos si funcionó: meta del piloto, bajar el ping mediano del segmento a menos de 60 ms "
               "y su tasa de abandono a menos del 6 %.")

st.divider()
st.caption("Práctica final · Análisis y Exploración de Datos (INC-2505) · TecNM, Instituto Tecnológico de Cuautla · "
           "Ingeniería en Sistemas Computacionales, 7.º semestre. Python, DuckDB y Streamlit.")
