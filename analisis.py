"""
Práctica final INC-2505 - Motor analítico del dashboard.

Situación: liga clasificatoria en línea del Club de e-sports (juego de peleas 1 vs 1).
Pregunta de decisión: ¿la latencia (ping) por el tipo de conexión está afectando el
desempeño y la permanencia de los jugadores, y qué debe hacer el club con cada perfil?

Se puede ejecutar desde terminal para ver todos los resultados:

    python analisis.py

U1 carga con DuckDB · U2 descriptiva y Tukey · U3 limpieza · U4 prueba t y regresión
· U5 K-means con silueta.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

RUTA_CSV = Path(__file__).parent / "datos" / "liga_ranked_temporada.csv"
ALFA = 0.05
SEMILLA_KMEANS = 42

NUMERICAS = ["ping_ms", "horas_semana", "partidas", "tasa_victoria", "tasa_abandono", "elo"]
ETIQUETAS = {
    "ping_ms": "Ping (ms)",
    "horas_semana": "Horas de juego por semana",
    "partidas": "Partidas en la temporada",
    "tasa_victoria": "Tasa de victoria (%)",
    "tasa_abandono": "Tasa de abandono (%)",
    "elo": "ELO final",
}
VARS_KMEANS = ["ping_ms", "horas_semana", "tasa_victoria", "tasa_abandono"]
CABLEADAS = ("Fibra óptica", "Cable/DSL")
INALAMBRICAS = ("WiFi", "Datos móviles")
ORDEN_CONEXION = ["Fibra óptica", "Cable/DSL", "WiFi", "Datos móviles"]


# ---------------------------------------------------------------------------
# U1. Carga con DuckDB
# ---------------------------------------------------------------------------
def cargar_crudos(ruta: Path = RUTA_CSV) -> pd.DataFrame:
    """Lee el CSV exportado por el servidor tal como llegó (con sus problemas)."""
    con = duckdb.connect()
    df = con.execute(f"SELECT * FROM read_csv_auto('{ruta.as_posix()}', header=true)").df()
    con.close()
    return df


def perfil_calidad(df: pd.DataFrame) -> pd.DataFrame:
    """Resumen de calidad: tipo, nulos y duplicados por columna (consulta SQL)."""
    con = duckdb.connect()
    con.register("crudos", df)
    filas = []
    for col in df.columns:
        nulos, distintos = con.execute(
            f'SELECT count(*) - count("{col}"), count(DISTINCT "{col}") FROM crudos').fetchone()
        filas.append({"columna": col, "tipo": str(df[col].dtype), "nulos": int(nulos),
                      "% nulos": round(100 * nulos / len(df), 1), "valores distintos": int(distintos)})
    con.close()
    return pd.DataFrame(filas)


# ---------------------------------------------------------------------------
# U2. Estadística descriptiva y regla de Tukey
# ---------------------------------------------------------------------------
def descriptiva(df: pd.DataFrame, columnas=NUMERICAS) -> pd.DataFrame:
    filas = []
    for c in columnas:
        s = df[c].dropna()
        filas.append({"variable": ETIQUETAS[c], "n": len(s), "media": s.mean(), "mediana": s.median(),
                      "desv. estándar": s.std(ddof=1), "mínimo": s.min(), "máximo": s.max(),
                      "rango": s.max() - s.min()})
    return pd.DataFrame(filas).round(2)


@dataclass
class Tukey:
    q1: float
    q3: float
    iqr: float
    inferior: float
    superior: float
    n_atipicos: int


def tukey(serie: pd.Series) -> Tukey:
    s = serie.dropna()
    q1, q3 = s.quantile(0.25), s.quantile(0.75)
    iqr = q3 - q1
    inf, sup = q1 - 1.5 * iqr, q3 + 1.5 * iqr
    return Tukey(q1, q3, iqr, inf, sup, int(((s < inf) | (s > sup)).sum()))


def tabla_tukey(df: pd.DataFrame, columnas=NUMERICAS) -> pd.DataFrame:
    filas = []
    for c in columnas:
        t = tukey(df[c])
        filas.append({"variable": ETIQUETAS[c], "Q1": t.q1, "Q3": t.q3, "IQR": t.iqr,
                      "cerca inferior": t.inferior, "cerca superior": t.superior,
                      "atípicos": t.n_atipicos})
    return pd.DataFrame(filas).round(2)


def descriptiva_por_conexion(df: pd.DataFrame) -> pd.DataFrame:
    con = duckdb.connect()
    con.register("d", df)
    res = con.execute("""
        SELECT tipo_conexion AS conexion, count(*) AS jugadores,
               round(median(ping_ms), 1)        AS ping_mediano,
               round(avg(tasa_victoria), 1)     AS victoria_media,
               round(avg(tasa_abandono), 1)     AS abandono_medio,
               round(avg(elo), 0)               AS elo_medio
        FROM d GROUP BY tipo_conexion
    """).df()
    con.close()
    res["orden"] = res.conexion.map({c: i for i, c in enumerate(ORDEN_CONEXION)})
    return res.sort_values("orden").drop(columns="orden").reset_index(drop=True)


# ---------------------------------------------------------------------------
# U3. Preparación y limpieza
# ---------------------------------------------------------------------------
@dataclass
class Limpieza:
    datos: pd.DataFrame
    duplicados: int
    imputados_ping: int
    imputados_horas: int
    picos_ping: int
    topados_partidas: int
    limites_ping: tuple[float, float]
    limites_partidas: tuple[float, float]
    medianas_ping: dict = field(default_factory=dict)
    mediana_horas: float = 0.0


def limpiar(crudos: pd.DataFrame) -> Limpieza:
    """Duplicados -> picos de ping a faltante -> capping de partidas -> imputación por mediana -> z-score."""
    # 1) Duplicados exactos exportados dos veces por el servidor (conteo con DuckDB)
    con = duckdb.connect()
    con.register("crudos", crudos)
    distintos = con.execute("SELECT count(*) FROM (SELECT DISTINCT * FROM crudos)").fetchone()[0]
    con.close()
    duplicados = len(crudos) - distintos
    df = crudos.drop_duplicates().reset_index(drop=True)   # conserva el orden original

    # 2) Picos de ping (regla de Tukey): el registro captó un "lag spike" de un
    #    instante, no el ping típico del jugador. Topar a la cerca superior dejaría
    #    un valor igual de falso (210 ms), así que se marcan como faltantes y se
    #    imputan junto con los nulos.
    t_ping = tukey(df.ping_ms)
    lim_ping = (max(t_ping.inferior, 0.0), t_ping.superior)
    picos = (df.ping_ms > lim_ping[1]) | (df.ping_ms < lim_ping[0])
    topados_ping = int(picos.sum())
    df.loc[picos, "ping_ms"] = np.nan

    # 3) Capping (winsorización) de partidas con la cerca superior de Tukey: las
    #    cuentas con miles de partidas (posible bot de farmeo) sí jugaron mucho, el
    #    dato no es falso, pero su magnitud distorsiona medias y centroides.
    t_part = tukey(df.partidas)
    lim_part = (max(t_part.inferior, 0.0), t_part.superior)
    topados_part = int(((df.partidas > lim_part[1]) | (df.partidas < lim_part[0])).sum())
    df["partidas"] = df.partidas.clip(*lim_part)

    # Imputación por mediana: el ping depende de la conexión, así que se usa la
    # mediana de su propio tipo de conexión; las horas, con la mediana global
    # (la mediana no se mueve con los atípicos, la media sí).
    med_ping = df.groupby("tipo_conexion").ping_ms.median().to_dict()
    imp_ping = int(df.ping_ms.isna().sum())
    df["ping_imputado"] = df.ping_ms.isna()
    df["ping_ms"] = df.ping_ms.fillna(df.tipo_conexion.map(med_ping))
    med_horas = float(df.horas_semana.median())
    imp_horas = int(df.horas_semana.isna().sum())
    df["horas_imputadas"] = df.horas_semana.isna()
    df["horas_semana"] = df.horas_semana.fillna(med_horas)

    # 4) Variables derivadas para el análisis
    df["grupo_conexion"] = np.where(df.tipo_conexion.isin(CABLEADAS), "Cableada", "Inalámbrica")
    for c in VARS_KMEANS:
        df[f"z_{c}"] = (df[c] - df[c].mean()) / df[c].std(ddof=0)       # estandarización z-score
    df["exp_minmax"] = (df.partidas - df.partidas.min()) / (df.partidas.max() - df.partidas.min())

    return Limpieza(df, duplicados, imp_ping, imp_horas, topados_ping, topados_part,
                    lim_ping, lim_part, {k: round(v, 1) for k, v in med_ping.items()}, med_horas)


def antes_despues(crudos: pd.DataFrame, limpios: pd.DataFrame) -> pd.DataFrame:
    """Cómo cambia cada indicador por efecto de la limpieza."""
    def r(d):
        d = d.dropna(subset=["ping_ms", "tasa_victoria"])
        return stats.pearsonr(d.ping_ms, d.tasa_victoria)[0]

    filas = [
        ("Registros", len(crudos), len(limpios)),
        ("Ping medio (ms)", crudos.ping_ms.mean(), limpios.ping_ms.mean()),
        ("Desv. estándar del ping (ms)", crudos.ping_ms.std(), limpios.ping_ms.std()),
        ("Ping máximo (ms)", crudos.ping_ms.max(), limpios.ping_ms.max()),
        ("Partidas medias", crudos.partidas.mean(), limpios.partidas.mean()),
        ("Partidas máximas", crudos.partidas.max(), limpios.partidas.max()),
        ("Horas por semana (media)", crudos.horas_semana.mean(), limpios.horas_semana.mean()),
        ("r de Pearson ping vs victoria", r(crudos), r(limpios)),
    ]
    out = pd.DataFrame(filas, columns=["indicador", "datos crudos", "datos limpios"])
    out["cambio"] = out["datos limpios"] - out["datos crudos"]
    return out.round(3)


# ---------------------------------------------------------------------------
# U4. Análisis inferencial
# ---------------------------------------------------------------------------
@dataclass
class PruebaT:
    variable: str
    grupo_a: str
    grupo_b: str
    n_a: int
    n_b: int
    media_a: float
    media_b: float
    diferencia: float
    ic_inf: float
    ic_sup: float
    t: float
    gl: float
    p: float
    levene_p: float
    shapiro_a: float
    shapiro_b: float
    d_cohen: float


def prueba_t(df: pd.DataFrame, variable: str = "tasa_victoria", grupo: str = "grupo_conexion",
             a: str = "Cableada", b: str = "Inalámbrica", nivel: float = 0.95) -> PruebaT:
    """t de Student de Welch (varianzas distintas) con IC de la diferencia de medias."""
    xa, xb = df.loc[df[grupo] == a, variable].dropna(), df.loc[df[grupo] == b, variable].dropna()
    res = stats.ttest_ind(xa, xb, equal_var=False)
    va, vb = xa.var(ddof=1) / len(xa), xb.var(ddof=1) / len(xb)
    se = np.sqrt(va + vb)
    gl = (va + vb) ** 2 / (va ** 2 / (len(xa) - 1) + vb ** 2 / (len(xb) - 1))
    tc = stats.t.ppf(1 - (1 - nivel) / 2, gl)
    dif = xa.mean() - xb.mean()
    sp = np.sqrt(((len(xa) - 1) * xa.var() + (len(xb) - 1) * xb.var()) / (len(xa) + len(xb) - 2))
    return PruebaT(variable, a, b, len(xa), len(xb), xa.mean(), xb.mean(), dif,
                   dif - tc * se, dif + tc * se, float(res.statistic), float(gl), float(res.pvalue),
                   float(stats.levene(xa, xb).pvalue),
                   float(stats.shapiro(xa).pvalue), float(stats.shapiro(xb).pvalue), dif / sp)


@dataclass
class Regresion:
    x: str
    y: str
    n: int
    pendiente: float
    intercepto: float
    r: float
    r2: float
    p: float
    ic_pend: tuple[float, float]
    residuos: np.ndarray
    ajustados: np.ndarray
    shapiro_res: float
    r_parcial_horas: float


def regresion(df: pd.DataFrame, x: str = "ping_ms", y: str = "tasa_victoria") -> Regresion:
    d = df[list(dict.fromkeys([x, y, "horas_semana"]))].dropna()
    lr = stats.linregress(d[x], d[y])
    tc = stats.t.ppf(0.975, len(d) - 2)
    ajust = lr.intercept + lr.slope * d[x].to_numpy()
    resid = d[y].to_numpy() - ajust
    # Correlación parcial ping-victoria controlando horas de juego (posible confusor)
    if x == "horas_semana":
        r_parcial = float("nan")
    else:
        rx = d[x] - np.polyval(np.polyfit(d.horas_semana, d[x], 1), d.horas_semana)
        ry = d[y] - np.polyval(np.polyfit(d.horas_semana, d[y], 1), d.horas_semana)
        r_parcial = float(stats.pearsonr(rx, ry)[0])
    return Regresion(x, y, len(d), lr.slope, lr.intercept, lr.rvalue, lr.rvalue ** 2, lr.pvalue,
                     (lr.slope - tc * lr.stderr, lr.slope + tc * lr.stderr), resid, ajust,
                     float(stats.shapiro(resid).pvalue), r_parcial)


# ---------------------------------------------------------------------------
# U5. K-means con selección de k por coeficiente de silueta
# ---------------------------------------------------------------------------
def siluetas(df: pd.DataFrame, ks=range(2, 9)) -> pd.DataFrame:
    X = df[[f"z_{c}" for c in VARS_KMEANS]].to_numpy()
    filas = []
    for k in ks:
        km = KMeans(n_clusters=k, n_init=20, random_state=SEMILLA_KMEANS).fit(X)
        filas.append({"k": k, "silueta": silhouette_score(X, km.labels_), "inercia": km.inertia_})
    return pd.DataFrame(filas)


NOMBRES = {
    "lag": ("Frenados por el lag", "Ping alto, pierden más y abandonan más partidas."),
    "grinder": ("Maratonistas", "Juegan muchísimas horas con ping medio; ganan alrededor del 50 %."),
    "competitivo": ("Competitivos con buena conexión", "Ping bajo, ganan más y casi no abandonan."),
    "casual": ("Casuales de fin de semana", "Pocas horas a la semana y desempeño medio-bajo."),
}
ACCIONES = {
    "lag": "Prioridad en la sala cableada del club y guía para pasar de WiFi a Ethernet; "
           "emparejarlos por región para bajar el ping.",
    "grinder": "Retos semanales y ranking de actividad; vigilar el desgaste con pausas y torneos cortos.",
    "competitivo": "Invitarlos al equipo representativo del club y a dar sesiones de mentoría.",
    "casual": "Torneos relámpago de fin de semana y formato sin pérdida de ELO para que sigan jugando.",
}


def kmeans(df: pd.DataFrame, k: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Ajusta K-means y nombra cada segmento según su centroide (en unidades originales)."""
    X = df[[f"z_{c}" for c in VARS_KMEANS]].to_numpy()
    km = KMeans(n_clusters=k, n_init=20, random_state=SEMILLA_KMEANS).fit(X)
    out = df.copy()
    out["cluster"] = km.labels_
    cent = out.groupby("cluster")[VARS_KMEANS + ["elo", "partidas"]].mean()
    cent["jugadores"] = out.cluster.value_counts().sort_index()
    cent["% cableada"] = out.groupby("cluster").grupo_conexion.apply(lambda s: 100 * (s == "Cableada").mean())

    # Asignación de nombres: el de mayor ping = lag, mayores horas = maratonistas,
    # mayor victoria entre los restantes = competitivos, el resto = casuales.
    claves: dict[int, str] = {}
    restantes = list(cent.index)
    for clave, col, asc in [("lag", "ping_ms", False), ("grinder", "horas_semana", False),
                            ("competitivo", "tasa_victoria", False), ("casual", "horas_semana", True)]:
        if not restantes:
            break
        idx = cent.loc[restantes, col].sort_values(ascending=asc).index[0]
        claves[idx] = clave
        restantes.remove(idx)
    for j, idx in enumerate(restantes):           # si k > 4, segmentos adicionales
        claves[idx] = f"extra{j + 1}"
    cent["clave"] = cent.index.map(claves)
    cent["segmento"] = cent.clave.map(lambda c: NOMBRES.get(c, (f"Segmento mixto {c[-1]}", ""))[0])
    cent["descripción"] = cent.clave.map(lambda c: NOMBRES.get(c, ("", "Perfil intermedio."))[1])
    cent["acción propuesta"] = cent.clave.map(lambda c: ACCIONES.get(c, "Analizar con más datos antes de actuar."))
    out["segmento"] = out.cluster.map(cent.segmento)
    out["clave"] = out.cluster.map(cent.clave)
    return out, cent.reset_index()


# ---------------------------------------------------------------------------
# Ejecución desde terminal
# ---------------------------------------------------------------------------
def _titulo(txt: str) -> None:
    print("\n" + "=" * 78 + f"\n{txt}\n" + "=" * 78)


def main() -> None:
    pd.set_option("display.width", 160, "display.max_columns", 20)
    crudos = cargar_crudos()
    _titulo(f"U1. Datos crudos: {len(crudos)} registros, DuckDB {duckdb.__version__}")
    print(perfil_calidad(crudos).to_string(index=False))

    _titulo("U2. Estadística descriptiva (datos crudos)")
    print(descriptiva(crudos).to_string(index=False))
    print("\nRegla de Tukey (datos crudos)")
    print(tabla_tukey(crudos).to_string(index=False))

    lim = limpiar(crudos)
    df = lim.datos
    _titulo("U3. Limpieza")
    print(f"Duplicados eliminados: {lim.duplicados}")
    print(f"Ping imputado con mediana por conexión: {lim.imputados_ping}  {lim.medianas_ping}")
    print(f"Horas imputadas con mediana global ({lim.mediana_horas}): {lim.imputados_horas}")
    print(f"Picos de ping fuera de {tuple(round(float(v), 1) for v in lim.limites_ping)} pasados a faltante: {lim.picos_ping}")
    print(f"Partidas topadas a {tuple(round(float(v), 1) for v in lim.limites_partidas)}: {lim.topados_partidas}")
    print(antes_despues(crudos, df).to_string(index=False))
    print("\nDescriptiva por conexión (datos limpios)")
    print(descriptiva_por_conexion(df).to_string(index=False))

    _titulo("U4. Prueba t de Welch: tasa de victoria, cableada vs inalámbrica")
    t = prueba_t(df)
    for k, v in t.__dict__.items():
        print(f"  {k:12s} {v:.4f}" if isinstance(v, float) else f"  {k:12s} {v}")
    _titulo("U4. Regresión lineal simple: tasa de victoria ~ ping")
    rg = regresion(df)
    print(f"  victoria = {rg.intercepto:.3f} + ({rg.pendiente:.4f}) * ping")
    print(f"  r = {rg.r:.4f}  R2 = {rg.r2:.4f}  p = {rg.p:.3e}  IC95 pendiente = "
          f"({rg.ic_pend[0]:.4f}, {rg.ic_pend[1]:.4f})")
    print(f"  Shapiro residuos p = {rg.shapiro_res:.4f}  r parcial (controlando horas) = {rg.r_parcial_horas:.4f}")

    _titulo("U5. K-means: coeficiente de silueta")
    sil = siluetas(df)
    print(sil.round(4).to_string(index=False))
    k = int(sil.loc[sil.silueta.idxmax(), "k"])
    _, cent = kmeans(df, k)
    print(f"\nk elegido = {k}")
    print(cent.drop(columns=["descripción", "acción propuesta"]).round(2).to_string(index=False))


if __name__ == "__main__":
    main()
