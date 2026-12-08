"""
Generador del dataset de la liga (se ejecuta una sola vez).

    python generar_datos.py

Crea datos/liga_ranked_temporada.csv con DuckDB y una semilla fija. El CSV
generado se versiona en el repositorio para que la app, el informe y la
consola muestren exactamente los mismos números en cualquier versión de DuckDB.

Situación: el Club de e-sports organiza una liga clasificatoria en línea de un
juego de peleas 1 vs 1. Al cierre de la temporada exporta la telemetría del
servidor (ping, partidas, victorias, abandonos) y la encuesta de horas de juego.
Los datos son SIMULADOS con intención: se diseñaron cuatro perfiles de jugador
latentes y problemas de calidad reales de este tipo de registros.
"""
from pathlib import Path

import duckdb

SEMILLA = 0.26
N_JUGADORES = 480
SALIDA = Path(__file__).parent / "datos" / "liga_ranked_temporada.csv"

# Normal estándar con Box-Muller: sqrt(-2 ln U1) * cos(2 pi U2)
Z = "(sqrt(-2 * ln(random())) * cos(2 * pi() * random()))"

SQL = f"""
CREATE OR REPLACE TABLE liga AS
WITH perfiles AS MATERIALIZED (
    SELECT i,
           random() AS u_perfil, random() AS u_con, random() AS u_plat,
           {Z} AS z1, {Z} AS z2, {Z} AS z3, {Z} AS z4, {Z} AS z5, {Z} AS z6,
           random() AS u_na_ping, random() AS u_pico, random() AS u_na_horas,
           random() AS u_bot, random() AS u_pico_val
    FROM range(1, {N_JUGADORES} + 1) t(i)
),
tipo AS MATERIALIZED (
    SELECT *,
        CASE WHEN u_perfil < 0.25 THEN 'competitivo'
             WHEN u_perfil < 0.60 THEN 'casual'
             WHEN u_perfil < 0.82 THEN 'lag'
             ELSE 'grinder' END AS perfil_latente
    FROM perfiles
),
conexion AS MATERIALIZED (
    SELECT *,
        CASE perfil_latente
          WHEN 'competitivo' THEN CASE WHEN u_con < .60 THEN 'Fibra óptica' WHEN u_con < .90 THEN 'Cable/DSL' ELSE 'WiFi' END
          WHEN 'casual'      THEN CASE WHEN u_con < .25 THEN 'Fibra óptica' WHEN u_con < .55 THEN 'Cable/DSL' WHEN u_con < .90 THEN 'WiFi' ELSE 'Datos móviles' END
          WHEN 'lag'         THEN CASE WHEN u_con < .05 THEN 'Fibra óptica' WHEN u_con < .15 THEN 'Cable/DSL' WHEN u_con < .60 THEN 'WiFi' ELSE 'Datos móviles' END
          ELSE                    CASE WHEN u_con < .40 THEN 'Fibra óptica' WHEN u_con < .75 THEN 'Cable/DSL' ELSE 'WiFi' END
        END AS tipo_conexion,
        CASE WHEN u_plat < 0.70 THEN 'PC' ELSE 'Consola' END AS plataforma
    FROM tipo
),
metricas AS MATERIALIZED (
    SELECT *,
        -- ping base por conexión, ruido log-normal y penalización del perfil con lag
        (CASE tipo_conexion WHEN 'Fibra óptica' THEN 28 WHEN 'Cable/DSL' THEN 45
                            WHEN 'WiFi' THEN 75 ELSE 115 END) * exp(0.22 * z1)
          + CASE WHEN perfil_latente = 'lag' THEN 45 ELSE 0 END AS ping_real,
        greatest(0.5, CASE perfil_latente WHEN 'competitivo' THEN 14 + 3.0 * z2
                                          WHEN 'casual'      THEN 4  + 1.5 * z2
                                          WHEN 'lag'         THEN 8  + 2.5 * z2
                                          ELSE                    25 + 4.0 * z2 END) AS horas_real
    FROM conexion
),
resultados AS MATERIALIZED (
    SELECT *,
        greatest(5, least(95,
            CASE perfil_latente WHEN 'competitivo' THEN 63 WHEN 'casual' THEN 46
                                WHEN 'lag' THEN 41 ELSE 53 END
            - 0.07 * (ping_real - 50) + 4.5 * z3)) AS victoria_real,
        greatest(0, CASE perfil_latente WHEN 'competitivo' THEN 1.5 WHEN 'casual' THEN 4.5
                                        WHEN 'lag' THEN 10 ELSE 3.5 END
            + 0.03 * ping_real + 1.4 * z4) AS abandono_real,
        greatest(10, round(horas_real * 30 * (1 + 0.15 * z5))) AS partidas_real
    FROM metricas
)
SELECT
    upper(left(sha256('itc-esports-2026#' || i::VARCHAR), 10)) AS jugador_id,
    plataforma,
    tipo_conexion,
    -- Problemas de calidad diseñados: 7 % sin ping (falla de telemetría)
    -- y 3 % con picos de 450-999 ms (el registro captó un lag spike, no el ping típico)
    CASE WHEN u_na_ping < 0.07 THEN NULL
         WHEN u_pico < 0.03   THEN round(450 + 549 * u_pico_val)
         ELSE round(ping_real) END                              AS ping_ms,
    -- 6 % no respondió la encuesta de horas
    CASE WHEN u_na_horas < 0.06 THEN NULL ELSE round(horas_real, 1) END AS horas_semana,
    -- 2 % de cuentas con partidas infladas (posible bot de farmeo)
    CASE WHEN u_bot < 0.02 THEN partidas_real * 9 ELSE partidas_real END AS partidas,
    round(victoria_real, 1)                                     AS tasa_victoria,
    round(abandono_real, 1)                                     AS tasa_abandono,
    round(800 + 15 * (victoria_real - 30) + 4 * sqrt(partidas_real) + 40 * z6) AS elo
FROM resultados
ORDER BY i;
"""


def main() -> None:
    con = duckdb.connect()
    con.execute(f"SELECT setseed({SEMILLA})")
    con.execute(SQL)
    # 8 registros duplicados: el bot del servidor exportó dos veces algunas filas
    con.execute("INSERT INTO liga SELECT * FROM liga USING SAMPLE 8 ROWS (reservoir, 7)")
    SALIDA.parent.mkdir(exist_ok=True)
    con.execute(f"COPY (SELECT * FROM liga) TO '{SALIDA.as_posix()}' (HEADER, DELIMITER ',')")
    print(con.execute("SELECT count(*), count(ping_ms), count(horas_semana) FROM liga").fetchall())


if __name__ == "__main__":
    main()
