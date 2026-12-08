# ¿El lag nos está costando jugadores?

Práctica final (Unidad 6) · Análisis y Exploración de Datos (INC-2505).
TecNM, Instituto Tecnológico de Cuautla · Ingeniería en Sistemas Computacionales, 7.º semestre.

Dashboard en Streamlit que analiza la liga clasificatoria en línea del Club de e-sports
(juego de peleas 1 vs 1): si la latencia por el tipo de conexión afecta las victorias y los
abandonos, y qué hacer con cada perfil de jugador.

| Unidad | Qué hay en el dashboard |
|---|---|
| U1 | Situación, pregunta de decisión, diccionario de datos, perfil de calidad y protocolo ético |
| U2 | Media, mediana, desviación estándar y rango; histograma, diagrama de caja y regla de Tukey |
| U3 | Duplicados, imputación por mediana, capping (winsorización), z-score y min-max; antes y después |
| U4 | Prueba t de Welch con IC 95 %; regresión lineal simple con r de Pearson; supuestos y limitaciones |
| U5 | K-means con k elegido por coeficiente de silueta; segmentos nombrados con una acción por segmento |
| U6 | KPI, filtros interactivos, narrativa de datos y recomendación a la mesa directiva |

## Archivos

| Archivo | Contenido |
|---|---|
| `app.py` | Interfaz de Streamlit (6 pestañas, filtros en la barra lateral) |
| `analisis.py` | Motor analítico con DuckDB, SciPy y scikit-learn. Ejecutable: `python analisis.py` |
| `graficas.py` | Gráficas interactivas con Plotly |
| `generar_datos.py` | Genera el dataset simulado en DuckDB con semilla fija |
| `datos/liga_ranked_temporada.csv` | Dataset (488 registros crudos con problemas de calidad diseñados) |

## Ejecución local

```bash
python -m venv .venv
.venv\Scripts\activate          # Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
python analisis.py              # resultados en consola
streamlit run app.py            # http://localhost:8501
```
