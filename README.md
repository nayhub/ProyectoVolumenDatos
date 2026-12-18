# Análisis en streaming de viajes de taxi en Nueva York

Proyecto semestral (Tópicos en Manejo de Grandes Volúmenes de Datos) para detectar **rutas origen–destino frecuentes (heavy hitters)** en un flujo de viajes de taxi NYC (TLC), usando sketches con memoria acotada, y explorar **patrones de movilidad** con clustering.

**Integrantes:** Matías Barriga, Antonia Guajardo, Gabriela Muñoz.  
**Repo:** https://github.com/nayhub/ProyectoVolumenDatos

## Estructura

- `tight_sketch.py` — Tight-Sketch (Li & Patras, 2025): bucket `(k,c,a)`, decaimiento probabilístico.
- `count_min_sketch.py` — Count-Min Sketch (baseline).
- `cms_cu.py` — Count-Min Sketch con Conservative Update.
- `count_sketch.py` — CountSketch (mediana, estimador insesgado).
- `tower_sketch.py` — Tower Sketch (contadores de distinto tamaño por fila).
- `data_utils.py` — carga de rutas (Parquet/CSV), nombres de zonas y métricas (Precision/Recall/F1/ARE).
- `compare.py` / `compare_cu.py` / `compare_tower.py` / `compare_cs.py` — comparaciones puntuales.
- `compare_all.py` — comparación unificada de todos los sketches (mismo criterio de consulta).
- `run_experiments.py` — barrido de `buckets/phi/seed` que exporta CSV para tablas/gráficas del informe.
- `plot_results.py` — genera figuras PNG desde el CSV del barrido.
- `memory_compare.py` — memoria teórica vs. real en Python y tiempo de construcción.
- `kmeans_mobility.py` — **Capa 2**: K-Means sobre rutas agregadas (distancia, duración, tarifa, hora, % noche) + PCA.
- `integrate_layers.py` — **integración Capa 1 + Capa 2**: etiqueta clusters con heavy hitters detectados/reales.
- `run_sketch.py` — ejecución simple de Tight-Sketch.
- `make_sample_data.py` — genera una muestra CSV desde el Parquet real.
- `taxi_zone_lookup.csv` — diccionario de zonas TLC.
- `sample_trips.csv` — dataset de prueba pequeño (incluido) para ejecutar sin descargar el Parquet.
- `resultados*.txt`, `memoria.txt` — resultados de corridas previas.

## Requisitos

- Python 3.10+
- Dependencias:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Datos

- Dataset real: **NYC TLC Yellow Taxi Trip Records** (mensual, Parquet). Descarga desde https://www.nyc.gov/site/tlc/about/tlc-trip-record-data.page  
  Ejemplo usado en los experimentos: `yellow_tripdata_2026-09.parquet` (colóquelo en la raíz del proyecto).
- Dataset de prueba incluido: `sample_trips.csv` (pequeño, mismas columnas mínimas) para verificar que todo corre.

Para generar una muestra desde el Parquet real:
```bash
python make_sample_data.py --parquet yellow_tripdata_2026-09.parquet --out sample_trips.csv --n 50000
```

## Ejecución

### 1) Capa 1 — Heavy hitters (sketches)

Comparación unificada (recomendada; funciona con CSV o Parquet):
```bash
# con el dataset de prueba incluido
python compare_all.py --csv sample_trips.csv --phi 0.05

# con el dataset real TLC
python compare_all.py --parquet yellow_tripdata_2026-09.parquet --rows 3 --buckets 512 --phi 0.0005
```

Comparaciones individuales:
```bash
python compare.py          # Tight-Sketch vs CMS
python compare_cu.py       # Tight-Sketch vs CMS-CU
python compare_tower.py    # Tight-Sketch vs TowerSketch
python run_sketch.py       # solo Tight-Sketch
```

Comparación de memoria (teórica vs real en Python):
```bash
python memory_compare.py
```

> Nota: `compare.py/compare_cu.py/compare_tower.py` usan por defecto `yellow_tripdata_2026-09.parquet` y la configuración `ROWS=3, BUCKETS_PER_ROW=512, PHI=0.0005, SEED=42` (ajustables en el código). `compare_all.py`, `run_sketch.py` y `memory_compare.py` ya exponen `--input`/parámetros por CLI.

### 2) Capa 2 — Patrones de movilidad (K-Means)

Agrupa rutas (unidad = par origen–destino) por distancia, duración, tarifa, monto, hora promedio y % nocturno; estandariza, aplica PCA y K-Means (selección de *k* por silhouette):

```bash
# con el dataset de prueba
python kmeans_mobility.py --input sample_trips.csv --min-trips 1 --k 3

# con el dataset real
python kmeans_mobility.py --input yellow_tripdata_2026-09.parquet --min-trips 30
```

Salidas: `clusters_rutas.csv` (ruta + features + cluster + PCA) y `clusters_resumen.csv` (resumen por cluster).

### 3) Integración Capa 1 + Capa 2

Junta la detección de rutas frecuentes con el clustering: cada ruta del clustering queda etiquetada como heavy hitter real/detectado y con su estimación del sketch.

```bash
python integrate_layers.py --input yellow_tripdata_2026-09.parquet --min-trips 30 --phi 0.0005
```

Salidas: `clusters_integrado.csv` y `clusters_integrado_resumen.csv`.

### 4) Barrido experimental (tablas/gráficas del informe)

```bash
python run_experiments.py --input yellow_tripdata_2026-09.parquet \
  --buckets 128,256,512 --phis 0.0005,0.001 --seeds 42,43,44 \
  --out experimentos_resultados.csv
```

El CSV resultante incluye `f1`, `recall`, `precision`, `are`, `time_sec`, `buckets`, `phi` y `seed` por algoritmo; sirve para graficar calidad/tiempo vs memoria y variabilidad entre semillas.

Para generar las figuras automáticamente:
```bash
python plot_results.py --csv experimentos_resultados.csv --out-dir figuras
```
Genera: `f1_vs_buckets.png`, `are_vs_buckets.png`, `time_sec_vs_buckets.png`, `f1_boxplot.png`, `are_boxplot.png` y `f1_por_phi.png`.

## Métricas

- **Precision / Recall / F1** sobre el conjunto de heavy hitters reales (ground truth exacto con `Counter`) con umbral `phi * N`.
- **ARE** (Average Relative Error) sobre heavy hitters reales.
- **Tiempo** de actualización/construcción; **memoria** teórica (bits por contador/celda) y real (`sys.getsizeof` profundo).

## Notas metodológicas

- La “verdad” (heavy hitters reales) se calcula de forma exacta offline para validar; el sketch opera en una pasada sobre el stream ordenado por tiempo de recojo.
- Los sketches tipo CMS/CountSketch mantienen un conjunto acotado de candidatos y **reconsultan** la estimación al momento de `query()` para reducir falsos positivos por sobreestimación.
- CountSketch usa mediana de estimadores con signo (puede subestimar); CMS/CMS-CU/Tower no subestiman; Tight-Sketch no sobreestima (según su diseño).
- Limitaciones: evaluación sobre 1 mes (sept. 2026) de taxis amarillos, ruta definida por zona TLC (no coordenadas), implementación en Python (sobrecosto de objetos respecto a memoria teórica).

## Resultados obtenidos (dataset real)

Se ejecutaron los experimentos sobre `yellow_tripdata_2026-09.parquet` (NYC TLC, taxis amarillos, septiembre 2026). El archivo Parquet no se incluye en el repositorio por su tamaño.

Comparación principal (`compare_all.py`, grilla 3x512, `phi=0.0005`):
- Viajes procesados: 3.876.044
- Rutas distintas: 36.010
- Heavy hitters reales: 457

Resultados (F1 / Precisión / Recall / ARE / Tiempo):
- Tight-Sketch: 0.9158 / 1.0000 / 0.8446 / 0.0843 / 20.4 s
- CMS-CU: 0.3382 / 0.2194 / 0.7374 / 0.2370 / 240.0 s
- TowerSketch: 0.2750 / 0.1784 / 0.5996 / 0.2252 / 282.0 s
- Count-Min: 0.2097 / 0.1361 / 0.4573 / 1.5887 / 291.6 s
- CountSketch: 0.1786 / 0.1159 / 0.3895 / 0.5303 / 382.4 s

Comparación de memoria (`memory_compare.py`, mismo dataset): la solución exacta ocupó 3.781.020 B reales en Python (288.080 B teóricos), mientras que los sketches se mantuvieron entre 333.787 B y 375.301 B reales (18.432 B teóricos). Se compararon Exacta, Tight-Sketch, CMS, CMS-CU, CountSketch y TowerSketch.

Barrido experimental (`run_experiments.py`): se generó `experimentos_resultados.csv` con 90 filas (buckets 128/256/512, phi 0.0005/0.001, semillas 42/43/44, 5 algoritmos). Las figuras se generaron en `figuras/` con `plot_results.py` (`f1_vs_buckets.png`, `are_vs_buckets.png`, `time_sec_vs_buckets.png`, `f1_boxplot.png`, `are_boxplot.png`, `f1_por_phi.png`).

Integración Capa 1 + Capa 2 (`integrate_layers.py`, `min_trips=30`, `phi=0.0005`): 7.967 rutas analizadas para clustering; K-Means seleccionó `k=2` (silhouette 0.3095). De los 457 heavy hitters reales, 434 quedaron en el clúster 0 (rutas urbanas cortas/frecuentes) y 23 en el clúster 1 (rutas más largas/costosas, incluyendo traslados asociados a aeropuertos). Salidas: `clusters_integrado.csv` y `clusters_integrado_resumen.csv`.

## Referencias

- Li, W., & Patras, P. (2025). *Tight-Sketch: Efficient Sketching for Heavy Item-Oriented Data Stream Mining With Memory Constraints*. IEEE Trans. on Computers.
- Cormode, G., & Muthukrishnan, S. (2005). *An improved data stream summary: the count-min sketch...*
- Charikar, M., Chen, K., & Farach-Colton, M. (2002). *Finding frequent items in data streams* (CountSketch).
- NYC TLC Trip Record Data: https://www.nyc.gov/site/tlc/about/tlc-trip-record-data.page
