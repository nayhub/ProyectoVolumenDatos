from collections import Counter
import random
import time

from data_utils import evaluate, load_routes, load_zone_names
from tight_sketch import TightSketch
from tower_sketch import TowerSketch


PARQUET_PATH = "yellow_tripdata_2026-09.parquet"
ZONES_CSV_PATH = "taxi_zone_lookup.csv"
ROWS = 3
BUCKETS_PER_ROW = 512
M_THRESHOLD = 10
PHI = 0.0005
SEED = 42

# --- Contabilidad de memoria (teórica, en bits/bytes) ------------------------
# Supuestos: clave de ruta = 32 bits (dos zonas de 16 bits), contador = 32 bits.
KEY_BITS = 32
COUNTER_BITS = 32
SLOTS = ROWS * BUCKETS_PER_ROW
# Tight-Sketch: cada bucket guarda clave + c + a.
TIGHT_BYTES = SLOTS * (KEY_BITS + 2 * COUNTER_BITS) // 8
# Sketches tipo CMS: la clave NO está en la grilla; se guarda aparte en `tracked`
# (clave + estimación), con el mismo número de entradas que buckets de Tight.
TRACKED_BYTES = SLOTS * (KEY_BITS + COUNTER_BITS) // 8

# Tower Sketch: tamaño de contador por fila (de abajo hacia arriba).
# Cada fila usa la memoria de BUCKETS_PER_ROW contadores de 32 bits,
# por lo que los anchos resultan 2048 / 1024 / 512.
TOWER_ROW_BITS = (8, 16, 32)


def main() -> None:
    random.seed(SEED)

    routes = load_routes(PARQUET_PATH)
    total_trips = len(routes)

    exact_counts = Counter(routes)
    threshold = PHI * total_trips
    true_heavy = {route for route, cnt in exact_counts.items() if cnt >= threshold}

    t0 = time.perf_counter()
    ts = TightSketch(rows=ROWS, buckets_per_row=BUCKETS_PER_ROW, m_threshold=M_THRESHOLD, seed=SEED)
    for route in routes:
        ts.update(route)
    ts_time = time.perf_counter() - t0
    ts_pred = {route for route, _, _ in ts.query(threshold)}
    ts_metrics = evaluate(ts_pred, true_heavy, exact_counts, ts.estimate)

    t0 = time.perf_counter()
    tw = TowerSketch(
        buckets_per_row=BUCKETS_PER_ROW,
        row_bits=TOWER_ROW_BITS,
        base_bits=COUNTER_BITS,
        seed=SEED,
        # Mismo número de claves candidatas que Tight-Sketch (1 clave por bucket).
        max_tracked=ROWS * BUCKETS_PER_ROW,
    )
    for route in routes:
        tw.update(route)
    tw_time = time.perf_counter() - t0
    tw_pred = {route for route, _ in tw.query(threshold)}
    tw_metrics = evaluate(tw_pred, true_heavy, exact_counts, tw.estimate)

    print(f"Viajes procesados: {total_trips} | Rutas distintas: {len(exact_counts)}")
    print(f"Umbral (c > {threshold:.1f}) | Rutas frecuentes reales: {len(true_heavy)}")
    print(f"Grilla Tight: {ROWS} x {BUCKETS_PER_ROW} ({ROWS * BUCKETS_PER_ROW} buckets)")
    print(f"Torre: contadores de {TOWER_ROW_BITS} bits, anchos {tw.widths}")
    print(
        f"Memoria teórica: Tight {TIGHT_BYTES} B | Tower {tw.memory_bits() // 8} B (contadores) "
        f"+ {TRACKED_BYTES} B (claves candidatas) = {tw.memory_bits() // 8 + TRACKED_BYTES} B\n"
    )

    header = (
        f"{'Algoritmo':<18} {'Detect':>7} {'TP':>5} {'FP':>5} {'FN':>5} "
        f"{'Prec':>8} {'Recall':>8} {'F1':>8} {'ARE':>8} {'Tiempo':>8}"
    )
    print(header)
    print("-" * len(header))
    for name, m, elapsed in [
        ("Tight-Sketch", ts_metrics, ts_time),
        ("Tower Sketch", tw_metrics, tw_time),
    ]:
        print(
            f"{name:<18} {m['detected']:>7} {m['tp']:>5} {m['fp']:>5} {m['fn']:>5} "
            f"{m['precision']:>8.4f} {m['recall']:>8.4f} {m['f1']:>8.4f} {m['are']:>8.4f} {elapsed:>7.1f}s"
        )

    zone_names = load_zone_names(ZONES_CSV_PATH)

    def fmt_route(route: tuple[int, int]) -> str:
        pu, do = route
        return f"{zone_names.get(pu, f'ID {pu}')} [{pu}] -> {zone_names.get(do, f'ID {do}')} [{do}]"

    print("\nComparación de conteos en Top 10 rutas reales:")
    for route, real_cnt in exact_counts.most_common(10):
        print(
            f"  {fmt_route(route)}: "
            f"Real={real_cnt} | Tight={ts.estimate(route)} | Tower={tw.estimate(route)}"
        )


if __name__ == "__main__":
    main()
