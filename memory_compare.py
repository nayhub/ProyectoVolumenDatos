from collections import Counter
import random
import sys
import time

from cms_cu import CountMinSketchCU
from count_min_sketch import CountMinSketch
from count_sketch import CountSketch
from tight_sketch import TightSketch
from tower_sketch import TowerSketch


PARQUET_PATH = "yellow_tripdata_2026-09.parquet"
ROWS = 3
BUCKETS_PER_ROW = 512
M_THRESHOLD = 10
SEED = 42
TOWER_ROW_BITS = (8, 16, 32)

# Supuestos para la memoria TEÓRICA (en bits).
KEY_BITS = 32       # ruta = 2 zonas de 16 bits
COUNTER_BITS = 32
SLOTS = ROWS * BUCKETS_PER_ROW


# ---------------------------------------------------------------------------
# Memoria REAL en Python: tamaño profundo de un objeto (sin contar dos veces
# el mismo objeto). Incluye cabeceras de objetos, punteros, tuplas de las
# claves, etc. No incluye el intérprete ni el resto del programa.
# ---------------------------------------------------------------------------
def deep_sizeof(obj, seen: set | None = None) -> int:
    if seen is None:
        seen = set()
    oid = id(obj)
    if oid in seen:
        return 0
    seen.add(oid)

    size = sys.getsizeof(obj)
    if isinstance(obj, dict):
        size += sum(deep_sizeof(k, seen) + deep_sizeof(v, seen) for k, v in obj.items())
    elif isinstance(obj, (list, tuple, set, frozenset)):
        size += sum(deep_sizeof(i, seen) for i in obj)
    elif hasattr(obj, "__dict__"):
        size += deep_sizeof(vars(obj), seen)
    return size


# ---------------------------------------------------------------------------
# Memoria TEÓRICA (bytes): lo que ocuparía una implementación compacta.
# ---------------------------------------------------------------------------
def theoretical_bytes(name: str, sketch, distinct: int) -> int:
    tracked_bytes = SLOTS * (KEY_BITS + COUNTER_BITS) // 8  # clave + estimación
    if name == "Exacta":
        return distinct * (KEY_BITS + COUNTER_BITS) // 8
    if name == "Tight-Sketch":
        return SLOTS * (KEY_BITS + 2 * COUNTER_BITS) // 8   # k + c + a
    if name == "Tower Sketch":
        return sketch.memory_bits() // 8 + tracked_bytes
    # CMS, CMS-CU y CountSketch (misma forma: grilla + candidatos tracked)
    return ROWS * BUCKETS_PER_ROW * COUNTER_BITS // 8 + tracked_bytes


def measure_all(routes: list) -> list[dict]:
    """Construye la solución exacta y los 4 sketches; mide memoria y tiempo."""
    random.seed(SEED)
    results = []

    # Solución exacta: un diccionario ruta -> conteo.
    t0 = time.perf_counter()
    exact = Counter(routes)
    exact_time = time.perf_counter() - t0
    distinct = len(exact)
    results.append(
        dict(name="Exacta", theo=theoretical_bytes("Exacta", exact, distinct),
             real=deep_sizeof(exact), time=exact_time)
    )

    builders = [
        ("Tight-Sketch", lambda: TightSketch(ROWS, BUCKETS_PER_ROW, M_THRESHOLD, SEED)),
        ("CMS", lambda: CountMinSketch(ROWS, BUCKETS_PER_ROW, SEED)),
        ("CMS-CU", lambda: CountMinSketchCU(ROWS, BUCKETS_PER_ROW, SEED, max_tracked=SLOTS)),
        ("CountSketch", lambda: CountSketch(ROWS, BUCKETS_PER_ROW, SEED)),
        ("Tower Sketch", lambda: TowerSketch(BUCKETS_PER_ROW, TOWER_ROW_BITS,
                                             base_bits=COUNTER_BITS, seed=SEED,
                                             max_tracked=SLOTS)),
    ]
    for name, build in builders:
        sk = build()
        t0 = time.perf_counter()
        for r in routes:
            sk.update(r)
        elapsed = time.perf_counter() - t0
        results.append(
            dict(name=name, theo=theoretical_bytes(name, sk, distinct),
                 real=deep_sizeof(sk), time=elapsed)
        )
    return results


def print_report(n: int, distinct: int, max_pu: int, max_do: int, results: list[dict]) -> None:
    print(f"Viajes (n): {n} | Rutas distintas (d): {distinct}\n")

    header = f"{'Algoritmo':<14} {'Teórica (B)':>12} {'Real Python (B)':>16} {'vs Exacta':>10} {'Tiempo':>9}"
    print(header)
    print("-" * len(header))
    exact_real = results[0]["real"]
    for r in results:
        ratio = r["real"] / exact_real
        print(f"{r['name']:<14} {r['theo']:>12,} {r['real']:>16,} {ratio:>9.2f}x {r['time']:>8.1f}s")

    dense_bytes = (max_pu + 1) * (max_do + 1) * COUNTER_BITS // 8
    print(
        f"\nReferencia: una matriz densa exacta {max_pu + 1} x {max_do + 1} de contadores "
        f"de {COUNTER_BITS} bits ocuparía {dense_bytes:,} B (acceso O(1))."
    )
    print("'vs Exacta' compara la memoria real en Python contra el Counter exacto.")


def main() -> None:
    import argparse
    from data_utils import load_routes  # import aquí para poder reutilizar measure_all

    parser = argparse.ArgumentParser(description="Comparación de memoria (teórica vs real Python).")
    parser.add_argument("--input", default=None, help="Parquet o CSV (default: PARQUET_PATH)")
    args = parser.parse_args()

    routes = load_routes(args.input or PARQUET_PATH)
    results = measure_all(routes)
    distinct = len(set(routes))
    max_pu = max(r[0] for r in routes)
    max_do = max(r[1] for r in routes)
    print_report(len(routes), distinct, max_pu, max_do, results)


if __name__ == "__main__":
    main()
