"""Comparación justa de sketches para heavy hitters (rutas TLC).

Compara: Tight-Sketch, Count-Min Sketch, CMS-CU, CountSketch y TowerSketch
con el mismo presupuesto de memoria (misma grilla/filas*buckets) y el mismo
criterio de consulta (reconsulta de estimación sobre candidatos).

Uso:
  python compare_all.py --input yellow_tripdata_2026-09.parquet
  python compare_all.py --input sample_trips.csv   # dataset de prueba
"""
from __future__ import annotations

import argparse
import random
import time
from collections import Counter

from cms_cu import CountMinSketchCU
from count_min_sketch import CountMinSketch
from count_sketch import CountSketch
from data_utils import evaluate, load_routes, load_zone_names
from tight_sketch import TightSketch
from tower_sketch import TowerSketch


def build_sketches(rows: int, buckets: int, seed: int, m_threshold: int):
    slots = rows * buckets
    return [
        ("Tight-Sketch", lambda: TightSketch(rows=rows, buckets_per_row=buckets, m_threshold=m_threshold, seed=seed)),
        ("Count-Min", lambda: CountMinSketch(rows=rows, buckets_per_row=buckets, seed=seed)),
        ("CMS-CU", lambda: CountMinSketchCU(rows=rows, buckets_per_row=buckets, seed=seed, max_tracked=slots)),
        ("CountSketch", lambda: CountSketch(rows=rows, buckets_per_row=buckets, seed=seed)),
        ("TowerSketch", lambda: TowerSketch(buckets_per_row=buckets, row_bits=(8, 16, 32), base_bits=32, seed=seed, max_tracked=slots)),
    ]


def main() -> None:
    parser = argparse.ArgumentParser(description="Compara sketches (heavy hitters) sobre rutas de taxi.")
    parser.add_argument("--input", default=None, help="Parquet o CSV de entrada (default: yellow_tripdata_2026-09.parquet)")
    # aliases de compatibilidad
    parser.add_argument("--parquet", default=None, help=argparse.SUPPRESS)
    parser.add_argument("--csv", default=None, help=argparse.SUPPRESS)
    parser.add_argument("--zones", default="taxi_zone_lookup.csv")
    parser.add_argument("--rows", type=int, default=3)
    parser.add_argument("--buckets", type=int, default=512)
    parser.add_argument("--phi", type=float, default=0.0005, help="Umbral relativo: heavy hitter si freq >= phi*N")
    parser.add_argument("--m-threshold", type=int, default=10)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    random.seed(args.seed)
    source = args.input or args.csv or args.parquet or "yellow_tripdata_2026-09.parquet"
    routes = load_routes(source)
    total = len(routes)
    exact = Counter(routes)
    threshold = args.phi * total
    true_heavy = {r for r, c in exact.items() if c >= threshold}

    print(f"Fuente: {source}")
    print(f"Viajes procesados: {total} | Rutas distintas: {len(exact)}")
    print(f"Umbral phi={args.phi} (c > {threshold:.1f}) | Heavy hitters reales: {len(true_heavy)}")
    print(f"Grilla: {args.rows} x {args.buckets} ({args.rows * args.buckets} slots)\n")

    header = f"{'Algoritmo':<14} {'Detect':>7} {'TP':>5} {'FP':>5} {'FN':>5} {'Prec':>8} {'Recall':>8} {'F1':>8} {'ARE':>8} {'Tiempo':>8}"
    print(header)
    print("-" * len(header))

    results = []
    for name, builder in build_sketches(args.rows, args.buckets, args.seed, args.m_threshold):
        sk = builder()
        t0 = time.perf_counter()
        for route in routes:
            sk.update(route)
        elapsed = time.perf_counter() - t0
        # consulta: todos los sketches exponen query(threshold)
        pred = {route for route, *_ in sk.query(threshold)}
        m = evaluate(pred, true_heavy, exact, sk.estimate)
        results.append((name, m, elapsed, sk))
        print(
            f"{name:<14} {m['detected']:>7} {m['tp']:>5} {m['fp']:>5} {m['fn']:>5} "
            f"{m['precision']:>8.4f} {m['recall']:>8.4f} {m['f1']:>8.4f} {m['are']:>8.4f} {elapsed:>7.1f}s"
        )

    # muestra top rutas reales para contraste
    zone_names = load_zone_names(args.zones)

    def fmt(route):
        pu, do = route
        return f"{zone_names.get(pu, f'ID {pu}')} [{pu}] -> {zone_names.get(do, f'ID {do}')} [{do}]"

    print("\nTop 10 rutas reales (conteo exacto vs estimaciones):")
    # map name->sketch for lookup
    sk_map = {name: sk for name, _, _, sk in results}
    names = list(sk_map.keys())
    head = " | ".join([f"{n[:8]:>8}" for n in names])
    print(f"{'Real':>8} | {head} | Ruta")
    for route, real_cnt in exact.most_common(10):
        ests = " | ".join([f"{sk_map[n].estimate(route):>8}" for n in names])
        print(f"{real_cnt:>8} | {ests} | {fmt(route)}")


if __name__ == "__main__":
    main()
