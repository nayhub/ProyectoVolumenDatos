"""Ejecuta Tight-Sketch sobre un dataset TLC (Parquet/CSV) y reporta heavy hitters."""
from __future__ import annotations

import argparse
import random
from collections import Counter

from data_utils import load_routes, load_zone_names
from tight_sketch import TightSketch


def main() -> None:
    parser = argparse.ArgumentParser(description="Tight-Sketch para heavy hitters (rutas taxi NYC).")
    parser.add_argument("--input", default="yellow_tripdata_2026-09.parquet", help="Parquet o CSV de entrada")
    parser.add_argument("--zones", default="taxi_zone_lookup.csv")
    parser.add_argument("--rows", type=int, default=3)
    parser.add_argument("--buckets", type=int, default=512)
    parser.add_argument("--m-threshold", type=int, default=10)
    parser.add_argument("--phi", type=float, default=0.0005)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    random.seed(args.seed)
    routes = load_routes(args.input)
    total_trips = len(routes)

    exact_counts = Counter(routes)
    threshold = args.phi * total_trips
    true_heavy = {route for route, cnt in exact_counts.items() if cnt >= threshold}

    sketch = TightSketch(
        rows=args.rows,
        buckets_per_row=args.buckets,
        m_threshold=args.m_threshold,
        seed=args.seed,
    )
    for route in routes:
        sketch.update(route)

    estimated = sketch.query(threshold)
    pred_heavy = {route for route, _, _ in estimated}

    tp = len(pred_heavy & true_heavy)
    fp = len(pred_heavy - true_heavy)
    fn = len(true_heavy - pred_heavy)

    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) else 0.0

    print(f"Fuente: {args.input}")
    print(f"Total de viajes procesados: {total_trips}")
    print(f"Rutas distintas reales: {len(exact_counts)}")
    print(f"Umbral de frecuencia (c > {threshold:.1f}):")
    print(f"Rutas frecuentes reales: {len(true_heavy)} | Detectadas por sketch: {len(pred_heavy)}")
    print(f"Precision: {precision:.4f} | Recall: {recall:.4f} | F1: {f1:.4f}")

    zone_names = load_zone_names(args.zones)

    def fmt_route(route: tuple[int, int]) -> str:
        pu, do = route
        pu_name = zone_names.get(pu, f"ID {pu}")
        do_name = zone_names.get(do, f"ID {do}")
        return f"{pu_name} [{pu}] -> {do_name} [{do}]"

    print("\nTop 10 rutas detectadas por Tight-Sketch:")
    for route, c_est, a_est in sorted(estimated, key=lambda x: x[1], reverse=True)[:10]:
        print(f"  {fmt_route(route)}: est={c_est}, real={exact_counts[route]}, fuerza={a_est}")

    missed_routes = sorted(true_heavy - pred_heavy, key=lambda route: exact_counts[route], reverse=True)
    print(f"\nRutas frecuentes omitidas ({len(missed_routes)}) - Top 10:")
    for route in missed_routes[:10]:
        print(f"  {fmt_route(route)}: real={exact_counts[route]}")


if __name__ == "__main__":
    main()
