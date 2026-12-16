"""Integración Capa 1 + Capa 2.

- Capa 1: detecta heavy hitters (rutas frecuentes) con un sketch (por defecto Tight-Sketch).
- Capa 2: agrega features de movilidad por ruta y aplica K-Means.
- Integración: etiqueta qué rutas/cluster contienen heavy hitters detectados.

Esto responde a la propuesta: "detectar rutas frecuentes... y explorar patrones de movilidad",
conectando ambos resultados.

Uso:
  .venv/bin/python integrate_layers.py --input sample_trips.csv --min-trips 1 --phi 0.05 --k 3
"""
from __future__ import annotations

import argparse
import random
from collections import Counter

import pandas as pd

from compare_all import build_sketches
from data_utils import load_routes
from kmeans_mobility import (
    add_zone_names,
    build_route_features,
    load_trip_features,
    run_kmeans,
    summarize_clusters,
    print_report,
)


def pick_sketch(name: str, rows: int, buckets: int, seed: int, m_threshold: int):
    for n, builder in build_sketches(rows, buckets, seed, m_threshold):
        if n.lower().startswith(name.lower()):
            return n, builder()
    raise ValueError(f"Sketch no soportado: {name}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Integra Capa 1 (heavy hitters) + Capa 2 (K-Means).")
    parser.add_argument("--input", default="yellow_tripdata_2026-09.parquet", help="Parquet o CSV")
    parser.add_argument("--zones", default="taxi_zone_lookup.csv")
    # capa 1
    parser.add_argument("--sketch", default="Tight", help="Tight, Count-Min, CMS-CU, CountSketch, TowerSketch")
    parser.add_argument("--rows", type=int, default=3)
    parser.add_argument("--buckets", type=int, default=512)
    parser.add_argument("--phi", type=float, default=0.0005)
    parser.add_argument("--m-threshold", type=int, default=10)
    # capa 2
    parser.add_argument("--min-trips", type=int, default=30)
    parser.add_argument("--k", type=int, default=None)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out", default="clusters_integrado.csv")
    parser.add_argument("--summary-out", default="clusters_integrado_resumen.csv")
    args = parser.parse_args()

    random.seed(args.seed)

    # --- Capa 1 ---
    routes_stream = load_routes(args.input)
    total = len(routes_stream)
    exact = Counter(routes_stream)
    threshold = args.phi * total
    true_heavy = {r for r, c in exact.items() if c >= threshold}

    sketch_name, sk = pick_sketch(args.sketch, args.rows, args.buckets, args.seed, args.m_threshold)
    for r in routes_stream:
        sk.update(r)
    pred = {route for route, *_ in sk.query(threshold)}

    tp = len(pred & true_heavy)
    fp = len(pred - true_heavy)
    fn = len(true_heavy - pred)
    prec = tp / (tp + fp) if (tp + fp) else 0.0
    rec = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * prec * rec / (prec + rec) if (prec + rec) else 0.0

    print(f"=== Capa 1 (Heavy Hitters) — {sketch_name} ===")
    print(f"Fuente: {args.input}")
    print(f"Viajes: {total} | Rutas distintas: {len(exact)} | Umbral: {threshold:.1f} (phi={args.phi})")
    print(f"Heavy hitters reales: {len(true_heavy)} | Detectados: {len(pred)}")
    print(f"Precision={prec:.4f} Recall={rec:.4f} F1={f1:.4f}")

    # --- Capa 2 ---
    print(f"\n=== Capa 2 (K-Means movilidad) ===")
    df = load_trip_features(args.input)
    routes = build_route_features(df, min_trips=args.min_trips)
    routes = add_zone_names(routes, args.zones)
    clustered, info = run_kmeans(routes, k=args.k, seed=args.seed)
    summary = summarize_clusters(clustered)

    # --- Integración ---
    pred_set = set(pred)
    true_set = set(true_heavy)
    clustered["is_heavy_pred"] = clustered.apply(lambda r: (int(r["PULocationID"]), int(r["DOLocationID"])) in pred_set, axis=1)
    clustered["is_heavy_true"] = clustered.apply(lambda r: (int(r["PULocationID"]), int(r["DOLocationID"])) in true_set, axis=1)
    clustered["exact_count"] = clustered.apply(lambda r: int(exact.get((int(r["PULocationID"]), int(r["DOLocationID"])), 0)), axis=1)
    clustered["sketch_estimate"] = clustered.apply(lambda r: int(sk.estimate((int(r["PULocationID"]), int(r["DOLocationID"])))), axis=1)

    clustered.to_csv(args.out, index=False)

    # resumen integración por cluster
    integ = (
        clustered.groupby("cluster")
        .agg(
            rutas=("cluster", "size"),
            heavy_reales=("is_heavy_true", "sum"),
            heavy_detectados=("is_heavy_pred", "sum"),
            viajes_totales=("n_trips", "sum"),
            distancia_prom=("avg_distance", "mean"),
            duracion_prom_min=("avg_duration_min", "mean"),
            tarifa_prom=("avg_fare", "mean"),
            hora_prom=("avg_hour", "mean"),
        )
        .reset_index()
        .sort_values("heavy_reales", ascending=False)
    )
    integ.to_csv(args.summary_out, index=False)

    print_report(info, summary, clustered, top_n=5)

    print("\n=== Integración Capa 1 + Capa 2 (por cluster) ===")
    print(integ.to_string(index=False, float_format=lambda x: f"{x:,.3f}"))

    heavy_in_clusters = clustered[clustered["is_heavy_true"]].sort_values("exact_count", ascending=False)
    print(f"\nRutas heavy hitters reales presentes en el clustering: {len(heavy_in_clusters)}")
    cols = ["route_name", "cluster", "exact_count", "sketch_estimate", "is_heavy_pred", "avg_distance", "avg_duration_min", "avg_fare", "avg_hour"]
    print(heavy_in_clusters[cols].head(15).to_string(index=False, float_format=lambda x: f"{x:,.3f}"))

    print(f"\nGuardado: {args.out} y {args.summary_out}")


if __name__ == "__main__":
    main()
