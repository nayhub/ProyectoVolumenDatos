"""Barrido experimental para el informe (exporta CSV).

Corre compare_all-like sobre varias configs (buckets/phi/seed) y guarda un CSV
con métricas por algoritmo y configuración. Diseñado para generar tablas/figuras.

Uso:
  .venv/bin/python run_experiments.py --input sample_trips.csv --out /tmp/opencode/exp.csv
  .venv/bin/python run_experiments.py --input yellow_tripdata_2026-09.parquet --buckets 128,256,512 --seeds 42,43,44
"""
from __future__ import annotations

import argparse
import csv
import random
import time
from collections import Counter

from compare_all import build_sketches
from data_utils import evaluate, load_routes


def parse_int_list(s: str) -> list[int]:
    return [int(x.strip()) for x in s.split(",") if x.strip()]


def parse_float_list(s: str) -> list[float]:
    return [float(x.strip()) for x in s.split(",") if x.strip()]


def main() -> None:
    parser = argparse.ArgumentParser(description="Barrido de experimentos (heavy hitters).")
    parser.add_argument("--input", default="yellow_tripdata_2026-09.parquet")
    parser.add_argument("--rows", type=int, default=3)
    parser.add_argument("--buckets", default="128,256,512")
    parser.add_argument("--phis", default="0.0005")
    parser.add_argument("--seeds", default="42")
    parser.add_argument("--m-threshold", type=int, default=10)
    parser.add_argument("--out", default="experimentos_resultados.csv")
    args = parser.parse_args()

    routes = load_routes(args.input)
    total = len(routes)
    exact = Counter(routes)

    bucket_list = parse_int_list(args.buckets)
    phi_list = parse_float_list(args.phis)
    seed_list = parse_int_list(args.seeds)

    rows_out = []
    for phi in phi_list:
        threshold = phi * total
        true_heavy = {r for r, c in exact.items() if c >= threshold}
        for buckets in bucket_list:
            for seed in seed_list:
                random.seed(seed)
                for name, builder in build_sketches(args.rows, buckets, seed, args.m_threshold):
                    sk = builder()
                    t0 = time.perf_counter()
                    for route in routes:
                        sk.update(route)
                    elapsed = time.perf_counter() - t0
                    pred = {route for route, *_ in sk.query(threshold)}
                    m = evaluate(pred, true_heavy, exact, sk.estimate)
                    row = {
                        "input": args.input,
                        "rows": args.rows,
                        "buckets": buckets,
                        "slots": args.rows * buckets,
                        "phi": phi,
                        "threshold": threshold,
                        "seed": seed,
                        "algorithm": name,
                        "n_trips": total,
                        "n_distinct": len(exact),
                        "n_true_heavy": len(true_heavy),
                        "detected": m["detected"],
                        "tp": m["tp"],
                        "fp": m["fp"],
                        "fn": m["fn"],
                        "precision": m["precision"],
                        "recall": m["recall"],
                        "f1": m["f1"],
                        "are": m["are"],
                        "time_sec": elapsed,
                    }
                    rows_out.append(row)
                    print(f"phi={phi} buckets={buckets} seed={seed} {name}: F1={m['f1']:.4f} ARE={m['are']:.4f} t={elapsed:.2f}s")

    fieldnames = list(rows_out[0].keys()) if rows_out else []
    with open(args.out, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(rows_out)
    print(f"\nGuardado: {args.out} ({len(rows_out)} filas)")


if __name__ == "__main__":
    main()
