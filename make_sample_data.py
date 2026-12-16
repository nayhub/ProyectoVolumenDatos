"""Genera un dataset de prueba pequeño (CSV) a partir del parquet TLC.

El CSV resultante mantiene las columnas mínimas que usa el proyecto:
  tpep_pickup_datetime, PULocationID, DOLocationID, tpep_dropoff_datetime,
  trip_distance, fare_amount, total_amount

Uso:
  python make_sample_data.py --parquet yellow_tripdata_2026-09.parquet --out sample_trips.csv --n 50000
"""
from __future__ import annotations

import argparse
import pandas as pd
import pyarrow.parquet as pq


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--parquet", default="yellow_tripdata_2026-09.parquet")
    parser.add_argument("--out", default="sample_trips.csv")
    parser.add_argument("--n", type=int, default=50000, help="Número de filas a muestrear")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    cols = [
        "tpep_pickup_datetime",
        "tpep_dropoff_datetime",
        "PULocationID",
        "DOLocationID",
        "trip_distance",
        "fare_amount",
        "total_amount",
    ]
    table = pq.read_table(args.parquet, columns=cols)
    df = table.to_pandas().dropna(subset=["tpep_pickup_datetime", "PULocationID", "DOLocationID"])
    if len(df) > args.n:
        df = df.sample(n=args.n, random_state=args.seed).sort_values("tpep_pickup_datetime")
    df.to_csv(args.out, index=False)
    print(f"Escrito {args.out} con {len(df)} filas")


if __name__ == "__main__":
    main()
