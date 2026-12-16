"""Capa 2: Agrupamiento multivariado de patrones de movilidad (K-Means).

Unidad de análisis: ruta origen-destino (PULocationID, DOLocationID) agregada.
Features por ruta:
  - n_trips: cantidad de viajes
  - avg_distance: distancia promedio (millas)
  - avg_duration_min: duración promedio (min)
  - avg_fare: tarifa promedio (USD)
  - avg_total: monto total promedio (USD)
  - avg_hour: hora promedio de recojo (0-23, continua)
  - pct_night: % de viajes en horario nocturno (22:00-05:59)

Se estandarizan features, se aplica PCA (2 componentes) para visualización
y se ejecuta K-Means probando k en un rango, eligiendo k por silhouette.
Genera un CSV con clusters y un resumen imprimible.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler


DEFAULT_PARQUET = "yellow_tripdata_2026-09.parquet"
DEFAULT_ZONES = "taxi_zone_lookup.csv"

FEATURE_COLS = [
    "n_trips",
    "avg_distance",
    "avg_duration_min",
    "avg_fare",
    "avg_total",
    "avg_hour",
    "pct_night",
]


def load_trip_features(path: str) -> pd.DataFrame:
    cols = [
        "tpep_pickup_datetime",
        "tpep_dropoff_datetime",
        "trip_distance",
        "fare_amount",
        "total_amount",
        "PULocationID",
        "DOLocationID",
    ]
    p = Path(path)
    if p.suffix.lower() == ".csv":
        df = pd.read_csv(p, usecols=lambda c: c in cols)
    else:
        table = pq.read_table(str(p), columns=cols)
        df = table.to_pandas()

    df = df.dropna(subset=["tpep_pickup_datetime", "PULocationID", "DOLocationID"])
    df["PULocationID"] = df["PULocationID"].astype(int)
    df["DOLocationID"] = df["DOLocationID"].astype(int)

    # duración en minutos
    pickup = pd.to_datetime(df["tpep_pickup_datetime"], errors="coerce")
    dropoff = pd.to_datetime(df["tpep_dropoff_datetime"], errors="coerce")
    df["duration_min"] = (dropoff - pickup).dt.total_seconds() / 60.0
    df["pickup_hour"] = pickup.dt.hour + pickup.dt.minute / 60.0

    # limpieza básica de valores inválidos/extremos
    for col in ["trip_distance", "fare_amount", "total_amount", "duration_min"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df = df[(df["trip_distance"] >= 0) & (df["trip_distance"] <= 200)]
    df = df[(df["fare_amount"] >= 0) & (df["fare_amount"] <= 1000)]
    df = df[(df["total_amount"] >= 0) & (df["total_amount"] <= 1500)]
    df = df[(df["duration_min"] > 0) & (df["duration_min"] <= 300)]
    df = df.dropna(subset=["duration_min", "pickup_hour", "trip_distance", "fare_amount", "total_amount"])
    return df


def build_route_features(df: pd.DataFrame, min_trips: int = 30) -> pd.DataFrame:
    df = df.copy()
    df["is_night"] = ((df["pickup_hour"] >= 22) | (df["pickup_hour"] < 6)).astype(int)

    agg = (
        df.groupby(["PULocationID", "DOLocationID"], as_index=False)
        .agg(
            n_trips=("PULocationID", "size"),
            avg_distance=("trip_distance", "mean"),
            avg_duration_min=("duration_min", "mean"),
            avg_fare=("fare_amount", "mean"),
            avg_total=("total_amount", "mean"),
            avg_hour=("pickup_hour", "mean"),
            pct_night=("is_night", "mean"),
        )
    )
    agg = agg[agg["n_trips"] >= min_trips].copy()
    # estabiliza la escala de conteos
    agg["n_trips"] = agg["n_trips"].astype(float)
    return agg.reset_index(drop=True)


def add_zone_names(routes: pd.DataFrame, zones_csv: str) -> pd.DataFrame:
    zones = pd.read_csv(zones_csv).dropna(subset=["LocationID", "Zone"])
    zones["LocationID"] = zones["LocationID"].astype(int)
    zmap = zones.set_index("LocationID")["Zone"].to_dict()
    bmap = zones.set_index("LocationID")["Borough"].to_dict() if "Borough" in zones.columns else {}
    out = routes.copy()
    out["PU_zone"] = out["PULocationID"].map(zmap).fillna(out["PULocationID"].astype(str))
    out["DO_zone"] = out["DOLocationID"].map(zmap).fillna(out["DOLocationID"].astype(str))
    out["PU_borough"] = out["PULocationID"].map(bmap).fillna("")
    out["DO_borough"] = out["DOLocationID"].map(bmap).fillna("")
    out["route_name"] = out["PU_zone"] + " -> " + out["DO_zone"]
    return out


def choose_k(X_scaled: np.ndarray, k_min: int = 2, k_max: int = 8, seed: int = 42) -> tuple[int, list[dict]]:
    scores = []
    upper = min(k_max, len(X_scaled) - 1)
    for k in range(k_min, max(k_min, upper) + 1):
        km = KMeans(n_clusters=k, n_init=10, random_state=seed)
        labels = km.fit_predict(X_scaled)
        if len(set(labels)) < 2:
            continue
        score = silhouette_score(X_scaled, labels)
        scores.append({"k": k, "silhouette": float(score), "inertia": float(km.inertia_)})
    if not scores:
        return k_min, scores
    best_k = max(scores, key=lambda s: s["silhouette"])["k"]
    return int(best_k), scores


def run_kmeans(routes: pd.DataFrame, k: int | None = None, seed: int = 42) -> tuple[pd.DataFrame, dict]:
    X = routes[FEATURE_COLS].to_numpy(dtype=float)
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    k_scores = []
    if k is None:
        k, k_scores = choose_k(X_scaled, k_min=2, k_max=8, seed=seed)
    else:
        # still compute silhouette for reporting
        km_tmp = KMeans(n_clusters=k, n_init=10, random_state=seed).fit(X_scaled)
        if len(set(km_tmp.labels_)) > 1:
            k_scores = [{"k": k, "silhouette": float(silhouette_score(X_scaled, km_tmp.labels_)), "inertia": float(km_tmp.inertia_)}]

    km = KMeans(n_clusters=k, n_init=20, random_state=seed)
    labels = km.fit_predict(X_scaled)

    pca = PCA(n_components=2, random_state=seed)
    coords = pca.fit_transform(X_scaled)

    out = routes.copy()
    out["cluster"] = labels
    out["pca1"] = coords[:, 0]
    out["pca2"] = coords[:, 1]

    info = {
        "k": k,
        "silhouette_scores": k_scores,
        "pca_explained_variance_ratio": [float(x) for x in pca.explained_variance_ratio_],
        "n_routes": int(len(out)),
        "feature_cols": FEATURE_COLS,
    }
    return out, info


def summarize_clusters(routes: pd.DataFrame) -> pd.DataFrame:
    summary = (
        routes.groupby("cluster")
        .agg(
            rutas=("cluster", "size"),
            viajes_totales=("n_trips", "sum"),
            distancia_prom=("avg_distance", "mean"),
            duracion_prom_min=("avg_duration_min", "mean"),
            tarifa_prom=("avg_fare", "mean"),
            total_prom=("avg_total", "mean"),
            hora_prom=("avg_hour", "mean"),
            pct_noche_prom=("pct_night", "mean"),
        )
        .reset_index()
        .sort_values("rutas", ascending=False)
    )
    return summary


def print_report(info: dict, summary: pd.DataFrame, routes: pd.DataFrame, top_n: int = 5) -> None:
    print(f"Rutas analizadas: {info['n_routes']} | k={info['k']}")
    ev = info["pca_explained_variance_ratio"]
    if ev:
        print(f"PCA (2 comp) varianza explicada: {ev[0]:.3f}, {ev[1]:.3f} (total {sum(ev):.3f})")
    if info["silhouette_scores"]:
        print("Silhouette por k:")
        for s in info["silhouette_scores"]:
            mark = " <- elegido" if s["k"] == info["k"] else ""
            print(f"  k={s['k']}: silhouette={s['silhouette']:.4f}, inertia={s['inertia']:.1f}{mark}")

    print("\nResumen por cluster:")
    cols = ["cluster", "rutas", "viajes_totales", "distancia_prom", "duracion_prom_min", "tarifa_prom", "hora_prom", "pct_noche_prom"]
    print(summary[cols].to_string(index=False, float_format=lambda x: f"{x:,.3f}"))

    print(f"\nTop {top_n} rutas (por n_trips) por cluster:")
    for c in sorted(routes["cluster"].unique()):
        sub = routes[routes["cluster"] == c].nlargest(top_n, "n_trips")
        print(f"\n[Cluster {c}]")
        for _, r in sub.iterrows():
            print(
                f"  - {r['route_name']}: trips={int(r['n_trips'])}, dist={r['avg_distance']:.2f}mi, "
                f"dur={r['avg_duration_min']:.1f}min, fare=${r['avg_fare']:.2f}, hora={r['avg_hour']:.2f}, noche={r['pct_night']:.2%}"
            )


def main() -> None:
    parser = argparse.ArgumentParser(description="Capa 2: K-Means sobre patrones de movilidad (rutas TLC).")
    parser.add_argument("--input", default=None, help="Parquet o CSV de entrada (alias preferido)")
    parser.add_argument("--parquet", default=DEFAULT_PARQUET, help="Ruta al parquet/CSV TLC yellow trips (compatibilidad)")
    parser.add_argument("--zones", default=DEFAULT_ZONES, help="CSV de zonas taxi_zone_lookup.csv")
    parser.add_argument("--min-trips", type=int, default=30, help="Mínimo de viajes por ruta para incluirla")
    parser.add_argument("--k", type=int, default=None, help="Número de clusters (si se omite, se elige por silhouette)")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out", default="clusters_rutas.csv", help="CSV de salida con rutas y cluster")
    parser.add_argument("--summary-out", default="clusters_resumen.csv", help="CSV de salida con resumen por cluster")
    parser.add_argument("--top-n", type=int, default=5, help="Top rutas por cluster a mostrar")
    args = parser.parse_args()

    source = args.input or args.parquet
    print(f"Cargando viajes desde {source} ...")
    df = load_trip_features(source)
    print(f"Viajes válidos tras limpieza: {len(df):,}")

    routes = build_route_features(df, min_trips=args.min_trips)
    routes = add_zone_names(routes, args.zones)
    print(f"Rutas agregadas (min_trips={args.min_trips}): {len(routes):,}")

    clustered, info = run_kmeans(routes, k=args.k, seed=args.seed)
    summary = summarize_clusters(clustered)

    clustered.to_csv(args.out, index=False)
    summary.to_csv(args.summary_out, index=False)
    print(f"\nGuardado: {args.out} y {args.summary_out}")
    print_report(info, summary, clustered, top_n=args.top_n)


if __name__ == "__main__":
    main()
