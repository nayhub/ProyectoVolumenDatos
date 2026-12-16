"""Genera gráficas del informe a partir del CSV de run_experiments.py.

Entrada: CSV con columnas algorithm, buckets, slots, phi, seed, f1, recall,
precision, are, time_sec. Salida: figuras PNG.

Uso:
  .venv/bin/python plot_results.py --csv experimentos_resultados.csv --out-dir figuras
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


METRICS = ["f1", "are", "time_sec"]


def savefig(fig, out_dir: Path, name: str) -> None:
    path = out_dir / name
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)
    print(f"Guardado: {path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Gráficas de resultados experimentales.")
    parser.add_argument("--csv", default="experimentos_resultados.csv")
    parser.add_argument("--out-dir", default="figuras")
    args = parser.parse_args()

    df = pd.read_csv(args.csv)
    if df.empty:
        raise SystemExit("El CSV está vacío")

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)

    # 1) Métrica promedio vs memoria (slots o buckets) para un phi dado (el primero)
    phi0 = sorted(df["phi"].unique())[0]
    sub = df[df["phi"] == phi0]
    mean_df = sub.groupby(["algorithm", "buckets"])[METRICS].mean().reset_index()

    for metric in METRICS:
        fig, ax = plt.subplots(figsize=(8, 5))
        for algo, g in mean_df.groupby("algorithm"):
            g = g.sort_values("buckets")
            ax.plot(g["buckets"], g[metric], marker="o", label=algo)
        ax.set_title(f"{metric} promedio vs buckets (phi={phi0})")
        ax.set_xlabel("Buckets por fila")
        ax.set_ylabel(metric)
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)
        savefig(fig, out, f"{metric}_vs_buckets.png")

    # 2) Distribución por algoritmo en la configuración más usada (max buckets)
    bmax = int(df["buckets"].max())
    sub2 = df[df["buckets"] == bmax]
    for metric in ["f1", "are"]:
        fig, ax = plt.subplots(figsize=(8, 5))
        sub2.boxplot(column=metric, by="algorithm", ax=ax, rot=15)
        ax.set_title(f"Distribución de {metric} entre semillas (buckets={bmax})")
        ax.set_xlabel("Algoritmo")
        ax.set_ylabel(metric)
        fig.suptitle("")
        savefig(fig, out, f"{metric}_boxplot.png")

    # 3) Barra de F1 promedio por algoritmo y phi, agrupado
    fig, ax = plt.subplots(figsize=(9, 5))
    piv = df.groupby(["algorithm", "phi"])["f1"].mean().unstack("phi")
    piv.plot(kind="bar", ax=ax)
    ax.set_title("F1 promedio por algoritmo y umbral phi")
    ax.set_xlabel("Algoritmo")
    ax.set_ylabel("F1")
    ax.grid(axis="y", alpha=0.3)
    ax.legend(title="phi", fontsize=8)
    savefig(fig, out, "f1_por_phi.png")


if __name__ == "__main__":
    main()
