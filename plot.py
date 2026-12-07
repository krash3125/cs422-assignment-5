import csv
from collections import defaultdict

import matplotlib.pyplot as plt

with open("results.csv") as f:
    rows = list(csv.DictReader(f))

for sweep, x_col, x_label in [("size", "bytes", "Message size (bytes)"),
                              ("ranks", "ranks", "Number of ranks")]:
    for collective in ["AllGather", "Broadcast"]:
        lines = defaultdict(list)
        for r in rows:
            if r["sweep"] == sweep and r["collective"] == collective:
                lines[r["algorithm"]].append((int(r[x_col]), float(r["seconds"]) * 1000))

        plt.figure(figsize=(6, 4))
        for algorithm, points in lines.items():
            xs, ys = zip(*sorted(points))
            plt.plot(xs, ys, marker="o", label=algorithm)
        plt.xscale("log", base=2)
        plt.yscale("log")
        plt.xlabel(x_label)
        plt.ylabel("Completion time (ms)")
        fixed = "8 ranks" if sweep == "size" else "1 MB message"
        plt.title(f"{collective} ({fixed})")
        plt.grid(True, which="both", alpha=0.3)
        plt.legend()
        plt.tight_layout()
        plt.savefig(f"plots/{collective.lower()}_vs_{sweep}.png", dpi=150)
