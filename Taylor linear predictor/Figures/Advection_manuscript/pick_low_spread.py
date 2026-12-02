"""Pick, along one time level, the query with the smallest seed spread (max/min error) in each region.

Regions: left x* < 0.4, centre 0.4 <= x* <= 0.6, right x* > 0.6 (a(x) = 0 at x = 0.5).
Usage: python pick_low_spread.py data/query_metrics_t031_scan.csv
"""
import csv
import sys


def main(path):
    by = {}
    for r in csv.DictReader(open(path)):
        by.setdefault((int(r["ix"]), int(r["it"])), []).append((int(r["seed"]), int(r["total"]), float(r["error"])))
    best = {}
    for z in sorted(by):
        errors = [e for _, _, e in by[z]]
        spread, x = max(errors) / min(errors), z[0] / 49
        region = "left" if x < .4 else "centre" if x <= .6 else "right"
        print(f"{z} x*={x:.2f} {region:6s} spread {spread:5.1f}x  "
              + "  ".join(f"s{s} {p}/{e:.1e}" for s, p, e in sorted(by[z])))
        if region not in best or spread < best[region][1]:
            best[region] = (z, spread)
    print("PICK", {k: v[0] for k, v in best.items()})


if __name__ == "__main__":
    main(sys.argv[1])
