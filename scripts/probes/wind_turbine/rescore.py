"""Probe only: a line's episodes rescored at another tower price. The price
enters no dynamics and no observation, so the same actions cost the same terms;
only the tower term scales, by the ratio of the design rates.

    python rescore.py SRC_DIR DST_DIR LABEL TOWER_DEL
"""
import glob, json, pathlib, sys

src, dst, label, d = sys.argv[1], pathlib.Path(sys.argv[2]), sys.argv[3], float(sys.argv[4])
life = 20.0 * 365.25 * 24.0 * 3600.0 / 0.25
new = 2.0e6 * d**4.0 / life
factor = 1041.0 / new
dst.mkdir(parents=True, exist_ok=True)
for f in glob.glob(f"{src}/*.json"):
    r = json.loads(pathlib.Path(f).read_text())
    t = r["terms"]
    tower = t["tower"] * factor
    r["cost"] = r["cost"] - t["tower"] + tower
    t["tower"] = tower
    r["line"], r["tower_del"] = label, d
    (dst / f"{label}_{r['scenario']}_{r['seed']}.json").write_text(json.dumps(r))
print("factor", factor, "design", new)
