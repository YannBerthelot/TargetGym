"""Probe only: rescore saved wind episodes at other prices. Prices enter no
dynamics and no observation (env.compute_reward_terms), so each term scales:
lost by the energy price, tower by its cost over the design rate, pitch by its
cost over the design travel, a trip by the restart's charge.

    python reprice.py ANEM   (writes ANEM/rp/<line>@<corner>d<DEL>/)
"""
import glob, json, pathlib, sys

anem = pathlib.Path(sys.argv[1])
LIFE = 20.0 * 365.25 * 24.0 * 3600.0 / 0.25
CAPEX_KW, P_MW = 1750.0, 5.0


def design(d):
    return 2.0e6 * d**4.0 / LIFE


TODAY = dict(E=60.0, ts=0.75, tws=0.263, ps=0.0266, tower=1041.0, ptd=0.06644)
NREL = dict(ts=0.553714, tws=0.252838, ps=0.012384)
SOURCES = {
    "s1": TODAY,
    "obsP120": TODAY,
    "replan_lo": dict(E=13.0, **NREL, tower=design(86.0), ptd=0.10),
}
CORNERS = {"lo": dict(E=13.0, ptd=0.10), "hi": dict(E=60.0, ptd=0.19)}


def trip(E):  # $ a restart step: rated production lost plus the callout over 2 h
    return P_MW * 0.25 / 3600.0 * E + 1000.0 / 28800.0


for line, base in SOURCES.items():
    files = glob.glob(str(anem / line / f"{line}_*.json"))
    for cname, c in CORNERS.items():
        for d in (75.0, 86.0, 118.0):
            new = dict(E=c["E"], **NREL, tower=design(d), ptd=c["ptd"])
            f_lost = new["E"] / base["E"]
            f_tower = (new["ts"] * new["tws"] / new["tower"]) / (base["ts"] * base["tws"] / base["tower"])
            f_pitch = (new["ts"] * new["ps"] / new["ptd"]) / (base["ts"] * base["ps"] / base["ptd"])
            f_fail = trip(new["E"]) / trip(base["E"])
            label = f"{line}@{cname}d{int(d)}"
            dst = anem / "rp" / label
            dst.mkdir(parents=True, exist_ok=True)
            for f in files:
                r = json.loads(pathlib.Path(f).read_text())
                t = r["terms"]
                for k, fac in (("lost", f_lost), ("tower", f_tower), ("pitch", f_pitch), ("failure", f_fail)):
                    t[k] = t[k] * fac
                r["cost"] = t["lost"] + t["tower"] + t["pitch"] + t["failure"]
                r["line"] = label
                (dst / f"{label}_{r['scenario']}_{r['seed']}.json").write_text(json.dumps(r))
print("done")
