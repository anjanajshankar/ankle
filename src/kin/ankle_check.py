"""EXPLORATORY robustness checks of the secondary finding "more valgus at IC -> larger internal ankle
plantarflexor moment over W" (c for Y_ankle). Not pre-registered; report as exploratory.
Checks: 0 baseline; 1 each dataset alone; 2 + knee flexion and ankle angle at IC; 3 X split into
participant mean (between) and deviation (within); 4 thigh-plane X. Both pipelines; participant bootstrap.
usage (from the ankle folder): python3 src/kin/ankle_check.py assets/Nitschke22/work_final work/SoccerCOD [--boot 2000]
"""
import csv, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from mediation import lmm, CUTS          # noqa: E402
from hypvars import events, tag_of, read_table, interp  # noqa: E402


def ik_at(mot, side, ic):
    cols, d = read_table(mot)
    get = lambda c: float(np.interp(ic, d[:, 0], d[:, cols.index(c)])) if c in cols else np.nan
    return get(f"knee_angle_{side}"), get(f"ankle_angle_{side}")


def load(works):
    rows = []
    for w in works:
        trial = {tag_of(r): (r, side, ic) for r, side, ic in events(w, "")}
        for h in csv.DictReader(open(os.path.join(w, "hypvars.csv"))):
            if h["trial"] not in trial: continue
            r, side, ic = trial[h["trial"]]
            mot = os.path.join(r["dir"], "opensim_ik.mot" if h["pipeline"] == "A" else "spline_ik.mot")
            kf, aa = ik_at(mot, side, ic)
            rows.append({**h, "knee_flex": kf, "ankle_ic": aa})
    return rows


def num(r, k):
    try: return float(r[k])
    except (ValueError, TypeError): return np.nan


def design(rows, xcols, extra):
    ds = sorted({r["dataset"] for r in rows})
    X = []
    for r in rows:
        v = [1.0] + [r[c] if isinstance(r[c], float) else num(r, c) for c in xcols]
        v += [1.0 if r["dataset"] == d else 0.0 for d in ds[1:]]
        v += [1.0 if int(r["cut_deg"]) == c else 0.0 for c in CUTS]
        v += [num(r, "approach_speed")] + [r[e] for e in extra]
        X.append(v)
    return np.array(X, dtype=float)


def fit(rows, xcols, extra):
    ok = [r for r in rows if np.isfinite(num(r, "Y_ankle")) and all(np.isfinite(r[c] if isinstance(r[c], float) else num(r, c)) for c in xcols)
          and all(np.isfinite(r[e]) for e in extra)]
    g = np.array([f"{r['dataset']}|{r['participant']}" for r in ok])
    b = lmm(np.array([num(r, "Y_ankle") for r in ok]), design(ok, xcols, extra), g)
    return b[1:1 + len(xcols)], len(ok)


def add_levels(rows):
    by = {}
    for r in rows: by.setdefault((r["dataset"], r["participant"]), []).append(num(r, "X_marker"))
    for r in rows:
        m = np.nanmean(by[(r["dataset"], r["participant"])])
        r["X_between"], r["X_within"] = float(m), num(r, "X_marker") - float(m)


def boot(rows, xcols, extra, n, seed=20261128):
    rng = np.random.default_rng(seed)
    by = {}
    for r in rows: by.setdefault(r["dataset"], {}).setdefault(r["participant"], []).append(r)
    out = []
    for _ in range(n):
        s = []
        for d, parts in by.items():
            ids = list(parts)
            for j, k in enumerate(rng.choice(len(ids), len(ids))):
                for r in parts[ids[k]]:
                    rr = dict(r); rr["participant"] = f"{ids[k]}#{j}"; s.append(rr)
        if any(c in ("X_between", "X_within") for c in xcols): add_levels(s)
        out.append(fit(s, xcols, extra)[0])
    return np.array(out)


def main():
    a = sys.argv[1:]
    works = [x for x in a if not x.startswith("--") and (a.index(x) == 0 or a[a.index(x) - 1] != "--boot")]
    n = int(a[a.index("--boot") + 1]) if "--boot" in a else 2000
    allrows = load(works)
    checks = [("0 baseline", None, ["X_marker"], []),
              ("1 Nitschke alone", "Nitschke", ["X_marker"], []),
              ("1 Soccer COD alone", "SoccerCOD", ["X_marker"], []),
              ("2 + knee flexion, ankle angle at IC", None, ["X_marker"], ["knee_flex", "ankle_ic"]),
              ("3 levels: between | within", None, ["X_between", "X_within"], []),
              ("4 thigh-plane X", None, ["Xthigh_marker"], [])]
    print("coefficient of X on the ankle moment (%BW*Ht per deg of valgus; negative = more plantarflexor moment)")
    for pipe in ("A", "B"):
        rows = [r for r in allrows if r["pipeline"] == pipe]
        add_levels(rows)
        print(f"\npipeline {pipe}")
        for name, ds, xcols, extra in checks:
            sub = [r for r in rows if ds is None or r["dataset"] == ds]
            est, k = fit(sub, xcols, extra)
            bs = boot(sub, xcols, extra, n)
            cells = []
            for i, c in enumerate(xcols):
                lo, hi = np.nanpercentile(bs[:, i], [2.5, 97.5])
                flag = "*" if (lo > 0 or hi < 0) else " "
                cells.append(f"{c} {est[i]:+.3f} [{lo:+.3f}, {hi:+.3f}]{flag}")
            print(f"  {name:38s} n {k:3d}   " + "   ".join(cells), flush=True)
    print("\n* = 95% CI excludes 0. Exploratory: not pre-registered.")


if __name__ == "__main__":
    main()
