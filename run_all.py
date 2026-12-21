#!/usr/bin/env python3
"""Reproduce every figure and table of the MARS paper.

    python run_all.py                                   # full study (about 30 to 60 minutes)
    python run_all.py --quick                           # reduced replicates, for a smoke test
    python run_all.py --dami dami_evaluation            # adds the real-data case study

The real data are the evaluation tables of Campos et al. (2016, DAMI 30:891-927), downloaded with fetch_dami.py from
https://www.dbs.ifi.lmu.de/research/outlier-evaluation/DAMI/ (12 kNN-based outlier detectors, every k from 1 to 100).

Outputs (in --outdir):
    S1_std.pdf, S1_mars.pdf, S1_path.pdf, ..., S8_*        diagrams for one draw per scenario (S8: the paper's data)
    tex/                                                   the same diagrams under the file names used in the manuscript
    S*_std_report.csv, S*_mars_report.csv                  scores, gamma, delta, global tests, CD, pairwise tests
    data/S*.csv, scenarios.csv                             the data behind each diagram and a summary
    replicates.csv     share of draws in which each procedure ranks the truly best method first (S1 to S8)
    order_S8.csv       S8: Kendall's tau between the estimated and the true order of all eight methods
    separation.csv     S6 and S7: share of draws in which the critical difference separates A from B
    null.csv           family-wise error of the critical difference under exchangeable null models
    selector.txt       diagnostics of the automatic weight (closed-form case, cap) over all simulated families
    factorial.csv      Kendall tau with the magnitude truth (T1) and the frequency truth (T2), factorial design
    dami_*             real-data diagrams, reports, reproducibility and sensitivity (with --dami)
"""
import os
import shutil
import argparse
import itertools
import numpy as np
import pandas as pd
from scipy.stats import rankdata, kendalltau

import mars
from simulations import (SCENARIOS, DGPS, NULL_KINDS, make_frame, s8_competition_paper, factorial_gen,
                         factorial_truth, null_gen)

SEED = 2026
TEX_NAMES = {"S1": "magnitude", "S2": "consistency", "S3": "stability", "S4": "noise", "S5": "survivor",
             "S6": "failures", "S7": "scales",
             "S8": "competition"}


# ----------------------------------------------------------------------------------------------
# Procedures compared (score matrices, lower is better)
# ----------------------------------------------------------------------------------------------
def quade(X):
    """Quade (1979): ranks centred within datasets, weighted by the rank of the dataset's range."""
    k = X.shape[1]
    return rankdata(np.ptp(X, axis=1))[:, None] * (rankdata(-X, axis=1) - (k + 1) / 2.0)


def aligned_ranks(X):
    """Friedman aligned ranks (Hodges and Lehmann, 1962): values centred within datasets, ranked jointly."""
    A = X - X.mean(axis=1, keepdims=True)
    return rankdata(-A.ravel()).reshape(A.shape)


def procedures(X, delta):
    return {"Friedman": mars.rank_matrix(X), "Friedman (delta)": mars.rank_matrix(X, delta), "Quade": quade(X),
            "Aligned ranks": aligned_ranks(X), "Mean": -X,
            "MARS (delta=0)": mars.mars_matrix(X, "auto", 0.0), "MARS": mars.mars_matrix(X, "auto", delta)}


ORDER = ["Friedman", "Friedman (delta)", "Quade", "Aligned ranks", "Mean", "MARS (delta=0)", "MARS"]


def are_of_ranks(U, P):
    """ARE of standard ranks against magnitude alternatives: rho(U, P)^2."""
    return mars._ip(U, P) ** 2 / (mars._ip(U, U) * mars._ip(P, P))


# ----------------------------------------------------------------------------------------------
# 1) One draw per scenario: diagrams and reports
# ----------------------------------------------------------------------------------------------
def scenario_figures(outdir, delta, perms, color):
    os.makedirs(os.path.join(outdir, "data"), exist_ok=True)
    os.makedirs(os.path.join(outdir, "tex"), exist_ok=True)
    rows = []
    for i, (sid, spec) in enumerate(SCENARIOS.items()):
        if sid == "S8":
            df = s8_competition_paper()
        else:
            seed = spec.get("seed", SEED + i)
            df = make_frame(np.clip(spec["gen"](np.random.default_rng(seed)), 0, 1), spec["names"])
        df.to_csv(os.path.join(outdir, "data", f"{sid}.csv"), index=False)
        res = mars.run_analysis(df, os.path.join(outdir, sid), name=spec["title"], gamma="auto", delta=delta,
                                perms=perms, color_mode="color" if color else "bw", seed=SEED)
        for kind in ("std", "mars", "path"):
            src = os.path.join(outdir, f"{sid}_{kind}.pdf")
            if os.path.exists(src):
                shutil.copy(src, os.path.join(outdir, "tex", f"{TEX_NAMES[sid]}_{kind}.pdf"))
        X, names, _ = mars.to_matrix(df)
        U, P = mars.components(X, delta)
        m = res["mars"]
        rows.append(dict(scenario=sid, gamma=round(m["gamma"], 3), are_rank=round(m["are"][0], 3),
                         are_magnitude=round(m["are"][1], 3), are_magnitude_of_ranks=round(are_of_ranks(U, P), 3),
                         cd_nemenyi=round(res["standard"]["cd"], 3), cd_mars=round(m["cd"], 3),
                         ranks=" ".join(f"{k}={v:.2f}" for k, v in res["standard"]["scores"].sort_values().items()),
                         mars=" ".join(f"{k}={v:.2f}" for k, v in m["scores"].sort_values().items())))
        print(f"{sid} {spec['title']:12s} gamma={m['gamma']:.2f}  CD Nemenyi={res['standard']['cd']:.2f}  "
              f"CD MARS={m['cd']:.2f}\n   ranks: {rows[-1]['ranks']}\n   MARS : {rows[-1]['mars']}", flush=True)
    pd.DataFrame(rows).to_csv(os.path.join(outdir, "scenarios.csv"), index=False)


# ----------------------------------------------------------------------------------------------
# 2) Replicates of S1 to S8 against the known best method
# ----------------------------------------------------------------------------------------------
def replicate_study(reps, delta, rng):
    out = {}
    for sid in ["S1", "S2", "S3", "S4", "S5", "S6", "S7", "S8"]:
        spec, hit = SCENARIOS[sid], dict.fromkeys(ORDER, 0.0)
        for _ in range(reps):
            X = np.clip(spec["gen"](rng), 0, 1)
            for name, C in procedures(X, delta).items():
                s = C.mean(axis=0)
                w = s == s.min()
                hit[name] += (1.0 / w.sum()) if w[spec["best"]] else 0.0      # ties share credit
        out[sid] = {k: v / reps for k, v in hit.items()}
    return pd.DataFrame(out).T[ORDER]


def order_study(reps, delta, rng, sid="S8"):
    """Mean Kendall's tau between the estimated order and the true order (the column order of the scenario)."""
    gen, k = SCENARIOS[sid]["gen"], len(SCENARIOS[sid]["names"])
    tau = dict.fromkeys(ORDER, 0.0)
    for _ in range(reps):
        X = np.clip(gen(rng), 0, 1)
        for name, C in procedures(X, delta).items():
            tau[name] += kendalltau(C.mean(axis=0), np.arange(k))[0] / reps
    return pd.Series(tau, name=f"{sid}: tau")[ORDER]


def separation_study(reps, delta, rng, sid="S6", a=0, b=1):
    """Share of draws in which the critical difference separates the best method a from the runner-up b."""
    gen, hit = SCENARIOS[sid]["gen"], np.zeros(3)
    for _ in range(reps):
        X = np.clip(gen(rng), 0, 1)
        for j, C in enumerate([mars.rank_matrix(X), mars.rank_matrix(X, delta), mars.mars_matrix(X, "auto", delta)]):
            s = C.mean(axis=0)
            hit[j] += s[b] - s[a] > mars.cd_analytic(C)
    return pd.Series(hit / reps, index=["Nemenyi", "Nemenyi (delta)", "MARS"], name=f"{sid}: separated")


# ----------------------------------------------------------------------------------------------
# 3) Calibration of the critical difference under H0
# ----------------------------------------------------------------------------------------------
def null_study(reps, rng):
    rows = []
    for kind, (k, n) in itertools.product(NULL_KINDS, [(3, 10), (5, 10), (8, 20), (12, 50)]):
        hits = np.zeros(2)
        for _ in range(reps):
            X = null_gen(kind, n, k, rng)
            for t, C in enumerate([mars.rank_matrix(X), mars.mars_matrix(X, "auto", 0.0)]):
                hits[t] += np.ptp(C.mean(axis=0)) > mars.cd_analytic(C)
        rows.append(dict(null=kind, k=k, N=n, nemenyi=hits[0] / reps, mars=hits[1] / reps))
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------------------------------
# 3b) Diagnostics of the automatic weight over all simulated families
# ----------------------------------------------------------------------------------------------
def selector_diagnostics(reps, rng):
    """Share of simulated matrices in which rho_P increases at gamma = 0 (then gamma_hat = min(gamma_P, gamma_=,
    gamma_max)) and in which gamma_hat reaches the cap, with the families where the cap is reached."""
    gens = [(f"factorial:{d}:k={k}:N={n}", (lambda d=d, k=k, n=n: factorial_gen(d, k, n, rng)))
            for d in DGPS for k in (4, 8) for n in (20, 50)]
    gens += [(f"null:{kd}:k={k}:N={n}", (lambda kd=kd, k=k, n=n: null_gen(kd, n, k, rng)))
             for kd in NULL_KINDS for k, n in [(3, 10), (5, 10), (8, 20), (12, 50)]]
    gens += [(f"scenario:{s}", (lambda s=s: np.clip(SCENARIOS[s]["gen"](rng), 0, 1))) for s in SCENARIOS]
    total = increasing = 0
    cap = {}
    for _ in range(reps):
        for name, gen in gens:
            X = gen()
            for d in (0.0, 0.01):
                U, P = mars.components(X, d)
                V = U * P
                total += 1
                increasing += mars._ip(P, V) * mars._ip(U, U) - mars._ip(P, U) * mars._ip(U, V) > 0
                if mars.select_gamma(U, P)[0] >= mars.GAMMA_MAX - 1e-9:
                    key = f"{name}:delta={d}"
                    cap[key] = cap.get(key, 0) + 1
    return total, increasing, cap


# ----------------------------------------------------------------------------------------------
# 4) Factorial study with two notions of superiority
# ----------------------------------------------------------------------------------------------
def factorial_study(reps, delta, rng):
    rows = []
    for dgp, k, n in itertools.product([d for d in DGPS if d != "null"], [4, 8], [20, 50]):
        t1, t2 = factorial_truth(dgp, k, rng)
        acc = {m: {"tau_T1": [], "tau_T2": [], "top1_T1": []} for m in ORDER}
        for _ in range(reps):
            X = factorial_gen(dgp, k, n, rng)
            for name, C in procedures(X, delta).items():
                s = C.mean(axis=0)
                acc[name]["tau_T1"].append(kendalltau(-s, t1)[0])
                acc[name]["tau_T2"].append(kendalltau(-s, t2)[0])
                acc[name]["top1_T1"].append(float(np.argmin(s) == np.argmax(t1)))
        rows += [dict(dgp=dgp, k=k, N=n, method=m, **{q: float(np.mean(v)) for q, v in a.items()})
                 for m, a in acc.items()]
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------------------------------
# 5) Real data: 12 kNN-based outlier detectors (Campos et al., 2016), datasets with 3 to 5% outliers
# ----------------------------------------------------------------------------------------------
# Variant per dataset as in Fig. 4 of Campos et al.: normalized, without duplicates, the 5% downsampling (ten versions)
# where it exists, the ten versions of WBC, WDBC and Waveform, and the base versions of Glass, Lymphography_idf and
# Wilt. ALOI is excluded because two methods have no result on it (Campos et al. remove it for the Nemenyi test).
DAMI_VARIANT = {"Annthyroid": "_05", "Arrhythmia": "_05", "Cardiotocography": "_05", "HeartDisease": "_05",
                "Hepatitis": "_05", "InternetAds": "_05", "PageBlocks": "_05", "Parkinson": "_05", "Pima": "_05",
                "SpamBase": "_05", "Stamps": "_05", "Waveform": "", "WBC": "", "WDBC": "", "Glass": "base",
                "Lymphography": "_idf", "Wilt": "_05"}
DAMI_NAMES = {"KNN": "kNN", "KNNW": "kNNW"}


def load_dami(root, measure="ROC AUC", k_rule="best"):
    """Long frame (observation, subject, run, value) from the evaluation tables downloaded by fetch_dami.py.
    k_rule = 'best' takes the best k per method (as in Campos et al.), 'mean' averages over all k."""
    import glob
    import re
    rows = []
    for ds, tag in DAMI_VARIANT.items():
        pat = re.compile(rf"^{ds}_withoutdupl_norm" + ("" if tag == "base" else re.escape(tag)) +
                         r"(_v(\d\d))?\.evaluation\.csv\.gz$")
        files = [f for f in sorted(glob.glob(os.path.join(root, "*", ds, "*.evaluation.csv.gz")))
                 if pat.search(os.path.basename(f))]
        if not files:
            raise FileNotFoundError(f"no evaluation table for {ds}{tag} under {root}")
        for f in files:
            m = pat.search(os.path.basename(f))
            e = pd.read_csv(f).groupby("Algorithm")[measure]
            agg = e.max() if k_rule == "best" else e.mean()
            for alg, v in agg.items():
                rows.append(dict(observation=ds, subject=DAMI_NAMES.get(alg, alg), run=int(m.group(2) or 0),
                                 value=float(v)))
    return pd.DataFrame(rows)


def real_data(root, outdir, perms, color, splits, rng, tag="dami", delta=0.0):
    """delta = 0: the ten versions of a dataset are different random downsamplings (different data, averaged as in
    Campos et al.), not repeated runs of the same experiment, so their spread is not a measurement resolution.
    The resolution estimated from the versions ('auto') is reported as a sensitivity analysis."""
    df = load_dami(root)
    df.to_csv(os.path.join(outdir, "data", f"{tag}.csv"), index=False)
    res = mars.run_analysis(df, os.path.join(outdir, tag), name="Outlier detection", gamma="auto", delta=delta,
                            perms=perms, color_mode="color" if color else "bw", seed=SEED)
    os.makedirs(os.path.join(outdir, "tex"), exist_ok=True)
    for kind in ("std", "mars", "path"):
        shutil.copy(os.path.join(outdir, f"{tag}_{kind}.pdf"), os.path.join(outdir, "tex", f"{tag}_{kind}.pdf"))
    X, names, sd = mars.to_matrix(df)
    d = res["delta"]
    d_versions = mars.resolve_delta("auto", sd)
    U, P = mars.components(X, d)
    m = res["mars"]
    seps = {}
    for lab, M in [("standard", mars.rank_matrix(X)), ("MARS", mars.mars_matrix(X, "auto", d)),
                   ("MARS (delta from versions)", mars.mars_matrix(X, "auto", d_versions))]:
        s_, cd_ = M.mean(axis=0), mars.cd_analytic(M)
        seps[lab] = sorted(f"{names[i]} > {names[j]}" for i in range(len(names)) for j in range(len(names))
                           if s_[j] - s_[i] > cd_)
    with open(os.path.join(outdir, f"{tag}_separations.txt"), "w") as f:
        for lab, v in seps.items():
            f.write(f"{lab} ({len(v)} pairs): " + "; ".join(v) + "\n")
    print(f"{tag}: N={X.shape[0]}, k={X.shape[1]}, delta={d:.4f}, gamma={m['gamma']:.2f}, "
          f"ARE rank/magnitude = {m['are'][0]:.3f}/{m['are'][1]:.3f} (standard ranks: 1/{are_of_ranks(U, P):.3f})")
    print("   ranks:", " ".join(f"{k}={v:.2f}" for k, v in res["standard"]["scores"].sort_values().items()),
          f"CD={res['standard']['cd']:.2f}")
    print("   MARS :", " ".join(f"{k}={v:.2f}" for k, v in m["scores"].sort_values().items()), f"CD={m['cd']:.2f}")

    # reproducibility: disjoint halves of the datasets, and two different downsampled versions of every dataset
    obs = sorted(df.observation.unique())
    piv = df.pivot_table(index=["observation", "run"], columns="subject", values="value")[names]
    versions = {o: sorted(piv.loc[o].index) for o in obs}

    def procs(A):
        return {"Friedman": mars.rank_matrix(A), "Quade": quade(A), "Aligned ranks": aligned_ranks(A),
                "Mean": -A, "MARS": mars.mars_matrix(A, "auto", d),
                "Friedman (delta from versions)": mars.rank_matrix(A, d_versions),
                "MARS (delta from versions)": mars.mars_matrix(A, "auto", d_versions)}
    rep = {p: {"halves": [], "versions": []} for p in procs(X)}
    n = X.shape[0]
    for _ in range(splits):
        idx = rng.permutation(n)
        pick = [rng.choice(versions[o], 2, replace=len(versions[o]) < 2) for o in obs]
        A = np.array([piv.loc[(o, v[0])].values for o, v in zip(obs, pick)])
        B = np.array([piv.loc[(o, v[1])].values for o, v in zip(obs, pick)])
        for part, (L, Rm) in {"halves": (X[idx[: n // 2]], X[idx[n // 2:]]), "versions": (A, B)}.items():
            SA, SB = procs(L), procs(Rm)
            for p in SA:
                rep[p][part].append(kendalltau(SA[p].mean(axis=0), SB[p].mean(axis=0))[0])
    tab = pd.DataFrame({p: {"tau_disjoint_halves": np.mean(v["halves"]), "tau_different_versions": np.mean(v["versions"])}
                        for p, v in rep.items()}).T
    tab.to_csv(os.path.join(outdir, f"{tag}_reproducibility.csv"))
    gaps = X.max(axis=1, keepdims=True) - X
    pd.Series({nm: float((gaps[:, j] > 0.1).mean()) for j, nm in enumerate(names)},
              name="share_of_datasets_with_gap_above_0.1").to_csv(os.path.join(outdir, f"{tag}_failures.csv"))
    pd.Series(dict(N=X.shape[0], k=X.shape[1], delta=d, delta_from_versions=d_versions, gamma=m["gamma"], are_rank=m["are"][0],
                   are_magnitude=m["are"][1], are_magnitude_of_ranks=are_of_ranks(U, P),
                   cd_nemenyi=res["standard"]["cd"], cd_mars=m["cd"])).to_csv(os.path.join(outdir, f"{tag}_summary.csv"))
    # sensitivity: resolution and choice of k
    sens = []
    for dd in (0.0, d_versions / 2, d_versions, 2 * d_versions):
        U2, P2 = mars.components(X, dd)
        g2 = mars.select_gamma(U2, P2)[0]
        sens.append(dict(setting=f"delta={dd:.4f}", gamma=g2, order=" > ".join(np.array(names)[np.argsort((U2 * (1 + g2 * P2)).mean(axis=0))])))
    Xm, nm_m, _ = mars.to_matrix(load_dami(root, k_rule="mean"))
    U3, P3 = mars.components(Xm, d)
    g3 = mars.select_gamma(U3, P3)[0]
    sens.append(dict(setting=f"mean over all k, delta={d:.4f}", gamma=g3,
                     order=" > ".join(np.array(nm_m)[np.argsort((U3 * (1 + g3 * P3)).mean(axis=0))])))
    sens.append(dict(setting="standard ranks, mean over all k", gamma=0.0,
                     order=" > ".join(np.array(nm_m)[np.argsort(mars.rank_matrix(Xm).mean(axis=0))])))
    sens.append(dict(setting="standard ranks (best k)", gamma=0.0,
                     order=" > ".join(np.array(names)[np.argsort(mars.rank_matrix(X).mean(axis=0))])))
    pd.DataFrame(sens).to_csv(os.path.join(outdir, f"{tag}_sensitivity.csv"), index=False)
    print("Reproducibility (Kendall tau between orderings)\n", tab.round(3).to_string())
    print("".join(f"{k} ({len(v)}): {'; '.join(v)}\n" for k, v in seps.items()))
    print(pd.DataFrame(sens).to_string(index=False))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--outdir", default="results")
    ap.add_argument("--delta", type=float, default=0.01, help="equivalence resolution used in the simulations")
    ap.add_argument("--reps", type=int, default=500, help="replicates per scenario (S1 to S8)")
    ap.add_argument("--null-reps", type=int, default=2000)
    ap.add_argument("--factorial-reps", type=int, default=200)
    ap.add_argument("--diag-reps", type=int, default=40)
    ap.add_argument("--perms", type=int, default=10_000)
    ap.add_argument("--dami", default=None, help="folder created by fetch_dami.py (optional)")
    ap.add_argument("--splits", type=int, default=300)
    ap.add_argument("--color", action="store_true")
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--fig-width", type=float, default=None, help="width of every diagram in inches (default 3.2)")
    ap.add_argument("--font-size", type=float, default=None, help="font size of all labels in points (default 9)")
    ap.add_argument("--title-size", type=float, default=None, help="title font size in points (default 9)")
    ap.add_argument("--line-width", type=float, default=None, help="line width in points (default 0.8)")
    a = ap.parse_args()
    mars.set_style(width=a.fig_width, font_size=a.font_size, title_size=a.title_size, line_width=a.line_width)
    if a.quick:
        a.reps, a.null_reps, a.factorial_reps, a.perms, a.splits, a.diag_reps = 50, 100, 20, 500, 20, 4
    os.makedirs(a.outdir, exist_ok=True)
    pd.set_option("display.width", 200)

    print("== Scenario diagrams")
    scenario_figures(a.outdir, a.delta, a.perms, a.color)

    print("\n== Replicate study (share of draws ranking the truly best method first)")
    rep = replicate_study(a.reps, a.delta, np.random.default_rng(SEED + 100))
    rep.to_csv(os.path.join(a.outdir, "replicates.csv"))
    print(rep.round(2).to_string())
    sep = pd.DataFrame([separation_study(a.reps, a.delta, np.random.default_rng(SEED + 150 + j), sid)
                        for j, sid in enumerate(["S6", "S7"])])
    sep.to_csv(os.path.join(a.outdir, "separation.csv"))
    print("Share of draws in which A is separated from B:\n", sep.round(2).to_string())
    tau = order_study(a.reps, a.delta, np.random.default_rng(SEED + 170))
    tau.to_csv(os.path.join(a.outdir, "order_S8.csv"))
    print("S8, Kendall's tau between the estimated and the true order:", tau.round(3).to_dict())

    print("\n== Calibration under H0 (P(any pair separated); nominal 0.05)")
    nul = null_study(a.null_reps, np.random.default_rng(SEED + 200))
    nul.to_csv(os.path.join(a.outdir, "null.csv"), index=False)
    print(nul.round(3).to_string(index=False))

    print("\n== Automatic weight: diagnostics over all simulated families")
    total, inc, cap = selector_diagnostics(a.diag_reps, np.random.default_rng(SEED + 250))
    with open(os.path.join(a.outdir, "selector.txt"), "w") as f:
        f.write(f"matrices={total}\nrho_P_increasing_at_0={inc}\ngamma_at_cap={sum(cap.values())}\n")
        f.writelines(f"cap:{k}={v}\n" for k, v in sorted(cap.items()))
    print(f"{total} matrices; rho_P increasing at 0 in {inc}; gamma_hat at the cap in {sum(cap.values())}: {cap}")

    print("\n== Factorial study (mean over k in {4, 8} and N in {20, 50})")
    fac = factorial_study(a.factorial_reps, a.delta, np.random.default_rng(SEED + 300))
    fac.to_csv(os.path.join(a.outdir, "factorial.csv"), index=False)
    for q in ["tau_T1", "tau_T2", "top1_T1"]:
        print(f"\n{q}\n", fac.groupby(["dgp", "method"])[q].mean().unstack()[ORDER].round(2).to_string())

    if a.dami:
        print("\n== Real data: outlier detection (Campos et al., 2016)")
        real_data(a.dami, a.outdir, a.perms, a.color, a.splits, np.random.default_rng(SEED + 400))


if __name__ == "__main__":
    main()
