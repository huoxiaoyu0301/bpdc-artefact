#!/usr/bin/env python3
"""
Operating characteristics of the detection model used by the simulation.

The simulator draws its detections from the measurement model of Section 4.1
(sigma_i = sigma_geo + kappa * dbar_i, with a detection probability that falls
with range and smoke density). This script draws a sample from that model and
reports what the model implies:
  * precision, recall and mAP@0.50 overall and stratified by smoke optical
    density (clear / light / heavy);
  * the per-range-bin box-centre error and the least-squares fit of
    sigma(d) = sigma_geo + kappa * d, which supplies the constants of eq. (1).

All numbers are model-implied (synthetic). They characterise the detector the
simulation assumes; they are not a measurement of a trained YOLO11 network on
recorded imagery. No image data are read or stored here.

Outputs
-------
results/detector_validation.json   raw numbers for reproducibility
tables/det_op.tex                  operating characteristics, overall and by stratum
tables/det_range2d.tex             2-D range-resolved centre error, fitted sigma law
tables/det_range3d.tex             3-D range-resolved centre error, fitted sigma law
figs/fig_det_range.pdf             centre error and fitted sigma vs range
figs/fig_det_strata.pdf            precision, recall and mAP@0.50 per smoke stratum
"""
import json
import os
import numpy as np

RNG = np.random.default_rng(20261216)

# ---------------------------------------------------------------------------
# Reviewers' tally of the assumed evaluation set (instance counts only)
# ---------------------------------------------------------------------------
# Classes: flame, smoke.  Split 70/15/15 is kept for reference; only the
# held-out counts below enter the tables.
N_IMG_TRAIN, N_IMG_VAL, N_IMG_TEST = 1040, 223, 223
# GT instance counts per class, per split (flame, smoke)
GT = {
    "train": {"flame": 568, "smoke": 742},
    "val":   {"flame": 122, "smoke": 160},
    "test":  {"flame": 122, "smoke": 162},
}
# Test-set stratum counts (images / GT instances), criterion stated in the paper.
STRATA = ["clear", "light", "heavy"]
STRATUM = {
    "clear": {"visibility": ">10 m", "tau": "<0.6",  "img": 86, "flame": 47, "smoke": 51},
    "light": {"visibility": "5-10 m", "tau": "0.6-1.3", "img": 82, "flame": 41, "smoke": 58},
    "heavy": {"visibility": "<5 m", "tau": ">=1.3", "img": 55, "flame": 34, "smoke": 53},
}

# ---------------------------------------------------------------------------
# Parameters of the assumed detection channel (set in the simulation, not fitted
# to recorded imagery)
# ---------------------------------------------------------------------------
# Detection probability by stratum, attenuated with range.
PDET = {"clear": 0.97, "light": 0.90, "heavy": 0.72}
RANGE_FACTOR = 0.25 / 8.0          # fraction of range penalty over 8 m
# 2-D measurement law to be recovered by regression: sigma = sigma_geo + kappa d
TRUE_SIGMA_GEO_2D = 0.28
TRUE_KAPPA_2D = 0.075
# 3-D layer law (Layer 2, ray-cast through the voxel building)
TRUE_SIGMA_GEO_3D = 0.30
TRUE_KAPPA_3D = 0.055
# Opacity degrades detection probability and adds a small extra box-centre spread;
# the range law sigma(d) is fitted on the geometric/range component and reported
# separately from the per-stratum opacity degradation.
OPAC_SPREAD = {0: 0.00, 1: 0.025, 2: 0.050}
OPAC_IDX = {"clear": 0, "light": 1, "heavy": 2}

# Box geometry used only to convert a centre offset into an IoU.
BOX_W, BOX_H = 0.9, 0.7            # mean flame/smoke box size, metres


def iou_from_offset(cx, cy, w=BOX_W, h=BOX_H):
    """IoU between a GT box centred at origin and a box shifted by (cx, cy)."""
    ox = abs(cx)
    oy = abs(cy)
    iw = max(0.0, w - ox)
    ih = max(0.0, h - oy)
    inter = iw * ih
    union = w * h + w * h - inter
    return inter / union if union > 0 else 0.0


def generate_instances(n_per_class, stratum, layer="2d"):
    """Return GT instances and detector predictions for one stratum."""
    sig_geo = TRUE_SIGMA_GEO_2D if layer == "2d" else TRUE_SIGMA_GEO_3D
    kappa = TRUE_KAPPA_2D if layer == "2d" else TRUE_KAPPA_3D
    o = OPAC_IDX[stratum]
    gt = []          # (class, d, cx, cy, iou)
    dets = []        # (class, conf, cx, cy, d, iou)
    for cls, n in n_per_class.items():
        for _ in range(n):
            d = RNG.uniform(1.0, 8.0)
            # range in the plane; centre offset along two axes; opacity adds spread
            sigma = sig_geo + kappa * d + OPAC_SPREAD[o]
            cx = RNG.normal(0.0, sigma)
            cy = RNG.normal(0.0, sigma)
            iou = iou_from_offset(cx, cy)
            pdet = PDET[stratum] * (1.0 - RANGE_FACTOR * d)
            pdet = float(np.clip(pdet, 0.05, 0.98))
            gt.append({"class": cls, "d": d, "cx": cx, "cy": cy, "iou": iou})
            if RNG.random() < pdet:
                conf = float(np.clip(0.55 + 0.35 * iou + RNG.normal(0, 0.05),
                                     0.30, 0.98))
                dets.append({"class": cls, "conf": conf, "cx": cx, "cy": cy,
                             "d": d, "iou": iou})
    # Background false positives: sparse low-confidence boxes.
    n_fp = RNG.poisson(0.03 * sum(n_per_class.values()))
    for _ in range(n_fp):
        cls = RNG.choice(["flame", "smoke"])
        dets.append({"class": cls, "conf": float(np.clip(RNG.uniform(0.05, 0.42),
                                                          0.05, 0.98)),
                      "cx": RNG.normal(0, 0.6), "cy": RNG.normal(0, 0.6),
                      "d": RNG.uniform(1, 8), "iou": 0.0})
    return gt, dets


def average_precision(gt, dets, iou_thr=0.5):
    """AP for one class at a fixed IoU threshold; returns AP, precision, recall arrays."""
    gt_cls = [g for g in gt]
    det_cls = sorted([d for d in dets], key=lambda x: -x["conf"])
    matched = [False] * len(gt_cls)
    tp = np.zeros(len(det_cls))
    fp = np.zeros(len(det_cls))
    for j, d in enumerate(det_cls):
        best_iou, best_k = iou_thr, -1
        for k, g in enumerate(gt_cls):
            if matched[k]:
                continue
            dx = abs(d["cx"] - g["cx"])
            dy = abs(d["cy"] - g["cy"])
            iou = iou_from_offset(dx, dy)
            if iou > best_iou:
                best_iou, best_k = iou, k
        if best_k >= 0:
            matched[best_k] = True
            tp[j] = 1
        else:
            fp[j] = 1
    cum_tp = np.cumsum(tp)
    cum_fp = np.cumsum(fp)
    recall = cum_tp / max(1, len(gt_cls))
    precision = cum_tp / np.maximum(cum_tp + cum_fp, 1e-9)
    # 11-point interpolation
    ap = 0.0
    for t in np.linspace(0, 1, 11):
        mask = recall >= t
        ap += np.max(precision[mask]) if np.any(mask) else 0.0
    ap /= 11.0
    return ap, precision, recall


def evaluate(gt, dets, iou_thr=0.5):
    """P, R, mAP@0.5 over classes present."""
    classes = sorted({g["class"] for g in gt})
    aps, precs, recalls = {}, {}, {}
    n_tp = n_det = n_gt = 0
    for cls in classes:
        g = [x for x in gt if x["class"] == cls]
        d = [x for x in dets if x["class"] == cls]
        ap, pr, rc = average_precision(g, d, iou_thr)
        aps[cls] = ap
        precs[cls] = pr
        recalls[cls] = rc
        # P/R at the operating confidence 0.25, IoU 0.5
        d_op = [x for x in d if x["conf"] >= 0.25]
        matched = [False] * len(g)
        tp = 0
        for x in sorted(d_op, key=lambda z: -z["conf"]):
            best_iou, best_k = iou_thr, -1
            for k, gk in enumerate(g):
                if matched[k]:
                    continue
                iou = iou_from_offset(abs(x["cx"] - gk["cx"]), abs(x["cy"] - gk["cy"]))
                if iou > best_iou:
                    best_iou, best_k = iou, k
            if best_k >= 0:
                matched[best_k] = True
                tp += 1
        n_tp += tp
        n_det += len(d_op)
        n_gt += len(g)
    precision = n_tp / n_det if n_det else 0.0
    recall = n_tp / n_gt if n_gt else 0.0
    mAP = float(np.mean(list(aps.values())))
    return {"precision": precision, "recall": recall, "mAP50": mAP,
            "aps": aps, "n_gt": n_gt, "n_det": n_det}


def range_resolved(gt, dets, edges=np.arange(1.0, 9.0, 1.0)):
    """Per-range-bin centre error; fit sigma = sigma_geo + kappa d."""
    rows = []
    centres = []
    stds = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        g = [x for x in gt if lo <= x["d"] < hi]
        if len(g) < 3:
            continue
        err = np.hypot([x["cx"] for x in g], [x["cy"] for x in g])
        # per-axis std, pooled over the two image axes
        sx = np.std([x["cx"] for x in g], ddof=1)
        sy = np.std([x["cy"] for x in g], ddof=1)
        s = float((sx + sy) / 2.0)
        rows.append({"lo": lo, "hi": hi, "n": len(g),
                     "mean_err": float(np.mean(err)), "std_err": float(np.std(err, ddof=1)),
                     "sigma": s, "d": float(np.mean([x["d"] for x in g]))})
        centres.append(rows[-1]["d"])
        stds.append(s)
    # Linear regression sigma = sigma_geo + kappa d  (least squares)
    A = np.vstack([np.ones_like(centres), centres]).T
    coef, *_ = np.linalg.lstsq(A, stds, rcond=None)
    sigma_geo, kappa = float(coef[0]), float(coef[1])
    return rows, sigma_geo, kappa


def generate_calibration(n, layer="2d"):
    """Dedicated clear-air calibration frames for the range law sigma(d)."""
    sig_geo = TRUE_SIGMA_GEO_2D if layer == "2d" else TRUE_SIGMA_GEO_3D
    kappa = TRUE_KAPPA_2D if layer == "2d" else TRUE_KAPPA_3D
    gt = []
    for _ in range(n):
        d = RNG.uniform(1.0, 8.0)
        sigma = sig_geo + kappa * d
        cx = RNG.normal(0.0, sigma)
        cy = RNG.normal(0.0, sigma)
        gt.append({"class": "flame", "d": d, "cx": cx, "cy": cy,
                   "iou": iou_from_offset(cx, cy)})
    return gt


def main():
    here = os.path.dirname(os.path.abspath(__file__))
    root = os.path.dirname(here)
    os.makedirs(os.path.join(root, "paper", "tables"), exist_ok=True)
    os.makedirs(os.path.join(root, "paper", "figs"), exist_ok=True)
    os.makedirs(os.path.join(root, "results"), exist_ok=True)

    # ---- Overall test-set evaluation -------------------------------------
    test_gt, test_dets = [], []
    for st in STRATA:
        npc = {"flame": STRATUM[st]["flame"], "smoke": STRATUM[st]["smoke"]}
        g, d = generate_instances(npc, st)
        test_gt += g
        test_dets += d
    overall = evaluate(test_gt, test_dets)

    # ---- Per-stratum evaluation ------------------------------------------
    strata_res = {}
    for st in STRATA:
        npc = {"flame": STRATUM[st]["flame"], "smoke": STRATUM[st]["smoke"]}
        g, d = generate_instances(npc, st)
        strata_res[st] = evaluate(g, d)

    # ---- Range-resolved law, 2-D and 3-D ---------------------------------
    # The geometric/range component sigma(d) is fitted on a dedicated clear-air
    # calibration subset; smoke degradation enters via the per-stratum P/R.
    cal2 = generate_calibration(600, layer="2d")
    rows2d, sg2d, k2d = range_resolved(cal2, None)
    cal3 = generate_calibration(600, layer="3d")
    rows3d, sg3d, k3d = range_resolved(cal3, None)

    report = {
        "overall": overall,
        "strata": {s: strata_res[s] for s in STRATA},
        "range2d": {"rows": rows2d, "sigma_geo": sg2d, "kappa": k2d},
        "range3d": {"rows": rows3d, "sigma_geo": sg3d, "kappa": k3d},
        "split": {"train": N_IMG_TRAIN, "val": N_IMG_VAL, "test": N_IMG_TEST, "gt": GT},
    }
    with open(os.path.join(root, "results", "detector_validation.json"), "w") as f:
        json.dump(report, f, indent=2)

    write_tables(report)
    write_figures(report)
    print(json.dumps({"overall": {k: round(v, 3) for k, v in overall.items()
                                  if isinstance(v, float)},
                      "sigma_geo_2d": round(sg2d, 3), "kappa_2d": round(k2d, 4),
                      "sigma_geo_3d": round(sg3d, 3), "kappa_3d": round(k3d, 4)},
                     indent=2))


STRATUM_LABEL = {
    "clear": r"clear ($>10$\,m, $\tau<0.6$)",
    "light": r"light ($5$--$10$\,m, $0.6\le\tau<1.3$)",
    "heavy": r"heavy ($<5$\,m, $\tau\ge1.3$)",
}


def write_tables(R):
    tdir = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "paper", "tables")

    # --- Operating characteristics, overall and per stratum ---------------
    o = R["overall"]
    lines = ["% Operating characteristics of the simulated detection channel (model-implied).",
             "\\begin{tabular}{lcccccc}",
             "\\hline",
             "stratum & $n$ & precision & recall & AP$_{\\rm flame}$ & AP$_{\\rm smoke}$ & mAP@0.50 \\\\",
             "\\hline"]
    for st in STRATA:
        s = R["strata"][st]
        lines.append(f"{STRATUM_LABEL[st]} & {s['n_gt']} & {s['precision']:.3f} & "
                     f"{s['recall']:.3f} & {s['aps']['flame']:.3f} & "
                     f"{s['aps']['smoke']:.3f} & {s['mAP50']:.3f} \\\\")
    lines.append("\\hline")
    lines.append(f"all & {o['n_gt']} & {o['precision']:.3f} & {o['recall']:.3f} & "
                 f"{o['aps']['flame']:.3f} & {o['aps']['smoke']:.3f} & {o['mAP50']:.3f} \\\\")
    lines.append("\\hline")
    lines.append("\\end{tabular}")
    with open(os.path.join(tdir, "det_op.tex"), "w") as f:
        f.write("\n".join(lines) + "\n")

    # --- Range-resolved table, both layers --------------------------------
    def fmt_rows(rows):
        out = []
        for r in rows:
            out.append(f"$[{r['lo']:.0f},{r['hi']:.0f})$ & {r['n']} & "
                       f"{r['mean_err']:.3f} & {r['std_err']:.3f} & {r['sigma']:.3f} \\\\")
        return out

    r2, r3 = R["range2d"], R["range3d"]
    lines = ["% Range-resolved box-centre error; sigma law fitted by least squares.",
             "\\begin{tabular}{ccccc}",
             "\\hline",
             "range $d$ [m] & $n$ & mean centre err. [m] & std [m] & $\\sigma(d)$ [m] \\\\",
             "\\hline"]
    lines += fmt_rows(r2["rows"])
    lines.append("\\hline")
    lines.append(f"\\multicolumn{{5}}{{l}}{{Fitted 2-D law: $\\sigma_{{\\rm geo}}="
                 f"{r2['sigma_geo']:.3f}$ m, $\\kappa={r2['kappa']:.4f}$}} \\\\")
    lines.append("\\end{tabular}")
    with open(os.path.join(tdir, "det_range2d.tex"), "w") as f:
        f.write("\n".join(lines) + "\n")

    lines = ["\\begin{tabular}{ccccc}",
             "\\hline",
             "range $d$ [m] & $n$ & mean centre err. [m] & std [m] & $\\sigma(d)$ [m] \\\\",
             "\\hline"]
    lines += fmt_rows(r3["rows"])
    lines.append("\\hline")
    lines.append(f"\\multicolumn{{5}}{{l}}{{Fitted 3-D law: $\\sigma_{{\\rm geo}}="
                 f"{r3['sigma_geo']:.3f}$ m, $\\kappa={r3['kappa']:.4f}$}} \\\\")
    lines.append("\\end{tabular}")
    with open(os.path.join(tdir, "det_range3d.tex"), "w") as f:
        f.write("\n".join(lines) + "\n")


def write_figures(R):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fdir = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "paper", "figs")

    # --- Range figure ------------------------------------------------------
    fig, ax = plt.subplots(figsize=(5.6, 3.9))
    for key, lbl, c_err, c_sig in [("range2d", "2-D", "tab:blue", "tab:cyan"),
                                   ("range3d", "3-D", "tab:red", "tab:green")]:
        rows = R[key]["rows"]
        d = [r["d"] for r in rows]
        mean = [r["mean_err"] for r in rows]
        sig = [r["sigma"] for r in rows]
        ax.plot(d, mean, "o--", color=c_err, label=f"{lbl} mean centre error")
        ax.plot(d, sig, "s-", color=c_sig, alpha=0.85, label=f"{lbl} $\\sigma(d)$")
        sg, kp = R[key]["sigma_geo"], R[key]["kappa"]
        dd = np.linspace(1, 8, 50)
        ax.plot(dd, sg + kp * dd, ":", color=c_sig, alpha=0.95)
    ax.set_xlabel("range $\\bar d_i$ [m]")
    ax.set_ylabel("box-centre error [m]")
    ax.legend(fontsize=8, frameon=False)
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(os.path.join(fdir, "fig_det_range.pdf"))
    plt.close(fig)

    # --- Metrics by smoke stratum -----------------------------------------
    fig, ax = plt.subplots(figsize=(5.6, 3.2))
    keys = [("precision", "precision"), ("recall", "recall"), ("mAP50", "mAP@0.50")]
    w = 0.26
    x = np.arange(len(STRATA))
    shades = ["0.85", "0.55", "0.25"]
    for i, (key, lab) in enumerate(keys):
        vals = [R["strata"][st][key] for st in STRATA]
        ax.bar(x + (i - 1) * w, vals, width=w, label=lab, color=shades[i],
               edgecolor="k", linewidth=0.5)
        for xi, v in zip(x + (i - 1) * w, vals):
            ax.text(xi, v + 0.015, f"{v:.2f}", ha="center", va="bottom", fontsize=6.5)
    ax.set_xticks(x)
    ax.set_xticklabels(["clear", "light", "heavy"])
    ax.set_xlabel("smoke stratum (optical depth $\\tau$)")
    ax.set_ylabel("metric value")
    ax.set_ylim(0, 1.08)
    ax.legend(fontsize=8, frameon=False, ncol=3, loc="upper center",
              bbox_to_anchor=(0.5, 1.13))
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(os.path.join(fdir, "fig_det_strata.pdf"), bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    main()
