#!/usr/bin/env python3
"""Build the quantitative figures for the UMA manuscript from the frozen run.

Reads only saved artefacts of hasil_eksperimen/penelitian_revisi_giga_v1.
No model is fitted, resampled, or re-evaluated. Outputs vector PDF, grayscale
safe: families are separated by line style and marker, not by colour.
"""
import json, os, sys
import numpy as np, pandas as pd
import matplotlib
import matplotlib.ticker
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import precision_recall_curve, roc_curve, average_precision_score

RUN = sys.argv[1] if len(sys.argv) > 1 else \
    os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "hasil_eksperimen", "penelitian_revisi_giga_v1")
OUT = sys.argv[2] if len(sys.argv) > 2 else \
    os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "figures")
os.makedirs(OUT, exist_ok=True)

plt.rcParams.update({
    "font.family": "serif", "font.size": 8, "axes.labelsize": 8,
    "axes.titlesize": 8, "legend.fontsize": 6.6, "xtick.labelsize": 7,
    "ytick.labelsize": 7, "lines.linewidth": 1.0, "axes.grid": True,
    "grid.linewidth": 0.3, "grid.alpha": 0.5, "pdf.fonttype": 42,
    "savefig.bbox": "tight", "savefig.pad_inches": 0.01,
})
STYLE = {"RF": ("-", "o", "black"), "XGBoost": ("--", "s", "0.35"), "LR": (":", "^", "0.55")}
FAM = ["RF", "XGBoost", "LR"]
prov = {}
HEUR = os.path.join(os.path.dirname(RUN), "baseline_heuristik_20261208")
hs3 = pd.read_csv(os.path.join(HEUR, "test_scores_h3.csv"))["Heuristic"].to_numpy()
hlock = json.load(open(os.path.join(HEUR, "locked_before_test_h3.json")))["locked"]["Heuristic"]
HSTYLE = ("-.", "D", "0.6")

# ---------------------------------------------------------------- Fig. 2
pred3 = pd.read_csv(os.path.join(RUN, "test_predictions_h3.csv"))
y = pred3["label"].to_numpy()
prev = y.mean()
locked = json.load(open(os.path.join(RUN, "locked_before_test_h3.json")))
prov["h3_n"] = int(len(y)); prov["h3_positives"] = int(y.sum()); prov["h3_prevalence"] = float(prev)

fig, ax = plt.subplots(1, 3, figsize=(7.16, 2.3), layout="constrained")
for f in FAM:
    p, r, _ = precision_recall_curve(y, pred3[f].to_numpy())
    ap = average_precision_score(y, pred3[f].to_numpy())
    ls, mk, c = STYLE[f]
    ax[0].plot(r, p, ls, color=c, label=f"{f} (AP {ap:.5f})")
    prov[f"ap_h3_{f}"] = float(ap)
hp, hr, _ = precision_recall_curve(y, hs3)
ax[0].plot(hr, hp, HSTYLE[0], color=HSTYLE[2], lw=0.9,
           label=f"Heuristic (AP {average_precision_score(y, hs3):.5f})")
hpred = hs3 >= hlock["threshold"]
hop = dict(recall=float(hpred[y == 1].mean()), precision=float(y[hpred].mean()),
           fpr=float(hpred[y == 0].mean()))
prov["op_h3_Heuristic"] = hop; prov["ap_h3_Heuristic"] = float(average_precision_score(y, hs3))
ax[0].plot([hop["recall"]], [hop["precision"]], HSTYLE[1], color=HSTYLE[2], ms=4.0, mfc="white", mew=1.0, zorder=5)
ax[0].axhline(prev, ls=(0, (6, 2)), color="0.45", lw=0.9)
ax[0].text(0.985, prev + 0.011, f"prevalence floor {prev:.5f}", fontsize=6.3,
           ha="right", va="bottom", color="black",
           bbox=dict(fc="white", ec="none", alpha=0.8, pad=0.8))
for f in FAM:
    th = locked["thresholds"][f]["threshold"]
    pred = pred3[f].to_numpy() >= th
    rec = pred[y == 1].mean(); prc = y[pred].mean()
    ls, mk, c = STYLE[f]
    ax[0].plot([rec], [prc], mk, color=c, ms=5.0, mfc="white", mew=1.1, zorder=5)
    prov[f"op_h3_{f}"] = {"threshold": float(th), "recall": float(rec), "precision": float(prc),
                          "fpr": float(pred[y == 0].mean()),
                          "alarms_per_1000": float(pred.mean() * 1000)}
ax[0].annotate("open markers:\nlocked operating points",
               xy=(0.579, 0.0606), xytext=(0.30, 0.185), fontsize=6.2,
               arrowprops=dict(arrowstyle="->", lw=0.5, color="black"))
ax[0].set_xlabel("Recall (stock–day)"); ax[0].set_ylabel("Precision")
ax[0].set_xlim(0, 1); ax[0].set_ylim(0, 0.35)
ax[0].legend(loc="upper right", frameon=False)
ax[0].set_title("(a) Precision–recall")

for f in FAM:
    fpr, tpr, _ = roc_curve(y, pred3[f].to_numpy())
    ls, mk, c = STYLE[f]
    ax[1].plot(fpr * 100, tpr * 100, ls, color=c, label=f)
hf, ht, _ = roc_curve(y, hs3)
ax[1].plot(hf * 100, ht * 100, HSTYLE[0], color=HSTYLE[2], lw=0.9, label="Heuristic")
ax[1].plot([hop["fpr"] * 100], [hop["recall"] * 100], HSTYLE[1], color=HSTYLE[2], ms=4.0, mfc="white", mew=1.0, zorder=5)
ax[1].axvline(5.0, color="black", lw=0.8, ls=(0, (4, 2)))
ax[1].text(4.4, 97, "FPR cap 5%", fontsize=6.3, rotation=90, va="top", ha="right")
for f in FAM:
    o = prov[f"op_h3_{f}"]
    ls, mk, c = STYLE[f]
    ax[1].plot([o["fpr"] * 100], [o["recall"] * 100], mk, color=c, ms=5.0, mfc="white",
               mew=1.1, zorder=5)
ax[1].annotate("all four exceed\nthe cap on test",
               xy=(7.0, 59.5), xytext=(9.0, 84), fontsize=6.2,
               arrowprops=dict(arrowstyle="->", lw=0.5, color="black"))
ax[1].set_xlabel("False-positive rate (%)"); ax[1].set_ylabel("Recall (%)")
ax[1].set_xlim(0, 25); ax[1].set_ylim(0, 100)
ax[1].legend(loc="lower right", frameon=False)
ax[1].set_title("(b) Operating trade-off")
figop, axc = fig, ax[2]

# ---------------------------------------------------------------- Fig. 3
tm = pd.read_csv(os.path.join(RUN, "test_metrics.csv"))
ens = tm[tm["seed"].astype(str) == "ensemble"]
ci = pd.read_csv(os.path.join(RUN, "paired_block_ci.csv"))
fig, ax = plt.subplots(1, 2, figsize=(7.16, 2.45))
hs = [1, 3, 5]; w = 0.26
for i, f in enumerate(FAM):
    vals = [float(ens[(ens.horizon == h) & (ens.family == f)]["ap"].iloc[0]) for h in hs]
    ax[0].bar(np.arange(len(hs)) + (i - 1) * w, vals, w, label=f,
              color={"RF": "0.25", "XGBoost": "0.55", "LR": "0.82"}[f], edgecolor="black", lw=0.5)
    prov[f"ap_by_h_{f}"] = dict(zip(map(str, hs), map(float, vals)))
pv = [float(ens[(ens.horizon == h) & (ens.family == "RF")]["prevalence"].iloc[0]) for h in hs]
ax[0].hlines(pv, np.arange(len(hs)) - 0.42, np.arange(len(hs)) + 0.42, colors="black", linestyles="--", lw=0.9,
              label="prevalence floor")  # per horizon; no line joins different targets
prov["prevalence_by_h"] = dict(zip(map(str, hs), map(float, pv)))
nb = {h: int(ci[(ci.horizon == h) & (ci.nominal_block_sessions == 20)]["positive_blocks"].iloc[0])
      for h in hs}
prov["positive_blocks"] = {str(k): v for k, v in nb.items()}
ax[0].set_xticks(np.arange(len(hs)))
ax[0].tick_params(axis="x", labelsize=6.6)
ax[0].set_xticklabels([f"$h={h}$\n({nb[h]} pos. blocks)" for h in hs])
ax[0].set_ylabel("Average precision (test)")
ax[0].set_ylim(0, 0.135)
ax[0].legend(loc="upper center", frameon=False, ncol=4, columnspacing=0.9,
             handlelength=1.4, bbox_to_anchor=(0.5, 1.02))
ax[0].set_title("(a) Ranking by horizon")
ax[0].annotate("below the 10-block\nadequacy requirement", xy=(2.0, 0.0935),
               xytext=(1.03, 0.1065), fontsize=6.3, ha="left",
               arrowprops=dict(arrowstyle="->", lw=0.5, color="black"))

bs = pd.read_csv(os.path.join(RUN, "bootstrap_h3_block20.csv"))["delta_ap"].to_numpy()
row = ci[(ci.horizon == 3) & (ci.nominal_block_sessions == 20)].iloc[0]
ax[1].hist(bs, bins=44, color="0.72", edgecolor="black", lw=0.35)
ax[1].axvline(0.0, color="black", lw=1.1)
ax[1].axvline(float(row.delta_ap), color="black", lw=1.0, ls="--")
for v in (float(row.ci_low), float(row.ci_high)):
    ax[1].axvline(v, color="black", lw=0.8, ls=":")
ax[1].set_xlabel("$\\Delta$AP = XGBoost $-$ RF, $h=3$ (2,000 resamples)")
ax[1].set_ylabel("Replicates")
ax[1].xaxis.set_major_locator(matplotlib.ticker.MultipleLocator(0.01))
ax[1].set_ylim(0, 165)
ax[1].set_title("(b) Paired block bootstrap")
ax[1].text(0.025, 0.97, f"point {row.delta_ap:.5f}\n95% CI [{row.ci_low:.5f}, {row.ci_high:.5f}]\n"
           f"{(bs > 0).mean() * 100:.1f}% of replicates > 0\ndashed: point   dotted: CI   solid: zero",
           transform=ax[1].transAxes, va="top", fontsize=6.3,
           bbox=dict(fc="white", ec="none", alpha=0.85, pad=1.2))
prov["bootstrap_h3_block20"] = {"n": int(bs.size), "delta_ap": float(row.delta_ap),
                                "ci_low": float(row.ci_low), "ci_high": float(row.ci_high),
                                "share_above_zero": float((bs > 0).mean()),
                                "n_blocks": int(row.n_blocks)}
fig.savefig(os.path.join(OUT, "fig_horizon_ci.pdf")); plt.close(fig)

# ------------------------------------------------- Fig. 2(c), lead time
dat, lab = [], []
for f in ("RF", "XGBoost"):
    e = pd.read_csv(os.path.join(RUN, f"episodes_h3_{f}.csv"))
    d = e.loc[e["detected"].astype(str).str.lower() == "true", "lead_sessions"].astype(float).to_numpy()
    dat.append(d); lab.append(f"{f}: {d.size}/{len(e)}, mean {d.mean():.2f}")
    prov[f"lead_h3_{f}"] = {"detected": int(d.size), "eligible": int(len(e)),
                            "mean_lead": float(d.mean())}
axc.hist(dat, bins=np.arange(0.5, 4.5, 1.0), label=lab,
         color=["0.25", "0.68"], edgecolor="black", lw=0.5)
axc.set_xticks([1, 2, 3]); axc.set_ylim(0, 76)
axc.set_xlabel("Lead time of first warning (sess.)")
axc.set_ylabel("Detected episodes")
axc.legend(loc="upper left", frameon=False, fontsize=6.0)
axc.set_title("(c) Lead time of detections")
figop.savefig(os.path.join(OUT, "fig_operating.pdf")); plt.close(figop)

json.dump(prov, open(os.path.join(OUT, "figure_provenance.json"), "w"), indent=2, sort_keys=True)
print("OK figures:", sorted(f for f in os.listdir(OUT) if f.endswith(".pdf")))

# ---------------------------------------------------------------- Fig. 4 (monthly alert volume and FPR)
PREV = os.path.join(os.path.dirname(RUN), "analisis_prevalensi_20261208")
ARCH = os.path.join(os.path.dirname(os.path.dirname(RUN)), "baseline_p09", "data_expanded", "processed", "uma_archive.csv")
arch = pd.read_csv(ARCH, parse_dates=["uma_date"])
months = pd.period_range("2024-01", "2026-09", freq="M")
cnt = arch.groupby(arch.uma_date.dt.to_period("M")).size().reindex(months, fill_value=0)
mon = pd.read_csv(os.path.join(PREV, "bulanan_h3.csv")).set_index("month")
x = np.arange(len(months))
figm, axm = plt.subplots(figsize=(3.5, 1.7), layout="constrained")
axm.bar(x, cnt.to_numpy(), color="0.82", edgecolor="0.5", lw=0.3, width=0.8, label="IDX UMA announcements")
axm.set_ylabel("UMA per month")
axm.set_ylim(0, 100)
ax2 = axm.twinx(); ax2.grid(False)
xi = [months.get_loc(pd.Period(m, "M")) for m in mon.index]
ax2.plot(xi, mon["fpr_RF"] * 100, "-o", color="black", ms=2.2, lw=0.9, label="RF FPR")
ax2.plot(xi, mon["fpr_Heuristic"] * 100, "-.D", color="0.45", ms=2.0, lw=0.8, label="Heuristic FPR")
ax2.hlines(5, 11.5, len(months) - 0.4, color="black", lw=0.6, ls=(0, (4, 2)))
ax2.text(len(months) - 0.6, 5.3, "5% cap", fontsize=5.8, va="bottom", ha="right")
ax2.set_ylabel("Monthly FPR (%)"); ax2.set_ylim(0, 16)
for b in (12, 18):
    axm.axvline(b - 0.5, color="black", lw=0.5)
for lo, hi_, name in ((0, 12, "train"), (12, 18, "val."), (18, len(months), "test")):
    axm.text((lo + hi_ - 1) / 2, 95, name, ha="center", va="top", fontsize=6.5)
ticks = [i for i, m in enumerate(months) if m.month in (1, 7)]
axm.set_xticks(ticks, [months[i].strftime("%b\n%Y") for i in ticks])
axm.set_xlim(-0.6, len(months) - 0.4)
h1, l1 = axm.get_legend_handles_labels(); h2, l2 = ax2.get_legend_handles_labels()
ax2.legend(h1 + h2, l1 + l2, loc="upper left", bbox_to_anchor=(0.0, 0.88), frameon=False, fontsize=6.0)
prov["monthly_counts_2024_2026"] = {str(k): int(v) for k, v in cnt.items()}
figm.savefig(os.path.join(OUT, "fig_monthly.pdf")); plt.close(figm)
json.dump(prov, open(os.path.join(OUT, "figure_provenance.json"), "w"), indent=1)
print("OK fig_monthly")
