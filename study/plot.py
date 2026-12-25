"""Plot the two distinct control cohorts without mixing denominators."""

from pathlib import Path
import sys
import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

mpl.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "svg.fonttype": "path",
        "svg.hashsalt": "study-1",
        "font.size": 10,
        "text.color": "#162f42",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.spines.left": False,
        "axes.spines.bottom": False,
    }
)
root = Path(sys.argv[1])
d = pd.read_csv(root / "reference_sweep.csv").query("stol==0.5")
x = pd.read_csv(root / "baseline_rows.csv").merge(
    pd.read_csv(root / "alloy.csv"),
    on=["file", "sha256", "seed", "all_metals"],
    validate="one_to_one",
)
fig, (a, b) = plt.subplots(
    1, 2, figsize=(12, 4.45), gridspec_kw={"width_ratios": [1.45, 1]}
)
fig.subplots_adjust(left=0.065, right=0.965, wspace=0.48, top=0.78, bottom=0.22)
fig.text(
    0.035,
    0.91,
    "MP-20   /   Novelty and screening diagnostics",
    fontsize=17,
    weight="bold",
)
a.set_title("A    Training copies labeled novel", loc="left", weight="bold", pad=12)
p = d.query("rep==-1")
r = d.query("rep>=0").groupby("rows").false_novel.mean()
a.plot(
    p.rows,
    p.false_novel / 3.2,
    "o-",
    color="#ce552f",
    label="File prefix",
    markersize=5,
)
a.plot(
    r.index, r / 3.2, "s--", color="#13776f", label="Random subset mean", markersize=4
)
a.set_xticks(
    [0, 5000, 10000, 15000, 20000, 27136], ["0", "5k", "10k", "15k", "20k", "27,136"]
)
a.set_yticks(range(0, 101, 25), [str(i) + "%" for i in range(0, 101, 25)])
a.grid(axis="y", alpha=0.22)
a.set_axisbelow(True)
a.set_xlabel("Reference rows", labelpad=8)
a.legend(frameon=False, loc="upper right", fontsize=9)
b.set_title("B    Random substitutions", loc="left", weight="bold", pad=12)
vals = [
    len(x),
    x.valid.sum(),
    x.strict_vun.sum(),
    (x.strict_vun & x.geometry_only).sum(),
    x.joint.sum(),
]
b.barh(
    range(5),
    vals,
    height=0.58,
    color=["#d5e1e7", "#8ea8b6", "#13776f", "#38848a", "#ce552f"],
)
b.set_yticks(range(5), ["Files", "Valid", "Strict VUN", "+ geometry", "+ oxidation"])
b.set_xlim(0, 380)
b.invert_yaxis()
b.set_xticks([])
for i, v in enumerate(vals):
    b.text(v + 7, i, str(v), va="center", weight="bold")
for ax in (a, b):
    ax.tick_params(length=0, pad=6, colors="#405e71")
fig.text(
    0.035,
    0.033,
    "A   320 known copies, 50 random reference orderings.      B   Five batches of 64, full reference. Gates are cumulative.      Both use stol = 0.5.",
    fontsize=9,
    color="#405e71",
)
fig.savefig(sys.argv[2], metadata={"Date": None})
