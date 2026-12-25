"""Figures and numbers of paper 3, from data/busy_brain.json and data/background_firing.json.

  .venv/bin/python -m experiment.paper3_figures
"""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path("docs/papers/paper3")
BUSY, FIX = (json.loads(Path(f"data/{n}.json").read_text()) for n in ("busy_brain", "background_firing"))
DARK, MID, PALE = "#111111", "#8c8c8c", "#d9d9d9"
plt.rcParams.update({"font.family": "serif", "font.serif": ["cmr10", "DejaVu Serif"], "axes.formatter.use_mathtext": True, "mathtext.fontset": "cm", "font.size": 9,
                     "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 0.7, "pdf.fonttype": 42, "axes.unicode_minus": False})


def save(fig, name):
    for kind in ("pdf", "png"):
        fig.savefig(HERE / f"{name}.{kind}", bbox_inches="tight", dpi=200)
    plt.close(fig)


def reflex():
    names = list(BUSY["run"]["1"])
    label = {"none": "None", "all 1 Hz": "All senses\n1 Hz", "all 5 Hz": "All senses\n5 Hz", "all 20 Hz": "All senses\n20 Hz", "sight 20 Hz": "Light\n20 Hz", "smell 20 Hz": "Smell\n20 Hz", "touch 20 Hz": "Touch\n20 Hz", "stretch 20 Hz": "Joints\n20 Hz"}
    get = lambda n, b, c: np.array([BUSY["run"][s][n][b][c] for s in BUSY["run"]])
    fig, ax = plt.subplots(2, 1, figsize=(6.4, 4.3), sharex=True, height_ratios=(2, 1), gridspec_kw={"hspace": 0.14})
    jit = np.linspace(-0.09, 0.09, 5)
    for i, n in enumerate(names):
        ax[0].plot(i - 0.17 + jit, get(n, "nothing", "MN9"), "o", mfc="white", mec=DARK, ms=4.5, mew=0.8, label="No sugar" if i == 0 else None)
        ax[0].plot(i + 0.17 + jit, get(n, "sugar", "MN9"), "o", color=DARK, ms=4.5, label="Sugar" if i == 0 else None)
        ax[1].bar(i, np.mean([BUSY["run"][s][n]["cells_before"] for s in BUSY["run"]]) / 1000, color=MID, width=0.55)
    ax[0].set_ylabel("MN9 firing (Hz)")
    ax[0].legend(frameon=False, loc="upper right", bbox_to_anchor=(0.4, 1.02))
    ax[1].set_ylabel("Cells firing\nbefore (1000s)")
    ax[1].set_xticks(range(len(names)), [label[n] for n in names])
    ax[1].tick_params(axis="x", length=0)
    fig.align_ylabels(ax)
    save(fig, "fig1_reflex")


def course():
    fig, ax = plt.subplots(1, 2, figsize=(6.4, 2.5), gridspec_kw={"wspace": 0.42})
    t = np.arange(20) * 50 - 175
    for name, colour, text in (("all senses", DARK, "All senses"), ("light alone", MID, "Light alone")):
        for r in BUSY["after_post_hoc"][name].values():
            ax[0].plot(t, np.array(r["cells_per_50ms"]) / 1000, color=colour, lw=0.9)
        ax[0].text(790, 15.3 if name == "all senses" else 0.6, text, ha="right", color=colour)
    ax[0].axvspan(0, 200, color=PALE, lw=0)
    ax[0].text(100, 17.3, "Input on", ha="center", fontsize=8)
    ax[0].set(xlabel="Time from start of input (ms)", ylabel="Cells firing (1000s)", ylim=(-0.4, 18.5), title="a", xlim=(-200, 800))
    t = np.arange(10) * 100 + 50
    second = ax[1].twinx()
    second.spines["right"].set_visible(True)
    for r in BUSY["sugar_off_check"].values():
        ax[1].plot(t, r["MN9_per_100ms"], color=DARK, lw=0.9)
        second.plot(t, np.array(r["cells_per_100ms"]) / 1000, color=MID, lw=0.9)
    ax[1].axvspan(0, 400, color=PALE, lw=0)
    ax[1].text(200, 139, "Sugar on", ha="center", fontsize=8)
    ax[1].text(560, 6, "MN9", color=DARK)
    ax[1].text(720, 107, "Cells", color=MID)
    ax[1].set(xlabel="Time from start of sugar (ms)", ylabel="MN9 firing (Hz)", ylim=(-3, 148), title="b", xlim=(0, 1000))
    second.set_ylabel("Cells firing (1000s)", color=MID)
    second.set_ylim(-0.4, 19.7)
    for a in ax:
        a.title.set(weight="bold", ha="left", position=(0, 1))
    save(fig, "fig2_course")


def fixes():
    fig, ax = plt.subplots(figsize=(4.6, 3.1))
    rows = {**{k: FIX["choose"][k] for k in "ABCD"}, **{k.replace("B at ", "").replace(" mV", ""): v for k, v in FIX["refit"].items()}, **FIX["round3"]}
    ax.axvspan(200, 500, color=PALE, lw=0)
    ax.text(212, 14.2, "calm enough", fontsize=8)
    for k, r in rows.items():
        x = r["settling"]["resting senses"]["cells_after"]
        y = np.mean([v["sugar"]["MN9"] - v["nothing"]["MN9"] for v in r["reflexes"].values()])
        refit = k[0].isdigit()
        ax.plot(x, y, "s" if refit else "o", mfc="white" if refit else DARK, mec=DARK, ms=5, mew=0.8)
        ax.annotate(k, (x, y), xytext=(6, -10 if k in ("D", "0.39", "0.78") else 4), textcoords="offset points", fontsize=8 if refit else 9)
    ax.axhline(0, color=MID, lw=0.6)
    ax.set_xscale("log")
    ax.set_xlim(200, 20000)
    ax.set_xticks([300, 1000, 3000, 10000], ["300", "1,000", "3,000", "10,000"])
    ax.minorticks_off()
    ax.set(xlabel="Cells still firing 300 to 500 ms after the senses stop", ylabel="Rise in MN9 with sugar (Hz)", ylim=(-17, 16.5))
    save(fig, "fig3_fixes")


if __name__ == "__main__":
    reflex(), course(), fixes()
