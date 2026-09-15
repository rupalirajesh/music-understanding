"""Figure 1 -- the verdict/measurement profile.

Small multiples, one panel per model: 2AFC (%) on the clean phenomena
(structure + modulation, n=60 pairs/cell) for each evidence format, ordered
verdict-first (F1, F3 | F2, F4, F5, F6), no-audio vs. with-audio.

  scratchpad/v/bin/python experiments/analysis/fig_format_profile.py
  -> paper/fig1_format_profile.pdf + .png
"""
import glob
import json
import sys
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

# Match the paper body (spconf.sty sets \rmdefault{ptm}, i.e. Times).
matplotlib.rcParams["font.family"] = "serif"
matplotlib.rcParams["font.serif"] = ["Times New Roman", "Times", "DejaVu Serif"]
matplotlib.rcParams["mathtext.fontset"] = "stix"  # serif-matching math glyphs (Δ)

EXP = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(EXP / "gpu"))
from score_format_sweep import is_correct  # noqa: E402

CLEAN = ("structure", "modulation")
ORDER = ["F1_verbatim_answer", "F3_prose", "F2_atomic_measure",
         "F4_multifact_report", "F5_multifact_distr", "F6_json"]
TICK = ["F1", "F3", "F2", "F4", "F5", "F6"]
MODELS = [("base_model", "Qwen2.5-Omni"), ("music_flamingo", "Music Flamingo"),
          ("af3", "Audio Flamingo 3"), ("gemini25flash", "Gemini 2.5 Flash"),
          ("gemini36flash", "Gemini 3.6 Flash")]

C_NOAUD, C_AUD = "#2a78d6", "#eb6834"   # dataviz categorical slots 1, 2
INK, MUTE, GRID = "#0b0b0b", "#52514e", "#dcdcd7"


def load():
    acc = defaultdict(lambda: defaultdict(lambda: [0, 0]))  # tag -> (fmt,aud) -> [ok,n]
    per_item = defaultdict(lambda: defaultdict(dict))       # tag -> (fmt,aud,phen,vN) -> {a,b}
    for f in glob.glob(str(EXP / "results/format_sweep/*.json")):
        d = json.load(open(f))
        ph, iid, tag = d["phenom"], d["item"]["item_id"], d["tag"]
        if ph not in CLEAN:
            continue
        for r in d["results"]:
            aud = "audio" if r["with_audio"] else "noaudio"
            per_item[tag][(r["format"], aud, iid)][r["version"]] = \
                is_correct(ph, r["version"], r["raw_response"])
    for tag, cells in per_item.items():
        for (fmt, aud, iid), ab in cells.items():
            if "a" in ab and "b" in ab:
                acc[tag][(fmt, aud)][0] += ab["a"] and ab["b"]
                acc[tag][(fmt, aud)][1] += 1
    return acc


def main():
    acc = load()
    fs = json.load(open(EXP / "paper/format_sweep.json"))

    fig, axes = plt.subplots(1, 5, figsize=(7.1, 2.35), sharey=True)
    x = list(range(len(ORDER)))
    for ax, (tag, name) in zip(axes, MODELS):
        ax.axvspan(-0.5, 1.5, color="#000000", alpha=0.05, lw=0, zorder=0)  # verdict band
        for aud, col, mk, ls, lab in [("noaudio", C_NOAUD, "o", "-", "no audio"),
                                      ("audio", C_AUD, "^", "--", "+ audio")]:
            ys = []
            for fmt in ORDER:
                ok, n = acc[tag].get((fmt, aud), [0, 0])
                ys.append(100 * ok / n if n else None)
            if all(v is None for v in ys):
                continue
            xs = [xi for xi, v in zip(x, ys) if v is not None]
            yv = [v for v in ys if v is not None]
            ax.plot(xs, yv, ls, color=col, lw=1.5, marker=mk, ms=4.5,
                    mec="white", mew=0.6, label=lab, clip_on=False, zorder=3)
        # interp-raw delta (CLEAN cut: structure+modulation)
        d_na = fs["_clean_cut"].get(f"{tag}__noaudio", {})
        d_au = fs["_clean_cut"].get(f"{tag}__audio", {})
        txt = f"$\\Delta${d_na.get('delta_pp', float('nan')):.0f}"
        if d_au:
            txt += f"/{d_au['delta_pp']:.0f}"
        txt += " pp"
        ax.text(0.04, 0.05, txt, transform=ax.transAxes, fontsize=7,
                color=MUTE, ha="left", va="bottom")
        ax.set_title(name, fontsize=8, color=INK, pad=4)
        ax.set_xticks(x)
        ax.set_xticklabels(TICK, fontsize=7, color=MUTE)
        ax.set_xlim(-0.5, len(ORDER) - 0.5)
        ax.set_ylim(0, 100)
        ax.set_yticks([0, 25, 50, 75, 100])
        ax.tick_params(length=0, labelsize=7, colors=MUTE)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        for s in ("left", "bottom"):
            ax.spines[s].set_color(GRID)
        ax.grid(axis="y", color=GRID, lw=0.6)
        ax.set_axisbelow(True)
    axes[0].set_ylabel("minimal-pair 2AFC (%)", fontsize=8, color=INK)

    handles = [Line2D([0], [0], color=C_NOAUD, lw=1.5, marker="o", ms=4.5, mec="white", label="no audio"),
               Line2D([0], [0], color=C_AUD, lw=1.5, ls="--", marker="^", ms=4.5, mec="white", label="+ audio")]
    fig.legend(handles=handles, loc="lower center", ncol=2, frameon=False,
               fontsize=8, bbox_to_anchor=(0.5, -0.03))
    fig.text(0.5, 1.05, "Shaded = verdict formats (F1 stated conclusion, F3 prose).  "
             "F2–F6 = measurement formats.  $\\Delta$ = interpreted−raw 2AFC "
             "(no audio / + audio).",
             fontsize=7, color=MUTE, ha="center")
    fig.text(0.5, 0.985, "F1x wrong-conclusion control = 0% for every model.",
             fontsize=7, color=MUTE, ha="center")
    fig.tight_layout(rect=(0, 0.07, 1, 0.96))
    for ext in ("pdf", "png"):
        fig.savefig(EXP / f"paper/fig1_format_profile.{ext}", dpi=200, bbox_inches="tight")
    print("wrote paper/fig1_format_profile.pdf / .png")


if __name__ == "__main__":
    main()
