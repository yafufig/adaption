"""Figures 2 and 3 of the English preprint (S4, section 4.5), drawn from finished JSON only.

Inputs (read-only, nothing is recomputed):
  ../e11-platonic-kernel.json   (E11: K_N curve, embedders, hidden states, judged R5 kernels, K_key)
  ../h17-prh-vs-lecun.json      (H17: T5 ladder behaviour + kernel shares, hosted judged kernels)
Outputs:
  e11-alignment.png             (Figure 2)
  h17-structure-vs-level.png    (Figure 3)

Choices stated up front (no randomness; no seed needed):
  * Signed family throughout (kernels compared with signed K_ref).
  * "Best hidden state" line in Figure 2 = the single base-model hidden-state kernel (mean pooling, last or
    middle layer, any base in hidden_states.E11a.bases) with the highest mutual-kNN k=5; the same kernel is
    then drawn in the RSA and CKA panels (no per-metric cherry-picking).
  * Figure 2 bottom row: x = parameters of the loaded base model (hidden_states.E11a.bases[*].n_params_B);
    T5-real/perm adapters are placed at their base's size with a small horizontal offset so markers don't hide
    each other. Only the Qwen3.5/3.6 ladder (2B, 4B, 9B, 27B) is shown.
  * Figure 3: x = total parameters from h17 points[*].size_params (MoE: total, not active).
    Left panel has no intervals (the ratio C~bar/C~bar(P4) has no stored interval); right panel shows the
    stored 95% person-bootstrap interval of L.

Run:  .venv/bin/python outputs/topic-search/fresh-fields-and-personality/article-study/figures/make_fig2_fig3.py
"""
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FixedLocator, FuncFormatter, NullLocator

HERE = Path(__file__).resolve().parent
A = HERE.parent
E11 = json.loads((A / "e11-platonic-kernel.json").read_text())
H17 = json.loads((A / "h17-prh-vs-lecun.json").read_text())

# Okabe-Ito based categorical palette (validated with dataviz validate_palette.js: all checks pass;
# green/purple CVD dE 7.6 -> secondary encoding by line style is used for those two).
INK, INK2, GRID = "#1a1a1a", "#595959", "#e8e8e8"
FAM = {"Qwen": "#0072B2", "DeepSeek": "#D55E00", "Gemma": "#E69F00", "GLM": "#CC79A7"}
EMB_C, HS_C, PERM_C = "#009E73", "#56B4E9", "#7F7F7F"

plt.rcParams.update({
    "font.size": 8, "axes.titlesize": 8.5, "axes.labelsize": 8, "xtick.labelsize": 7, "ytick.labelsize": 7,
    "legend.fontsize": 7, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2,
    "ytick.color": INK2, "savefig.dpi": 300,
})

METRICS = (("mknn5", "Mutual-kNN (k = 5)"), ("rsa", "RSA (Spearman)"), ("cka", "Linear CKA"))
HOSTED = (("R5:qwen3.5-397b", "Qwen3.5-397B", "Qwen"), ("R5:deepseek-v4-flash", "DeepSeek-V4-Flash", "DeepSeek"),
          ("R5:gemma-4-31b-it", "Gemma-4-31B", "Gemma"), ("R5:glm-5.2", "GLM-5.2", "GLM"))
EMBEDDERS = (("nli-roberta-large", "nli-roberta-large", "-"), ("qwen3-embedding-0.6b", "Qwen3-Embedding-0.6B", ":"))
LADDER = (("base-Qwen3.5-2B", "t5-2b", "2B"), ("base-Qwen3.5-4B", "t5-4b", "4B"),
          ("base-Qwen3.5-9B", "t5-9b", "9B"), ("base-Qwen3.6-27B", "t5-27b", "27B"))


def style(ax, ygrid=True):
    if ygrid:
        ax.grid(axis="y", color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)


def log_ticks(ax, ticks, labels=None):
    ax.set_xscale("log")
    ax.xaxis.set_major_locator(FixedLocator(ticks))
    ax.xaxis.set_minor_locator(NullLocator())
    if labels is None:
        ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    else:
        ax.set_xticklabels(labels)


# ------------------------------------------------------------------ Figure 2 --------------------------------
def figure2(path):
    L, H = E11["local"], E11["hidden_states"]
    curve = L["E11b"]["curve"]["signed"]
    grid_n = sorted(int(n) for n in curve["mknn5"])
    key = H["K_key"]["K_key_vs_K_ref"]["signed"]
    hs = H["models"]
    bases = H["E11a"]["bases"]

    cand = [f"{b}|{layer}" for b in bases for layer in ("last", "mid")]
    best = max(cand, key=lambda n: hs[n]["signed"]["mknn5"]["value"])
    best_base, best_layer = best.split("|")
    best_label = (f"Best hidden state ({bases[best_base]['base']} base, "
                  f"{'middle' if best_layer == 'mid' else 'last'} layer)")

    fig, axes = plt.subplots(2, 3, figsize=(7.0, 5.6), gridspec_kw={"height_ratios": [1.25, 1]})
    used = {}

    for ax, (m, title) in zip(axes[0], METRICS):
        c = curve[m]
        xs = grid_n
        ax.fill_between(xs, [c[str(n)]["q025"] for n in xs], [c[str(n)]["q975"] for n in xs],
                        color="#d0d0d0", lw=0, zorder=1)
        used["band"] = ax.plot(xs, [c[str(n)]["median"] for n in xs], color=INK, lw=1.4, marker="o", ms=3,
                               zorder=4)[0]
        for mid, lab, fam in HOSTED:
            used[lab] = ax.axhline(hs[mid]["signed"][m]["value"], color=FAM[fam], lw=1.2, zorder=3)
        used["key"] = ax.axhline(key[m]["value"], color=INK, lw=1.3, ls=(0, (5, 2.5)), zorder=3)
        for name, lab, ls in EMBEDDERS:
            used[lab] = ax.axhline(L["models"][name]["signed"][m]["value"], color=EMB_C, lw=1.3, ls=ls, zorder=3)
        used["best"] = ax.axhline(hs[best]["signed"][m]["value"], color=HS_C, lw=1.4, ls="-.", zorder=3)
        log_ticks(ax, [5, 20, 100, 500, 2000])
        ax.xaxis.set_minor_locator(FixedLocator([10, 50, 200]))
        ax.xaxis.set_minor_formatter(FuncFormatter(lambda v, _: ""))
        ax.set_xlim(4, 2600)
        ax.set_ylim(0, 1.0)
        ax.set_title(title, color=INK)
        ax.set_xlabel("N IPIP-4 respondents in $K_N$")
        style(ax)
    axes[0][0].set_ylabel("Similarity to $K_{ref}$")

    roles = (("base", "o", HS_C, 0.0, "Hidden state, base model"),
             ("real", "^", FAM["Qwen"], -0.07, "Hidden state, + T5-real adapter"),
             ("perm", "v", PERM_C, 0.07, "Hidden state, + T5-perm adapter"))
    for ax, (m, title) in zip(axes[1], METRICS):
        xs_all = []
        for role, marker, col, dx, lab in roles:
            xs, ys = [], []
            for base, t5, _ in LADDER:
                size = bases[base]["n_params_B"]
                name = f"{base}|last" if role == "base" else f"{t5}-{role}|last"
                xs.append(size * (10 ** dx))
                ys.append(hs[name]["signed"][m]["value"])
            xs_all += xs
            used[lab] = ax.scatter(xs, ys, s=22, marker=marker, color=col, edgecolor="white", linewidth=0.6,
                                   zorder=4)
        ax.axhline(key[m]["value"], color=INK, lw=1.3, ls=(0, (5, 2.5)), zorder=3)
        sizes = [bases[b]["n_params_B"] for b, _, _ in LADDER]
        log_ticks(ax, sizes, [lab for _, _, lab in LADDER])
        ax.set_xlim(min(sizes) / 1.6, max(sizes) * 1.6)
        ax.set_ylim(min(-0.05, min(hs[f"{b}|last"]["signed"][m]["value"] for b, _, _ in LADDER) - 0.05), 1.0)
        ax.axhline(0, color=INK2, lw=0.5, zorder=2)
        ax.set_xlabel("Base model size (parameters)")
        style(ax)
    axes[1][0].set_ylabel("Similarity to $K_{ref}$\n(last layer)")

    handles = [
        (used["band"], "$K_N$: N IPIP-4 people (median, 95% band, 200 subsamples)"),
        (used["key"], "Scoring-key kernel $K_{key}$ (no respondents)"),
        (used["best"], best_label),
        (used["nli-roberta-large"], "Embedder: nli-roberta-large"),
        (used["Qwen3-Embedding-0.6B"], "Embedder: Qwen3-Embedding-0.6B"),
    ] + [(used[lab], f"Judged kernel: {lab}") for _, lab, _ in HOSTED] + [
        (used[lab], lab) for *_, lab in roles]
    # The band handle: line + grey patch
    from matplotlib.patches import Patch
    handles[0] = ((Patch(color="#d0d0d0", lw=0), used["band"]), handles[0][1])
    fig.legend([h for h, _ in handles], [t for _, t in handles], loc="lower center", ncol=2, frameon=False,
               bbox_to_anchor=(0.5, 0.0), handlelength=2.6, columnspacing=1.5, labelspacing=0.45)
    fig.tight_layout(rect=(0, 0.185, 1, 1), h_pad=1.0, w_pad=0.8)
    fig.savefig(path, dpi=300, facecolor="white")
    plt.close(fig)
    return best


# ------------------------------------------------------------------ Figure 3 --------------------------------
def figure3(path):
    pts = {p["id"]: p for p in H17["points"]}
    t5 = [pts[i] for i in ("t5-2b", "t5-4b", "t5-9b", "t5-27b")]
    hosted = [pts[i] for i in ("gemma-4-31b-it", "deepseek-v4-flash", "qwen3.5-397b", "glm-5.2")]
    hosted_name = {"gemma-4-31b-it": "Gemma-4-31B", "deepseek-v4-flash": "DeepSeek-V4-Flash",
                   "qwen3.5-397b": "Qwen3.5-397B", "glm-5.2": "GLM-5.2"}
    marker = {"Qwen": "o", "Gemma": "s", "DeepSeek": "D", "GLM": "^"}
    B = lambda p: p["size_params"] / 1e9

    fig, (axl, axr) = plt.subplots(1, 2, figsize=(7.0, 3.1), gridspec_kw={"width_ratios": [1.65, 1]})

    xs = [B(p) for p in t5]
    beh = [p["C_tilde_bar_ratio_to_P4"] for p in t5]
    ker = [p["kernel_mknn5_share_of_ceiling"] for p in t5]
    axl.plot(xs, beh, color=FAM["Qwen"], lw=1.4, zorder=2)
    axl.scatter(xs, beh, s=30, marker="o", color=FAM["Qwen"], edgecolor="white", linewidth=0.7, zorder=5)
    axl.plot(xs, ker, color=FAM["Qwen"], lw=1.2, ls=(0, (4, 2)), zorder=2)
    axl.scatter(xs, ker, s=30, marker="o", facecolor="white", edgecolor=FAM["Qwen"], linewidth=1.3, zorder=4)
    for p in hosted:
        axl.scatter([B(p)], [p["kernel_mknn5_share_of_ceiling"]], s=34, marker=marker[p["family"]],
                    facecolor="white", edgecolor=FAM[p["family"]], linewidth=1.4, zorder=4)
    # direct labels
    axl.annotate(r"Behaviour, T5-real: $\bar{\tilde{C}}\,/\,\bar{\tilde{C}}$(P4)", (xs[1], beh[1]),
                 xytext=(4, -11), textcoords="offset points", fontsize=7, color=INK)
    axl.annotate("Hidden-state kernel, T5 base models", (xs[1], ker[1]), xytext=(4, -11),
                 textcoords="offset points", fontsize=7, color=INK)
    offs = {"gemma-4-31b-it": (0, 9, "center"), "deepseek-v4-flash": (-3, -13, "right"),
            "qwen3.5-397b": (0, 9, "center"), "glm-5.2": (2, -13, "center")}
    for p in hosted:
        dx, dy, ha = offs[p["id"]]
        axl.annotate(hosted_name[p["id"]], (B(p), p["kernel_mknn5_share_of_ceiling"]), xytext=(dx, dy),
                     textcoords="offset points", fontsize=6.5, ha=ha, va="center", color=INK)
    axl.text(100, 0.64, "Judged kernels, hosted models\n(prompted pair correlations)", fontsize=7, ha="center",
             color=INK2)
    log_ticks(axl, [2, 5, 10, 20, 50, 100, 200, 500])
    axl.set_xlim(1.6, 1100)
    axl.set_ylim(0, 1.0)
    axl.set_xlabel("Parameters (billions, total; log scale)")
    axl.set_ylabel("Share of human reference")
    axl.set_title("Structure", color=INK)
    style(axl)
    leg = [Line2D([], [], color=FAM["Qwen"], marker="o", ms=5, lw=1.4, mec="white", label="Behaviour (filled)"),
           Line2D([], [], color=FAM["Qwen"], marker="o", ms=5, lw=1.2, ls=(0, (4, 2)), mfc="white",
                  label="Kernel: mutual-kNN k = 5 / ceiling 0.896 (open)")]
    axl.legend(handles=leg, loc="lower right", frameon=False, handlelength=3.2)

    Ls = [p["behaviour_values"]["L"] * 1e3 for p in t5]
    lo = [p["ci95_stored"]["L"][0] * 1e3 for p in t5]
    hi = [p["ci95_stored"]["L"][1] * 1e3 for p in t5]
    axr.axhline(0, color=INK2, lw=0.6, zorder=1)
    axr.vlines(xs, lo, hi, color=FAM["Qwen"], lw=1.3, zorder=2)
    axr.plot(xs, Ls, color=FAM["Qwen"], lw=1.0, alpha=0.6, zorder=2)
    axr.scatter(xs, Ls, s=30, color=FAM["Qwen"], edgecolor="white", linewidth=0.7, zorder=4)
    log_ticks(axr, xs, [f"{p['id'].split('-')[1].upper()}" for p in t5])
    axr.set_xlim(min(xs) / 1.5, max(xs) * 1.5)
    axr.set_xlabel("T5 model size (parameters)")
    axr.set_ylabel(r"Level error L ($\times 10^{-3}$, MSE units)")
    axr.set_title("Level (T5-real, 95% interval)", color=INK)
    style(axr)

    fig.tight_layout(w_pad=1.5)
    fig.savefig(path, dpi=300, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    best = figure2(HERE / "e11-alignment.png")
    figure3(HERE / "h17-structure-vs-level.png")
    H = E11["hidden_states"]
    key = H["K_key"]["K_key_vs_K_ref"]["signed"]
    print("best hidden state:", best, {m: round(H["models"][best]["signed"][m]["value"], 3) for m, _ in METRICS})
    print("K_key:", {m: round(key[m]["value"], 3) for m, _ in METRICS})
    for mid, lab, _ in HOSTED:
        print(lab, {m: round(H["models"][mid]["signed"][m]["value"], 3) for m, _ in METRICS})
    for name, lab, _ in EMBEDDERS:
        print(lab, {m: round(E11["local"]["models"][name]["signed"][m]["value"], 3) for m, _ in METRICS})
    for p in H17["points"]:
        print(p["id"], round(p["size_params"] / 1e9, 2), p.get("C_tilde_bar_ratio_to_P4"),
              round(p["kernel_mknn5_share_of_ceiling"], 3),
              (p.get("behaviour_values") or {}).get("L"), (p.get("ci95_stored") or {}).get("L"))
