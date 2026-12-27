"""Generate PDF figures from results/rcaeval_645_results.json."""

from __future__ import annotations

import json
import os
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/mpl_cache")

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

PAPER_DIR = Path(__file__).resolve().parent
RESULTS_PATH = PAPER_DIR.parent / "results" / "rcaeval_645_results.json"
FIG_DIR = PAPER_DIR / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

PDF_META = {"Creator": "", "Producer": "", "CreationDate": None}


def configure_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
            "mathtext.fontset": "stix",
            "font.size": 8.5,
            "axes.titlesize": 8.8,
            "axes.labelsize": 8.3,
            "xtick.labelsize": 8.0,
            "ytick.labelsize": 8.0,
            "legend.fontsize": 8.0,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "axes.linewidth": 0.7,
            "grid.linewidth": 0.45,
            "grid.alpha": 0.35,
        }
    )


def make_fig1_coverage(data: dict) -> Path:
    c90 = data["conformal_alpha_010"]
    suites = ["RE1-OB", "RE1-SS", "RE2-OB", "RE2-SS", "RE1-TT", "RE2-TT"]
    labels = [
        "RE1-OB\n(11)",
        "RE1-SS\n(15)",
        "RE2-OB\n(11)",
        "RE2-SS\n(15)",
        "RE1-TT\n(64)",
        "RE2-TT\n(68)",
    ]

    top1_cov = [100.0 * c90[s]["Point_Top1"]["coverage"] for s in suites]
    uncal_cov = [100.0 * c90[s]["Uncalibrated_Softmax"]["coverage"] for s in suites]
    lac_cov = [100.0 * c90[s]["Split_Conformal_LAC"]["coverage"] for s in suites]
    raps_cov = [100.0 * c90[s]["Split_Conformal_RAPS"]["coverage"] for s in suites]

    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(7.16, 1.90), gridspec_kw={"width_ratios": [1.38, 1.0], "wspace": 0.24}
    )

    x = np.arange(len(suites))
    w = 0.20
    ax1.bar(
        x - 1.5 * w,
        top1_cov,
        width=w,
        color="#94a3b8",
        edgecolor="#475569",
        linewidth=0.5,
        label="Point Top-1",
    )
    ax1.bar(
        x - 0.5 * w,
        uncal_cov,
        width=w,
        color="#f59e0b",
        edgecolor="#92400e",
        linewidth=0.5,
        label="Uncal. Softmax-90",
    )
    ax1.bar(
        x + 0.5 * w,
        lac_cov,
        width=w,
        color="#0f4c81",
        edgecolor="#082f49",
        linewidth=0.5,
        label="Conformal-RCA (LAC)",
    )
    ax1.bar(
        x + 1.5 * w,
        raps_cov,
        width=w,
        color="#0d9488",
        edgecolor="#134e4a",
        linewidth=0.5,
        label="Conformal-RCA (RAPS)",
    )

    ax1.axhline(90.0, color="#dc2626", linestyle="--", linewidth=1.0, label="Target $90\\%$")
    ax1.axhspan(45.0, 90.0, color="#fee2e2", alpha=0.20, zorder=0)

    for idx_tt in (4, 5):
        v = uncal_cov[idx_tt]
        ax1.annotate(
            f"{v:.1f}%",
            xy=(x[idx_tt] - 0.5 * w, v),
            xytext=(x[idx_tt] - 0.55, v - 13.0),
            fontsize=8.0,
            fontweight="bold",
            color="#b91c1c",
            arrowprops={"arrowstyle": "->", "color": "#b91c1c", "lw": 0.7},
        )

    ax1.set_xticks(x)
    ax1.set_xticklabels(labels)
    ax1.set_ylim(48, 118)
    ax1.set_yticks([50, 65, 80, 90, 100])
    ax1.set_ylabel("Empirical Coverage (%)")
    ax1.set_title("(a) Finite-Sample Coverage Across 6 Suites ($\\alpha=0.10$)", pad=4)
    ax1.grid(axis="y", linestyle=":")
    ax1.legend(
        loc="upper center",
        ncol=3,
        frameon=True,
        framealpha=0.95,
        borderpad=0.22,
        handletextpad=0.35,
        columnspacing=0.65,
    )

    ma = data["model_agnostic_wrapping_alpha_010"]
    scorers = ["BARO_FSE24", "MicroRCA_PPR", "NSigma", "Topo_Hybrid"]
    s_names = ["BARO\n(FSE'24)", "MicroRCA\n(PPR)", "NSigma\n(Z-Score)", "Topo-Hyb.\n(Ours)"]
    p1_vals = [100.0 * ma[k]["Point_Top1_coverage_all645"] for k in scorers]
    cp_vals = [100.0 * ma[k]["LAC_90_coverage_all645"] for k in scorers]
    sz_vals = [ma[k]["LAC_90_avg_size_all645"] for k in scorers]

    x2 = np.arange(len(scorers))
    w2 = 0.32
    ax2.bar(
        x2 - w2 / 2,
        p1_vals,
        width=w2,
        color="#cbd5e1",
        edgecolor="#475569",
        linewidth=0.5,
        label="Point Top-1",
    )
    bars_cp = ax2.bar(
        x2 + w2 / 2,
        cp_vals,
        width=w2,
        color="#0f4c81",
        edgecolor="#082f49",
        linewidth=0.5,
        label="+Conformal-RCA",
    )
    ax2.axhline(90.0, color="#dc2626", linestyle="--", linewidth=1.0)
    ax2.set_xticks(x2)
    ax2.set_xticklabels(s_names)
    ax2.set_ylim(48, 118)
    ax2.set_yticks([50, 65, 80, 90, 100])
    ax2.set_ylabel("Coverage on 645 Cases (%)")
    ax2.set_title("(b) Model-Agnostic Wrapping & Set Size", pad=4)
    ax2.grid(axis="y", linestyle=":")

    for idx_b, (rect, sz) in enumerate(zip(bars_cp, sz_vals, strict=True)):
        lbl = f"$|\\mathcal{{C}}|={sz:.2f}$" if idx_b == 0 else f"${sz:.2f}$"
        ax2.text(
            rect.get_x() + rect.get_width() / 2.0,
            rect.get_height() + 1.1,
            lbl,
            ha="center",
            va="bottom",
            fontsize=8.0,
            fontweight="bold",
            color="#0f4c81",
        )

    ax2.legend(
        loc="upper left",
        ncol=2,
        frameon=True,
        framealpha=0.95,
        borderpad=0.22,
        handletextpad=0.35,
        columnspacing=0.6,
    )

    fig.subplots_adjust(left=0.062, right=0.994, bottom=0.20, top=0.88)
    out = FIG_DIR / "fig1_coverage_pareto.pdf"
    fig.savefig(out, format="pdf", metadata=PDF_META)
    plt.close(fig)
    return out


def make_fig2_aci_shift(data: dict) -> Path:
    shift_arch = data["distribution_shift_aci"]["cross_arch_OB215_to_TT215_alpha010"]
    traj = shift_arch["trajectory"]
    steps = np.asarray(traj["steps"], dtype=int)
    cum_aci = 100.0 * np.asarray(traj["cum_aci_coverage"], dtype=float)
    cum_stat = 100.0 * np.asarray(traj["cum_static_coverage"], dtype=float)
    alpha_t = np.asarray(traj["mean_alpha_t"], dtype=float)

    fig, (ax_top, ax_bot) = plt.subplots(
        2, 1, figsize=(3.48, 2.38), gridspec_kw={"height_ratios": [1.28, 1.0], "hspace": 0.54}
    )

    ax_top.plot(steps, cum_aci, color="#0f4c81", linewidth=1.5, label="Online ACI")
    ax_top.plot(steps, cum_stat, color="#d97706", linestyle="-.", linewidth=1.35, label="Static CP")
    ax_top.axhline(90.0, color="#dc2626", linestyle="--", linewidth=0.95, label="Target $90\\%$")
    ax_top.set_xlim(1, len(steps))
    ax_top.set_ylim(42, 96)
    ax_top.set_yticks([50, 70, 90])
    ax_top.set_xlabel("Online Incident $t$ on Train Ticket (64-68 Svcs)", labelpad=1.5)
    ax_top.set_ylabel("Cum. Cov. (%)")
    ax_top.set_title("Zero-Shot Shift: 11-Svc Online Boutique $\\rightarrow$ Train Ticket", pad=3.5)
    ax_top.grid(True, linestyle=":")

    ax_r = ax_top.twinx()
    ax_r.plot(steps, alpha_t, color="#0d9488", linestyle=":", linewidth=1.2, label="Mean $\\alpha_t$")
    ax_r.set_ylabel("$\\alpha_t$", color="#0d9488", labelpad=2)
    ax_r.tick_params(axis="y", colors="#0d9488", labelsize=8.0)
    ax_r.set_ylim(-0.08, 0.115)
    ax_r.set_yticks([0.00, 0.05, 0.10])

    lines1, labels1 = ax_top.get_legend_handles_labels()
    lines2, labels2 = ax_r.get_legend_handles_labels()
    ax_top.legend(
        lines1 + lines2,
        labels1 + labels2,
        loc="lower right",
        ncol=2,
        fontsize=8.0,
        frameon=True,
        framealpha=0.95,
        borderpad=0.20,
        columnspacing=0.55,
        handletextpad=0.35,
    )

    s1 = data["distribution_shift_aci"]["cross_arch_RE1OB_to_RE1TT_alpha010"]
    s2 = data["distribution_shift_aci"]["cross_arch_OB215_to_TT215_alpha010"]
    s3 = data["distribution_shift_aci"]["cross_fault_ALL_resource_to_network_alpha010"]

    regimes = [
        "RE1 $11{\\rightarrow}64$\nArch Shift",
        "All $11{\\rightarrow}68$\nArch Shift",
        "Res${\\rightarrow}$Net\nFault Shift",
    ]
    p1_c = [100.0 * s["Point_Top1"]["coverage"] for s in (s1, s2, s3)]
    st_c = [100.0 * s["Static_Split_Conformal"]["coverage"] for s in (s1, s2, s3)]
    ac_c = [100.0 * s["Online_ACI_Conformal_RCA"]["coverage"] for s in (s1, s2, s3)]

    xb = np.arange(len(regimes))
    wb = 0.24
    ax_bot.bar(xb - wb, p1_c, width=wb, color="#94a3b8", edgecolor="#475569", linewidth=0.5, label="Top-1")
    ax_bot.bar(xb, st_c, width=wb, color="#f59e0b", edgecolor="#92400e", linewidth=0.5, label="Static CP")
    bars_aci = ax_bot.bar(
        xb + wb, ac_c, width=wb, color="#0f4c81", edgecolor="#082f49", linewidth=0.5, label="Online ACI"
    )
    ax_bot.axhline(90.0, color="#dc2626", linestyle="--", linewidth=0.9)
    ax_bot.set_xticks(xb)
    ax_bot.set_xticklabels(regimes)
    ax_bot.set_ylim(42, 130)
    ax_bot.set_yticks([50, 75, 100])
    ax_bot.set_ylabel("Coverage (%)")
    ax_bot.grid(axis="y", linestyle=":")
    for rect, v in zip(bars_aci, ac_c, strict=True):
        ax_bot.text(
            rect.get_x() + rect.get_width() / 2.0,
            v + 1.0,
            f"{v:.1f}%",
            ha="center",
            va="bottom",
            fontsize=8.0,
            fontweight="bold",
            color="#0f4c81",
        )
    ax_bot.legend(
        loc="upper left",
        ncol=3,
        fontsize=8.0,
        frameon=True,
        framealpha=0.95,
        borderpad=0.18,
        columnspacing=0.5,
        handletextpad=0.3,
    )

    fig.subplots_adjust(left=0.145, right=0.865, bottom=0.135, top=0.92)
    out = FIG_DIR / "fig2_aci_shift.pdf"
    fig.savefig(out, format="pdf", metadata=PDF_META)
    plt.close(fig)
    return out


def main() -> None:
    configure_style()
    data = json.loads(RESULTS_PATH.read_text(encoding="utf-8"))
    f1 = make_fig1_coverage(data)
    f2 = make_fig2_aci_shift(data)
    print(f"Saved {f1.name} and {f2.name}")


if __name__ == "__main__":
    main()
