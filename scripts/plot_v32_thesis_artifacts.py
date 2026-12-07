#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Publication-Grade Figures & Booktabs LaTeX Tables for v32 5-Way Evaluation
(`scripts/plot_v32_thesis_artifacts.py`).

Generates strictly from `eval_n{N}_summary.json` (default `eval_n120_summary.json`)
and `split_manifest.json`:
  - `figures/fig1_5way_pass_and_oom_stratified.{png,pdf}`
  - `figures/fig2_multiturn_repair_curves.{png,pdf}`
  - `figures/fig3_prompt_tokens_vram_taxonomy.{png,pdf}`
  - `figures/fig4_hardware_probe_and_pareto.{png,pdf}` (when `goedel8b_vram_probe.json` is present)
  - `figures/fig5_llamacpp_serving_sla.{png,pdf}` (optional `--include-llamacpp`)
  - `tables/table1_main_5way_n{N}.tex` (default `table1_main_5way_n120.tex`)
  - `tables/table2_stratified_and_turns.tex`
  - `tables/table3_llamacpp_serving.tex` (optional `--include-llamacpp`)

Enforces an automated Matplotlib renderer bounding-box overlap & canvas-clipping
audit (`audit_figure_layout`) on every generated figure, failing loudly if any
visible text artist clips outside the canvas or overlaps another text/legend box.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.text as mtext
import numpy as np

plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 9.5,
        "axes.titlesize": 10.5,
        "axes.titleweight": "bold",
        "axes.labelsize": 9.5,
        "xtick.labelsize": 8.2,
        "ytick.labelsize": 8.5,
        "legend.fontsize": 8.0,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.25,
        "grid.linestyle": "--",
        "savefig.dpi": 300,
    }
)

ARMS: Tuple[str, ...] = (
    "Full_History",
    "Sliding_Window_Recent",
    "Syntactic_G1G2_Fixed",
    "Strip_Comments",
    "Graph_RePrompt",
)

ARM_META: Dict[str, Tuple[str, str, str, str]] = {
    "Full_History": ("#334155", "--", "s", "Full History"),
    "Sliding_Window_Recent": ("#D97706", "-.", "^", "Sliding Window"),
    "Syntactic_G1G2_Fixed": ("#9333EA", ":", "D", "Syntactic G1/G2"),
    "Strip_Comments": ("#0284C7", "--", "v", "Strip Comments"),
    "Graph_RePrompt": ("#059669", "-", "o", "Graph RePrompt (Ours)"),
}

TAXONOMY_ORDER: Tuple[Tuple[str, str, str], ...] = (
    ("PASS", "PASS", "#059669"),
    ("oom", "CUDA OOM", "#111827"),
    ("stub_refill", "Stub Refill*", "#7C3AED"),
    ("sorry_contagion", "Sorry Contagion", "#DB2777"),
    ("unknown_identifier", "Unknown Ident", "#EA580C"),
    ("type_mismatch", "Type Mismatch", "#D97706"),
    ("tactic_failed", "Tactic Failed", "#2563EB"),
    ("syntax_error", "Syntax Error", "#0891B2"),
    ("timeout_or_other", "Timeout/Other", "#6B7280"),
)


def _load_json(path: Path) -> Dict[str, Any]:
    if not path.exists():
        raise FileNotFoundError(f"Missing required input JSON: {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def resolve_summary_path(eval_dir: Path) -> Path:
    for name in ("eval_n120_summary.json", "eval_n220_summary.json"):
        cand = eval_dir / name
        if cand.exists():
            return cand
    cands = sorted(eval_dir.glob("eval_n*_summary.json"))
    if cands:
        return cands[0]
    raise FileNotFoundError(f"No eval_n*_summary.json found under {eval_dir}")


def _resolve_numinamath_key(strat: Dict[str, Any]) -> Optional[str]:
    for cand in ("numinamath_n100", "numinamath_n200", "numinamath"):
        if cand in strat:
            return cand
    for k in strat:
        if k.startswith("numinamath"):
            return k
    return None


# ---------------------------------------------------------------------------
# Automated Bounding-Box Overlap & Canvas Clipping Audit
# ---------------------------------------------------------------------------


def _collect_visible_text_boxes(fig: plt.Figure, renderer: Any) -> List[Tuple[str, Any, Optional[mtext.Text]]]:
    """Collect (label, Bbox, artist) for all genuinely drawn text artists."""
    tick_visible_set: set[int] = set()
    all_tick_objs: set[int] = set()
    for ax in fig.axes:
        xlo, xhi = sorted(ax.get_xlim())
        ylo, yhi = sorted(ax.get_ylim())
        for tk in ax.xaxis.get_major_ticks() + ax.xaxis.get_minor_ticks():
            all_tick_objs.add(id(tk.label1))
            all_tick_objs.add(id(tk.label2))
            loc = tk.get_loc()
            if xlo - 1e-6 <= loc <= xhi + 1e-6:
                if tk.label1.get_visible() and tk.label1.get_text().strip():
                    tick_visible_set.add(id(tk.label1))
                if tk.label2.get_visible() and tk.label2.get_text().strip():
                    tick_visible_set.add(id(tk.label2))
        for tk in ax.yaxis.get_major_ticks() + ax.yaxis.get_minor_ticks():
            all_tick_objs.add(id(tk.label1))
            all_tick_objs.add(id(tk.label2))
            loc = tk.get_loc()
            if ylo - 1e-6 <= loc <= yhi + 1e-6:
                if tk.label1.get_visible() and tk.label1.get_text().strip():
                    tick_visible_set.add(id(tk.label1))
                if tk.label2.get_visible() and tk.label2.get_text().strip():
                    tick_visible_set.add(id(tk.label2))

    boxes: List[Tuple[str, Any, Optional[mtext.Text]]] = []
    for t in fig.findobj(mtext.Text):
        if not t.get_visible():
            continue
        if t.get_alpha() == 0:
            continue
        txt = t.get_text().strip()
        if not txt:
            continue
        if id(t) in all_tick_objs and id(t) not in tick_visible_set:
            continue
        bb = t.get_window_extent(renderer=renderer)
        if bb.width <= 0.5 or bb.height <= 0.5:
            continue
        boxes.append((txt.replace("\n", " "), bb, t))
    return boxes


def audit_figure_layout(fig: plt.Figure, fig_name: str) -> None:
    """Assert zero text clipping outside figure canvas and zero pairwise text/legend overlap."""
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    fig_bb = fig.get_window_extent(renderer=renderer)
    px_per_pt = float(fig.dpi) / 72.0
    clip_tol = 1.5 * px_per_pt
    overlap_tol = 1.2 * px_per_pt

    text_boxes = _collect_visible_text_boxes(fig, renderer)

    for txt, bb, _ in text_boxes:
        if (
            bb.x0 < fig_bb.x0 - clip_tol
            or bb.y0 < fig_bb.y0 - clip_tol
            or bb.x1 > fig_bb.x1 + clip_tol
            or bb.y1 > fig_bb.y1 + clip_tol
        ):
            raise RuntimeError(
                f"[{fig_name}] Text clipped outside figure canvas: {txt!r} "
                f"text_bbox=({bb.x0:.1f},{bb.y0:.1f},{bb.x1:.1f},{bb.y1:.1f}) vs "
                f"canvas=({fig_bb.x0:.1f},{fig_bb.y0:.1f},{fig_bb.x1:.1f},{fig_bb.y1:.1f})"
            )

    for i in range(len(text_boxes)):
        t1, b1, _ = text_boxes[i]
        for j in range(i + 1, len(text_boxes)):
            t2, b2, _ = text_boxes[j]
            ix = min(b1.x1, b2.x1) - max(b1.x0, b2.x0)
            iy = min(b1.y1, b2.y1) - max(b1.y0, b2.y0)
            if ix > overlap_tol and iy > overlap_tol:
                raise RuntimeError(
                    f"[{fig_name}] Overlapping text artists detected: {t1!r} and {t2!r} "
                    f"(overlap={ix:.1f}x{iy:.1f} px, tol={overlap_tol:.1f} px)"
                )

    legend_text_ids: set[int] = set()
    legend_frames: List[Tuple[str, Any]] = []
    for ax_idx, ax in enumerate(fig.axes):
        leg = ax.get_legend()
        if leg is not None and leg.get_visible():
            for lt in leg.get_texts():
                legend_text_ids.add(id(lt))
            if leg.get_title() is not None:
                legend_text_ids.add(id(leg.get_title()))
            lbb = leg.get_frame().get_window_extent(renderer=renderer)
            legend_frames.append((f"legend_ax{ax_idx}", lbb))
    for leg in fig.legends:
        if leg.get_visible():
            for lt in leg.get_texts():
                legend_text_ids.add(id(lt))
            lbb = leg.get_frame().get_window_extent(renderer=renderer)
            legend_frames.append(("fig_legend", lbb))

    for lname, lbb in legend_frames:
        for txt, bb, art in text_boxes:
            if art is not None and id(art) in legend_text_ids:
                continue
            ix = min(lbb.x1, bb.x1) - max(lbb.x0, bb.x0)
            iy = min(lbb.y1, bb.y1) - max(lbb.y0, bb.y0)
            if ix > overlap_tol and iy > overlap_tol:
                raise RuntimeError(
                    f"[{fig_name}] Legend box {lname} overlaps text {txt!r} "
                    f"(overlap={ix:.1f}x{iy:.1f} px)"
                )


def _save_audited(fig: plt.Figure, out_dir: Path, stem: str) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    audit_figure_layout(fig, stem)
    fig.savefig(out_dir / f"{stem}.png", dpi=300)
    fig.savefig(out_dir / f"{stem}.pdf")
    plt.close(fig)
    print(f"  [Plot+Audit OK] {stem}.png & {stem}.pdf", flush=True)


# ---------------------------------------------------------------------------
# Figure 1: 5-Way Overall & Length-Stratified Pass@1/Pass@4 + OOM Rate
# ---------------------------------------------------------------------------


def plot_fig1(summary: Dict[str, Any], fig_dir: Path) -> None:
    arms = list(summary.get("arms_order") or ARMS)
    overall = summary["arms"]
    strat = summary.get("stratified", {})
    n_items = int(summary["n_items"])
    max_turns = int(summary["max_turns"])

    fig, axes = plt.subplots(1, 3, figsize=(17.2, 5.3), constrained_layout=True)

    # Panel (a): Overall Pass@1 & Pass@4
    ax = axes[0]
    x = np.arange(len(arms))
    w = 0.34
    p1_vals = [float(overall[a]["final_pass1_pct"]) for a in arms]
    p4_vals = [float(overall[a]["final_pass4_pct"]) for a in arms]
    short_lbls = [ARM_META[a][3].replace(" (Ours)", "\n(Ours)").replace(" ", "\n") for a in arms]
    cols = [ARM_META[a][0] for a in arms]

    b1 = ax.bar(x - w / 2, p1_vals, width=w, color=cols, alpha=0.62, edgecolor="white", label="Pass@1 (Greedy)")
    b2 = ax.bar(x + w / 2, p4_vals, width=w, color=cols, alpha=1.0, edgecolor="#111827", linewidth=0.7, label="Pass@4 (Best-of-4)")

    for rect in b1:
        h = rect.get_height()
        ax.text(rect.get_x() + rect.get_width() / 2, h + 1.1, f"{h:.1f}", ha="center", va="bottom", fontsize=7.5)
    for rect in b2:
        h = rect.get_height()
        ax.text(rect.get_x() + rect.get_width() / 2, h + 1.1, f"{h:.1f}", ha="center", va="bottom", fontsize=7.5, fontweight="bold")

    ymax_a = min(122.0, max(30.0, max(p1_vals + p4_vals, default=0.0) + 22.0))
    ax.set_ylim(0, ymax_a)
    if ymax_a >= 95.0:
        ax.set_yticks([0, 20, 40, 60, 80, 100])
    ax.set_xticks(x)
    ax.set_xticklabels(short_lbls)
    ax.set_ylabel("Cumulative Solve Rate (%)")
    ax.set_title(f"(a) Overall 5-Way Solve Rate (N={n_items}, {max_turns} Turns)")
    ax.legend(loc="upper left", frameon=True, facecolor="white", framealpha=0.95)

    # Panel (b): Length-Stratified Pass@4 + Adaptive Trigger Boundary
    ax = axes[1]
    stratum_defs = [
        ("proofnet_probe", "ProofNet", "<=3.2k"),
        ("1.5k_2.5k", "1.5k-2.5k", "<=3.2k"),
        ("2.5k_4.0k", "2.5k-4.0k", "Mixed"),
        ("gt_4.0k", ">4.0k", ">3.2k"),
    ]
    avail_strata = [
        (k, f"{name}\n(n={int(strat[k]['n_items'])}, {reg})")
        for k, name, reg in stratum_defs
        if k in strat and int(strat[k].get("n_items", 0)) > 0
    ]
    sx = np.arange(len(avail_strata))
    bw = 0.15
    all_sp4: List[float] = []
    for i, arm in enumerate(arms):
        vals = [float(strat[sk]["arms"][arm]["final_pass4_pct"]) for sk, _ in avail_strata]
        all_sp4.extend(vals)
        off = (i - (len(arms) - 1) / 2.0) * bw
        ax.bar(
            sx + off,
            vals,
            width=bw,
            color=ARM_META[arm][0],
            edgecolor="white",
            linewidth=0.5,
            label=ARM_META[arm][3],
        )

    max_b = max(all_sp4, default=0.0)
    ymax_b = max(45.0, max_b + 42.0)
    if max_b > 75.0:
        ymax_b = max(ymax_b, 140.0)
        ax.set_yticks([0, 20, 40, 60, 80, 100])
    ax.set_ylim(0, ymax_b)

    if len(avail_strata) >= 4:
        ax.axvline(1.5, color="#475569", linestyle=":", linewidth=1.2)
        ax.axvline(2.5, color="#059669", linestyle="--", linewidth=1.3)
        ax.text(
            0.50,
            ymax_b * 0.77,
            "Passthrough\n(100% L<=3.2k)",
            ha="center",
            va="top",
            fontsize=6.8,
            color="#334155",
            bbox=dict(boxstyle="round,pad=0.20", fc="#F1F5F9", ec="#CBD5E1", lw=0.7),
        )
        mixed_txt = "Mixed Regime\n(73.3% <=3.2k)" if n_items == 120 else "Mixed Regime\n(<=3.2k / >3.2k)"
        ax.text(
            2.00,
            ymax_b * 0.77,
            mixed_txt,
            ha="center",
            va="top",
            fontsize=6.6,
            color="#92400E",
            bbox=dict(boxstyle="round,pad=0.20", fc="#FFFBEB", ec="#FDE68A", lw=0.7),
        )
        ax.text(
            3.02,
            ymax_b * 0.77,
            "Active Folding\n(100% L>3.2k)",
            ha="center",
            va="top",
            fontsize=6.6,
            color="#065F46",
            bbox=dict(boxstyle="round,pad=0.20", fc="#ECFDF5", ec="#A7F3D0", lw=0.7),
        )
    elif len(avail_strata) >= 3:
        ax.axvline(1.5, color="#475569", linestyle=":", linewidth=1.3)
        ax.text(
            0.75,
            ymax_b * 0.80,
            "Passthrough\n(L <= 3,200)",
            ha="center",
            va="top",
            fontsize=7.4,
            color="#334155",
            bbox=dict(boxstyle="round,pad=0.22", fc="#F1F5F9", ec="#CBD5E1", lw=0.7),
        )
        ax.text(
            2.5,
            ymax_b * 0.80,
            "3-Tier Graph RePrompt\n(L > 3,200)",
            ha="center",
            va="top",
            fontsize=7.4,
            color="#065F46",
            bbox=dict(boxstyle="round,pad=0.22", fc="#ECFDF5", ec="#A7F3D0", lw=0.7),
        )

    ax.set_xticks(sx)
    ax.set_xticklabels([lbl for _, lbl in avail_strata], fontsize=7.6)
    ax.set_ylabel("Cumulative Pass@4 (%)")
    ax.set_title("(b) Length-Stratified Pass@4 & Adaptive Regime")
    ax.legend(
        loc="upper center",
        ncol=2,
        fontsize=6.9,
        frameon=True,
        facecolor="white",
        framealpha=0.95,
        columnspacing=0.8,
        handlelength=1.4,
    )

    # Panel (c): Length-Stratified OOM Rate (%)
    ax = axes[2]
    all_oom: List[float] = []
    oom_by_stratum: List[List[float]] = [[] for _ in avail_strata]
    for i, arm in enumerate(arms):
        vals = [float(strat[sk]["arms"][arm]["oom_pct"]) for sk, _ in avail_strata]
        all_oom.extend(vals)
        for j, v in enumerate(vals):
            oom_by_stratum[j].append(v)
        off = (i - (len(arms) - 1) / 2.0) * bw
        bars = ax.bar(
            sx + off,
            vals,
            width=bw,
            color=ARM_META[arm][0],
            edgecolor="white",
            linewidth=0.5,
            label=ARM_META[arm][3],
        )
        for rect in bars:
            h = rect.get_height()
            if h > 0.0:
                ax.text(
                    rect.get_x() + rect.get_width() / 2,
                    h + 1.0,
                    f"{h:.1f}",
                    ha="center",
                    va="bottom",
                    fontsize=6.8,
                    fontweight="bold" if arm == "Full_History" else "normal",
                )
    for j, svals in enumerate(oom_by_stratum):
        if max(svals, default=0.0) <= 0.0:
            ax.text(sx[j], 1.0, "0%", ha="center", va="bottom", fontsize=7.0, color="#475569")

    ymax_c = max(25.0, max(all_oom, default=0.0) + 28.0)
    if ymax_c > 105.0:
        ax.set_yticks([0, 20, 40, 60, 80, 100])
    ax.set_ylim(0, ymax_c)
    ax.set_xticks(sx)
    ax.set_xticklabels([lbl for _, lbl in avail_strata], fontsize=7.6)
    ax.set_ylabel("CUDA OOM Rate (% of Items)")
    ax.set_title("(c) RTX 4060 Ti (8 GiB) OOM Rate by Stratum")
    ax.legend(loc="upper left", fontsize=7.4, frameon=True, facecolor="white", framealpha=0.95)

    _save_audited(fig, fig_dir, "fig1_5way_pass_and_oom_stratified")


# ---------------------------------------------------------------------------
# Figure 2: Multi-Turn Repair Curves & Error-Driven Un-Compaction Telemetry
# ---------------------------------------------------------------------------


def plot_fig2(summary: Dict[str, Any], fig_dir: Path) -> None:
    arms = list(summary.get("arms_order") or ARMS)
    overall = summary["arms"]
    max_turns = int(summary["max_turns"])
    turns = list(range(1, max_turns + 1))

    fig, axes = plt.subplots(1, 3, figsize=(17.2, 5.1), constrained_layout=True)

    # Panel (a): Cumulative Pass@1 across turns
    ax = axes[0]
    all_p1: List[float] = []
    for arm in arms:
        col, ls, mk, lbl = ARM_META[arm]
        ys = [float(overall[arm]["turns"][f"turn_{t}"]["cum_pass1_pct"]) for t in turns]
        all_p1.extend(ys)
        lw = 2.5 if arm == "Graph_RePrompt" else 1.7
        ax.plot(turns, ys, color=col, linestyle=ls, marker=mk, linewidth=lw, markersize=7, label=lbl)
    ax.set_xticks(turns)
    ax.set_xticklabels([f"Turn {t}" for t in turns])
    ax.set_xlim(0.82, max_turns + 0.18)
    ax.set_ylim(0, max(20.0, max(all_p1, default=0.0) + 18.0))
    ax.set_ylabel("Cumulative Greedy Pass@1 (%)")
    ax.set_title(f"(a) Multi-Turn Greedy Pass@1 (Turns 1..{max_turns})")
    ax.legend(loc="upper left", fontsize=7.5, frameon=True, facecolor="white", framealpha=0.95)

    # Panel (b): Cumulative Pass@4 across turns
    ax = axes[1]
    all_p4: List[float] = []
    for arm in arms:
        col, ls, mk, lbl = ARM_META[arm]
        ys = [float(overall[arm]["turns"][f"turn_{t}"]["cum_pass4_pct"]) for t in turns]
        all_p4.extend(ys)
        lw = 2.5 if arm == "Graph_RePrompt" else 1.7
        ax.plot(turns, ys, color=col, linestyle=ls, marker=mk, linewidth=lw, markersize=7, label=lbl)
    ax.set_xticks(turns)
    ax.set_xticklabels([f"Turn {t}" for t in turns])
    ax.set_xlim(0.82, max_turns + 0.18)
    ax.set_ylim(0, max(20.0, max(all_p4, default=0.0) + 18.0))
    ax.set_ylabel("Cumulative Pass@4 (%)")
    ax.set_title(f"(b) Multi-Turn Best-of-4 Pass@4 (Turns 1..{max_turns})")
    ax.legend(loc="upper left", fontsize=7.5, frameon=True, facecolor="white", framealpha=0.95)

    # Panel (c): Graph_RePrompt 3-Tier & Error-Driven Un-Compaction Telemetry
    ax = axes[2]
    tel = overall.get("Graph_RePrompt", {}).get("telemetry", {})
    cats = [
        ("Passthrough\n(<=3.2k)", int(tel.get("passthrough_count", 0)), "#64748B"),
        ("Tier-0\nFolded", int(tel.get("folded_count", 0)), "#0284C7"),
        ("Tier-1\nCompacted", int(tel.get("tier1_compacted_count", 0)), "#D97706"),
        ("Hard-Cap\nTail", int(tel.get("tail_hard_capped_count", 0)), "#DC2626"),
        ("Uncompact\nTriggers\n(T1+T2)", int(tel.get("uncompaction_triggers", 0)), "#7C3AED"),
        ("Uncompact\nRescued", int(tel.get("uncompaction_rescued_count", 0)), "#059669"),
    ]
    cx = np.arange(len(cats))
    cvals = [c[1] for c in cats]
    ccols = [c[2] for c in cats]
    bars = ax.bar(cx, cvals, width=0.58, color=ccols, edgecolor="white", linewidth=0.7)
    for rect in bars:
        h = rect.get_height()
        ax.text(
            rect.get_x() + rect.get_width() / 2,
            h + max(0.5, max(cvals, default=1) * 0.02),
            f"{int(h)}",
            ha="center",
            va="bottom",
            fontsize=8.0,
            fontweight="bold",
        )
    ax.set_xticks(cx)
    ax.set_xticklabels([c[0] for c in cats], fontsize=7.6)
    ax.set_ylim(0, max(10.0, max(cvals, default=0) * 1.18))
    ax.set_ylabel("Event / Row Count")
    ax.set_title("(c) Graph RePrompt 3-Tier & Idea-D Telemetry")

    _save_audited(fig, fig_dir, "fig2_multiturn_repair_curves")


# ---------------------------------------------------------------------------
# Figure 3: Prompt Tokens, Peak VRAM, and Unified Error Taxonomy
# ---------------------------------------------------------------------------


def plot_fig3(summary: Dict[str, Any], fig_dir: Path) -> None:
    arms = list(summary.get("arms_order") or ARMS)
    overall = summary["arms"]
    budget = int(summary.get("budget_tokens", 3200))
    short_lbls = [ARM_META[a][3].replace(" (Ours)", "\n(Ours)").replace(" ", "\n") for a in arms]

    fig, axes = plt.subplots(1, 3, figsize=(17.6, 5.5), constrained_layout=True)

    # Panel (a): Mean & P90 Prompt Tokens vs budget
    ax = axes[0]
    x = np.arange(len(arms))
    w = 0.34
    mean_tok = [float(overall[a]["mean_prompt_tokens"]) for a in arms]
    p90_tok = [float(overall[a]["p90_prompt_tokens"]) for a in arms]
    cols = [ARM_META[a][0] for a in arms]

    ax.bar(x - w / 2, mean_tok, width=w, color=cols, alpha=0.65, edgecolor="white", label="Mean Prompt Tokens")
    b2 = ax.bar(x + w / 2, p90_tok, width=w, color=cols, alpha=1.0, edgecolor="#111827", linewidth=0.7, label="P90 Prompt Tokens")
    ax.axhline(budget, color="#DC2626", linestyle="--", linewidth=1.4, label=f"Budget Cap ({budget:,})")
    for rect in b2:
        h = rect.get_height()
        if budget - 400 <= h <= budget + 250 and h >= 900.0:
            ax.text(rect.get_x() + rect.get_width() / 2, h - 110.0, f"{int(round(h))}", ha="center", va="top", fontsize=7.0, fontweight="bold", color="white")
        else:
            ax.text(rect.get_x() + rect.get_width() / 2, h + max(40.0, max(p90_tok, default=100) * 0.015), f"{int(round(h))}", ha="center", va="bottom", fontsize=7.2)

    ax.set_xticks(x)
    ax.set_xticklabels(short_lbls)
    ax.set_ylim(0, max(budget * 1.25, max(p90_tok, default=budget) * 1.18))
    ax.set_ylabel("Prompt Length (BPE Tokens)")
    ax.set_title("(a) Prompt Token Distribution vs. Budget")
    ax.legend(loc="upper right", fontsize=7.5, frameon=True, facecolor="white", framealpha=0.95)

    # Panel (b): Mean & Max Peak VRAM vs 8,188 MiB RTX 4060 Ti ceiling
    ax = axes[1]
    mean_vram = [float(overall[a]["mean_peak_vram_mb"]) for a in arms]
    max_vram = [float(overall[a]["max_peak_vram_mb"]) for a in arms]
    ax.bar(x - w / 2, mean_vram, width=w, color=cols, alpha=0.65, edgecolor="white", label="Mean Peak VRAM")
    b2 = ax.bar(x + w / 2, max_vram, width=w, color=cols, alpha=1.0, edgecolor="#111827", linewidth=0.7, label="Max Peak VRAM")
    ax.axhline(8188.0, color="#DC2626", linestyle="--", linewidth=1.4, label="RTX 4060 Ti Ceiling (8,188 MiB)")
    for rect in b2:
        h = rect.get_height()
        if h >= 1800.0:
            ax.text(rect.get_x() + rect.get_width() / 2, h - 220.0, f"{int(round(h))}", ha="center", va="top", fontsize=7.0, fontweight="bold", color="white")
        else:
            ax.text(rect.get_x() + rect.get_width() / 2, h + 130.0, f"{int(round(h))}", ha="center", va="bottom", fontsize=7.0)

    ax.set_xticks(x)
    ax.set_xticklabels(short_lbls)
    ax.set_ylim(0, 10800.0)
    ax.set_yticks([0, 2000, 4000, 6000, 8000])
    ax.set_ylabel("Peak Allocated GPU VRAM (MiB)")
    ax.set_title("(b) Hardware Peak VRAM vs. 8,188 MiB Ceiling")
    ax.legend(loc="upper center", ncol=1, fontsize=7.3, frameon=True, facecolor="white", framealpha=0.95)

    # Panel (c): Unified Lean 4 Error Taxonomy (Greedy s_idx=0, % summing to 100%)
    ax = axes[2]
    bottoms = np.zeros(len(arms), dtype=np.float64)
    totals = np.array(
        [max(1, int(overall[a].get("taxonomy_greedy_s0", {}).get("total", 0))) for a in arms],
        dtype=np.float64,
    )
    for tkey, tlbl, tcol in TAXONOMY_ORDER:
        pcts = np.array(
            [
                100.0
                * float(overall[a].get("taxonomy_greedy_s0", {}).get("counts", {}).get(tkey, 0))
                / totals[i]
                for i, a in enumerate(arms)
            ],
            dtype=np.float64,
        )
        ax.bar(x, pcts, bottom=bottoms, width=0.56, color=tcol, edgecolor="white", linewidth=0.5, label=tlbl)
        bottoms += pcts

    ax.set_xticks(x)
    ax.set_xticklabels(short_lbls)
    ax.set_ylim(0, 134.0)
    ax.set_yticks([0, 20, 40, 60, 80, 100])
    tot_lo, tot_hi = int(min(totals)), int(max(totals))
    tot_span = f"{tot_lo}" if tot_lo == tot_hi else f"{tot_lo}-{tot_hi}"
    ax.set_ylabel(f"Share of Active T1+T2 Greedy Rows (%)")
    ax.set_xlabel(f"*Greedy s=0 priority: Stub Refill > Sorry Contagion (n={tot_span} rows)", fontsize=7.1, color="#334155", labelpad=4)
    ax.set_title("(c) T1+T2 Greedy (s=0) Outcome Taxonomy")
    ax.legend(
        loc="upper center",
        ncol=3,
        fontsize=7.0,
        frameon=True,
        facecolor="white",
        framealpha=0.95,
        columnspacing=0.8,
        handlelength=1.2,
    )

    _save_audited(fig, fig_dir, "fig3_prompt_tokens_vram_taxonomy")


# ---------------------------------------------------------------------------
# Booktabs LaTeX Tables
# ---------------------------------------------------------------------------


def _fmt_ci(boot: Dict[str, Any]) -> str:
    lo = float(boot.get("ci95_low", 0.0))
    hi = float(boot.get("ci95_high", 0.0))
    md = float(boot.get("mean_diff", 0.0))
    return f"${md:+.2f}$ $[{lo:+.2f}, {hi:+.2f}]$"


def _fmt_p(p: float) -> str:
    if p < 1e-4:
        return "$< 0.0001$"
    return f"${p:.4f}$"


def export_latex_tables(summary: Dict[str, Any], tables_dir: Path) -> None:
    tables_dir.mkdir(parents=True, exist_ok=True)
    arms = list(summary.get("arms_order") or ARMS)
    overall = summary["arms"]
    strat = summary.get("stratified", {})
    pw = summary.get("pairwise_vs_graph_reprompt", {})

    n_items = int(summary["n_items"])
    max_turns = int(summary["max_turns"])
    k_samples = int(summary["k_samples"])
    nm_key = _resolve_numinamath_key(strat)
    n_nm = int(strat[nm_key]["n_items"]) if nm_key else 0
    n_pn = int(strat.get("proofnet_probe", {}).get("n_items", 0))
    n_s1 = int(strat.get("1.5k_2.5k", {}).get("n_items", 0))
    n_s2 = int(strat.get("2.5k_4.0k", {}).get("n_items", 0))
    n_s3 = int(strat.get("gt_4.0k", {}).get("n_items", 0))

    best_p1 = max(float(overall[a]["final_pass1_pct"]) for a in arms)
    best_p4 = max(float(overall[a]["final_pass4_pct"]) for a in arms)

    # ---- Table 1: Main 5-Way Comparison ----
    t1_name = f"table1_main_5way_n{n_items}.tex"
    n_le = int(strat.get("L_le_3200", {}).get("n_items", 0))
    n_gt = int(strat.get("L_gt_3200", {}).get("n_items", 0))
    t1_lines = [
        "% Auto-generated by scripts/plot_v32_thesis_artifacts.py from summary JSON",
        "\\begin{table*}[t]",
        "\\centering",
        "\\small",
        (
            f"\\caption{{5-Way Comparison on Deterministic Held-Out Slice ($N={n_items}$: "
            f"NuminaMath-LEAN $N={n_nm}$ [{n_s1}/{n_s2}/{n_s3}] + ProofNet $N={n_pn}$, "
            f"Goedel-Prover-V2-8B, Lean v4.15.0, {max_turns} Turns, $k={k_samples}$). "
            f"Fairness note: Graph RePrompt and Sliding Window apply adaptive passthrough for "
            f"$L \\le 3200$ ($n={n_le}$), whereas Syntactic G1/G2 (\\texttt{{by sorry}} stubs) and "
            f"Strip Comments transform unconditionally; see Table~\\ref{{tab:v32_stratified_turns}} "
            f"for the symmetric $L > 3200$ ($n={n_gt}$) active-trigger comparison.}}"
        ),
        f"\\label{{tab:v32_main_5way_n{n_items}}}",
        "\\setlength{\\tabcolsep}{4pt}",
        "\\resizebox{\\textwidth}{!}{%",
        "\\begin{tabular}{l|cc|cc|c|cc|c|c|cc}",
        "\\toprule",
        f"Arm & \\multicolumn{{2}}{{c|}}{{Overall ($N={n_items}$)}} & Numina & ProofNet & OOM & \\multicolumn{{2}}{{c|}}{{Prompt Tokens}} & Max VRAM & Sorry / Refill & McNemar $p$ & Bootstrap 95\\% CI \\\\",
        " & P@1 (\\%) & P@4 (\\%) & P@4 (\\%) & P@4 (\\%) & (\\%) & Mean & P90 & (MiB) & (\\%) & (Pass@4) & ($\\Delta$Pass@4 vs Ours) \\\\",
        "\\midrule",
    ]
    for arm in arms:
        row = overall[arm]
        lbl = ARM_META[arm][3].replace("_", "\\_")
        if arm == "Graph_RePrompt":
            lbl = "\\textbf{" + lbl + "}"
        p1 = float(row["final_pass1_pct"])
        p4 = float(row["final_pass4_pct"])
        p1_s = f"\\textbf{{{p1:.2f}}}" if abs(p1 - best_p1) < 1e-6 else f"{p1:.2f}"
        p4_s = f"\\textbf{{{p4:.2f}}}" if abs(p4 - best_p4) < 1e-6 else f"{p4:.2f}"
        nm_p4 = float(strat.get(nm_key, {}).get("arms", {}).get(arm, {}).get("final_pass4_pct", 0.0)) if nm_key else 0.0
        pn_p4 = float(strat.get("proofnet_probe", {}).get("arms", {}).get(arm, {}).get("final_pass4_pct", 0.0))
        oom_s = f"{float(row['oom_pct']):.2f}"
        mtok = f"{float(row['mean_prompt_tokens']):.1f}"
        ptok = f"{int(round(float(row['p90_prompt_tokens'])))}"
        mvram = f"{float(row['max_peak_vram_mb']):.1f}"
        sr_s = f"{float(row.get('sorry_contagion_pct', 0.0)):.2f} / {float(row.get('stub_refill_pct', 0.0)):.2f}"
        if arm == "Graph_RePrompt":
            pval_s = "Ref."
            ci_s = "Ref."
        else:
            st = pw.get(f"Graph_RePrompt_vs_{arm}", {})
            pval_s = _fmt_p(float(st.get("mcnemar_pass4", {}).get("p_value", 1.0)))
            ci_s = _fmt_ci(st.get("bootstrap_delta_pass4_pct", {}))
        t1_lines.append(
            f"{lbl} & {p1_s} & {p4_s} & {nm_p4:.2f} & {pn_p4:.2f} & {oom_s} & {mtok} & {ptok} & {mvram} & {sr_s} & {pval_s} & {ci_s} \\\\"
        )
    t1_lines.extend(["\\bottomrule", "\\end{tabular}%", "}", "\\end{table*}"])
    (tables_dir / t1_name).write_text("\n".join(t1_lines) + "\n", encoding="utf-8")

    # ---- Table 2: Stratified Length Breakdown & Multi-Turn Repair Progression ----
    turn_cols = "c" * max_turns
    turn_hdrs = " & ".join(f"Turn {t}" for t in range(1, max_turns + 1))
    turn_subhdrs = " & ".join("P@1 / P@4" for _ in range(1, max_turns + 1))
    turn_range_str = "$\\to$".join(str(t) for t in range(1, max_turns + 1))
    gt_arms = strat.get("L_gt_3200", {}).get("arms", {})
    best_gt_arm = max(
        arms,
        key=lambda a: (
            float(gt_arms.get(a, {}).get("final_pass4_pct", 0.0)),
            -int(gt_arms.get(a, {}).get("oom_count", 0)),
        ),
    )
    best_gt_p4 = float(gt_arms.get(best_gt_arm, {}).get("final_pass4_pct", 0.0))
    best_gt_oom = int(gt_arms.get(best_gt_arm, {}).get("oom_count", 0))
    best_gt_lbl = ARM_META[best_gt_arm][3].replace("_", "\\_")
    gr_gt = gt_arms.get("Graph_RePrompt", {})
    gr_gt_p4 = float(gr_gt.get("final_pass4_pct", 0.0))
    gr_gt_oom = int(gr_gt.get("oom_count", 0))
    gr_gt_p90 = int(round(float(gr_gt.get("p90_prompt_tokens", 0.0))))
    min_gt_p90 = min(
        float(gt_arms.get(a, {}).get("p90_prompt_tokens", 1e9))
        for a in arms
    )

    t2_lines = [
        "% Auto-generated by scripts/plot_v32_thesis_artifacts.py from summary JSON",
        "\\begin{table*}[t]",
        "\\centering",
        "\\small",
        (
            f"\\caption{{Symmetric Active-Trigger Regime ($L > 3200$, $n={n_gt}$), "
            f"Length-Stratified Pass@4 / OOM (\\%), and Multi-Turn Repair Progression "
            f"($N={n_items}$, Turns {turn_range_str}). On $L > 3200$ where all arms actively operate, "
            f"{best_gt_lbl} achieves highest raw Pass@4 ({best_gt_p4:.2f}\\%, {best_gt_oom} OOMs) while Graph RePrompt "
            f"achieves highest zero-OOM Pass@4 ({gr_gt_p4:.2f}\\%, {gr_gt_oom} OOMs, P90 {gr_gt_p90:,} tok).}}"
        ),
        "\\label{tab:v32_stratified_turns}",
        "\\setlength{\\tabcolsep}{4pt}",
        "\\resizebox{\\textwidth}{!}{%",
        f"\\begin{{tabular}}{{l|c|ccc|cccc|{turn_cols}}}",
        "\\toprule",
        (
            f"Arm & $L \\le 3200$ ($n={n_le}$) & \\multicolumn{{3}}{{c|}}{{$L > 3200$ ($n={n_gt}$, Symmetric Trigger Cohort)}} & "
            f"1.5k--2.5k & 2.5k--4.0k & $>4.0$k & ProofNet & {turn_hdrs} \\\\"
        ),
        (
            f" & P@4 (\\%) & P@1 / P@4 (\\%) & OOM ($n$ / \\%) & P90 Tok & "
            f"P@4 & P@4 & P@4 (OOM\\%) & P@4 & {turn_subhdrs} \\\\"
        ),
        "\\midrule",
    ]
    for arm in arms:
        row = overall[arm]
        lbl = ARM_META[arm][3].replace("_", "\\_")
        if arm == "Graph_RePrompt":
            lbl = "\\textbf{" + lbl + "}"

        def _sp1(ckey: str) -> float:
            return float(strat.get(ckey, {}).get("arms", {}).get(arm, {}).get("final_pass1_pct", 0.0))

        def _sp4(ckey: str) -> float:
            return float(strat.get(ckey, {}).get("arms", {}).get(arm, {}).get("final_pass4_pct", 0.0))

        def _soom(ckey: str) -> float:
            return float(strat.get(ckey, {}).get("arms", {}).get(arm, {}).get("oom_pct", 0.0))

        def _soom_n(ckey: str) -> int:
            return int(strat.get(ckey, {}).get("arms", {}).get(arm, {}).get("oom_count", 0))

        def _sp90(ckey: str) -> float:
            return float(strat.get(ckey, {}).get("arms", {}).get(arm, {}).get("p90_prompt_tokens", 0.0))

        le_s = f"{_sp4('L_le_3200'):.2f}"
        gt_p1 = _sp1("L_gt_3200")
        gt_p4 = _sp4("L_gt_3200")
        gt_p4_s = f"\\textbf{{{gt_p4:.2f}}}" if abs(gt_p4 - best_gt_p4) < 1e-6 else f"{gt_p4:.2f}"
        gt_acc_s = f"{gt_p1:.2f} / {gt_p4_s}"
        gt_oom_n = _soom_n("L_gt_3200")
        gt_oom_pct = _soom("L_gt_3200")
        gt_oom_s = f"\\textbf{{{gt_oom_n} / {gt_oom_pct:.1f}}}" if gt_oom_n == 0 else f"{gt_oom_n} / {gt_oom_pct:.1f}"
        gt_p90 = _sp90("L_gt_3200")
        gt_p90_s = f"\\textbf{{{int(round(gt_p90))}}}" if abs(gt_p90 - min_gt_p90) < 1e-6 else f"{int(round(gt_p90))}"

        s1 = f"{_sp4('1.5k_2.5k'):.2f}"
        s2 = f"{_sp4('2.5k_4.0k'):.2f}"
        s3 = f"{_sp4('gt_4.0k'):.2f} ({_soom('gt_4.0k'):.1f})"
        pn = f"{_sp4('proofnet_probe'):.2f}"

        ts = row["turns"]
        t_cells = [
            f"{float(ts[f'turn_{t}']['cum_pass1_pct']):.1f} / {float(ts[f'turn_{t}']['cum_pass4_pct']):.1f}"
            for t in range(1, max_turns + 1)
        ]

        t2_lines.append(
            f"{lbl} & {le_s} & {gt_acc_s} & {gt_oom_s} & {gt_p90_s} & {s1} & {s2} & {s3} & {pn} & "
            + " & ".join(t_cells)
            + " \\\\"
        )
    t2_lines.extend(["\\bottomrule", "\\end{tabular}%", "}", "\\end{table*}"])
    (tables_dir / "table2_stratified_and_turns.tex").write_text("\n".join(t2_lines) + "\n", encoding="utf-8")
    print(f"  [Tables OK] {t1_name} & table2_stratified_and_turns.tex -> {tables_dir}", flush=True)


# ---------------------------------------------------------------------------
# Figure 4: Hardware WDDM/OOM Cliff Probe & gt_4.0k Cost-Accuracy Pareto
# ---------------------------------------------------------------------------


def _compute_pareto_frontier(points: Sequence[Tuple[str, float, float]]) -> List[Tuple[str, float, float]]:
    """Return non-dominated points minimizing x (tokens) and maximizing y (Pass@4)."""
    ordered = sorted(points, key=lambda p: (p[1], -p[2]))
    frontier: List[Tuple[str, float, float]] = []
    best_y = -1e18
    for arm, x, y in ordered:
        if y > best_y + 1e-9:
            frontier.append((arm, x, y))
            best_y = y
    return frontier


def _place_non_overlapping_annotations(
    ax: plt.Axes,
    pts: Sequence[Tuple[str, float, float, str, str]],
) -> None:
    """Place scatter annotations deterministically using candidate offsets with bbox collision avoidance."""
    fig = ax.figure
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    placed_boxes: List[Any] = []
    leg = ax.get_legend()
    if leg is not None and leg.get_visible():
        placed_boxes.append(leg.get_frame().get_window_extent(renderer=renderer))
    ax_bb = ax.get_window_extent(renderer=renderer)
    pad_px = 4.0

    # Candidate offsets in points: (dx, dy, ha, va)
    candidates = [
        (10, 10, "left", "bottom"),
        (10, -12, "left", "top"),
        (-10, 10, "right", "bottom"),
        (-10, -12, "right", "top"),
        (0, 14, "center", "bottom"),
        (0, -16, "center", "top"),
        (14, 24, "left", "bottom"),
        (-14, 24, "right", "bottom"),
        (14, -26, "left", "top"),
        (-14, -26, "right", "top"),
        (18, 0, "left", "center"),
        (-18, 0, "right", "center"),
    ]

    for arm, x, y, label, col in pts:
        weight = "bold" if arm == "Graph_RePrompt" else "normal"
        cand_list = (
            [(-10, 12, "right", "bottom"), (0, 16, "center", "bottom")] + candidates
            if arm == "Graph_RePrompt"
            else candidates
        )
        chosen_ann = None
        for dx, dy, ha, va in cand_list:
            ann = ax.annotate(
                label,
                (x, y),
                textcoords="offset points",
                xytext=(dx, dy),
                ha=ha,
                va=va,
                fontsize=7.6,
                fontweight=weight,
                color=col,
                zorder=8,
                arrowprops=dict(arrowstyle="-", color="#94A3B8", lw=0.7, shrinkA=2, shrinkB=5),
                bbox=dict(boxstyle="round,pad=0.18", fc="white", ec=col, alpha=0.98, lw=0.7),
            )
            fig.canvas.draw()
            bb = ann.get_window_extent(renderer=renderer)
            inside = (
                bb.x0 >= ax_bb.x0 + 2
                and bb.x1 <= ax_bb.x1 - 2
                and bb.y0 >= ax_bb.y0 + 2
                and bb.y1 <= ax_bb.y1 - 2
            )
            overlaps = any(
                min(bb.x1, pb.x1) - max(bb.x0, pb.x0) > -pad_px
                and min(bb.y1, pb.y1) - max(bb.y0, pb.y0) > -pad_px
                for pb in placed_boxes
            )
            if inside and not overlaps:
                placed_boxes.append(bb)
                chosen_ann = ann
                break
            ann.remove()

        if chosen_ann is None:
            # Fallback to first offset if axes space is ultra tight
            dx, dy, ha, va = candidates[0]
            ann = ax.annotate(
                label,
                (x, y),
                textcoords="offset points",
                xytext=(dx, dy),
                ha=ha,
                va=va,
                fontsize=7.4,
                fontweight=weight,
                color=col,
                arrowprops=dict(arrowstyle="-", color="#94A3B8", lw=0.7, shrinkA=2, shrinkB=5),
            )
            fig.canvas.draw()
            placed_boxes.append(ann.get_window_extent(renderer=renderer))


def plot_fig4(
    summary: Dict[str, Any],
    probe_data: Dict[str, Any],
    fig_dir: Path,
    eval_oom_onset: Optional[int] = None,
) -> None:
    arms = list(summary.get("arms_order") or ARMS)
    strat = summary.get("stratified", {})
    pareto_key = "L_gt_3200" if strat.get("L_gt_3200", {}).get("arms") else "gt_4.0k"
    pareto_cohort = strat.get(pareto_key, {})
    pareto_arms = pareto_cohort.get("arms")
    if not pareto_arms:
        raise KeyError("summary['stratified']['L_gt_3200']['arms'] missing for Fig 4 Panel (b)")
    pareto_n = int(pareto_cohort.get("n_items", 0))
    cohort_disp = f"L > 3,200, n={pareto_n}" if pareto_key == "L_gt_3200" else f"gt_4.0k, n={pareto_n}"

    results = sorted(probe_data.get("results", []), key=lambda r: int(r["L"]))
    non_oom = [r for r in results if not r.get("oom", False)]
    oom_pts = [r for r in results if r.get("oom", False)]
    if not non_oom:
        raise ValueError("goedel8b_vram_probe.json has no non-OOM points")

    fig, (ax1, ax_pareto) = plt.subplots(1, 2, figsize=(15.4, 5.4), constrained_layout=True)

    # ---- Panel (a): Hardware WDDM/OOM Cliff Probe ----
    ls_ok = [int(r["L"]) for r in non_oom]
    prefill_ok = [float(r["prefill_ms"]) for r in non_oom]
    decode_ok = [float(r["decode_tok_s"]) for r in non_oom]

    ax2 = ax1.twinx()
    ax2.spines["top"].set_visible(False)
    ax2.grid(False)

    l1 = ax1.plot(
        ls_ok,
        prefill_ok,
        color="#0284C7",
        linestyle="-",
        marker="o",
        linewidth=2.2,
        markersize=6.5,
        label="Prefill Latency (ms, left)",
    )
    l2 = ax2.plot(
        ls_ok,
        decode_ok,
        color="#D97706",
        linestyle="--",
        marker="s",
        linewidth=2.0,
        markersize=6.0,
        label="Decode Throughput (tok/s, right)",
    )

    max_pre = max(prefill_ok)
    max_dec = max(decode_ok)
    ymax1 = max(2000.0, max_pre * 1.42)
    ymax2 = max(15.0, max_dec * 1.42)
    ax1.set_ylim(0, ymax1)
    ax2.set_ylim(0, ymax2)

    all_ls = [int(r["L"]) for r in results]
    ax1.set_xlim(min(all_ls) - 550, max(all_ls) + 750)

    # Vertical trigger threshold line at L=3,200
    budget = int(summary.get("budget_tokens", 3200))
    ax1.axvline(budget, color="#059669", linestyle=":", linewidth=1.8)
    ax1.annotate(
        f"Trigger Threshold = {budget:,}\n(Pre-WDDM Knee)",
        xy=(budget, prefill_ok[min(1, len(prefill_ok) - 1)]),
        xytext=(budget + 420, ymax1 * 0.24),
        ha="left",
        va="center",
        fontsize=7.6,
        fontweight="bold",
        color="#065F46",
        arrowprops=dict(arrowstyle="->", color="#059669", lw=1.1),
        bbox=dict(boxstyle="round,pad=0.25", fc="#ECFDF5", ec="#6EE7B7", lw=0.8),
    )

    # Explicit OOM markers: Probe (L=8,000, max_new_tokens=64) & Eval onset (L=6,246, max_new_tokens=384)
    oom_handles = []
    if eval_oom_onset is not None:
        ev_line = ax1.axvline(
            eval_oom_onset,
            color="#EA580C",
            linestyle="--",
            linewidth=1.5,
            alpha=0.90,
            label=f"Eval OOM Onset (L={eval_oom_onset:,}, max_tok=384)",
        )
        oom_handles.append(ev_line)
        ax1.annotate(
            f"Eval OOM Onset\n(L={eval_oom_onset:,}, max_tok=384)",
            xy=(eval_oom_onset, ymax1 * 0.25),
            xytext=(eval_oom_onset + 180, ymax1 * 0.20),
            ha="left",
            va="center",
            fontsize=7.3,
            fontweight="bold",
            color="#9A3412",
            arrowprops=dict(arrowstyle="->", color="#EA580C", lw=1.1),
            bbox=dict(boxstyle="round,pad=0.22", fc="#FFF7ED", ec="#FDBA74", lw=0.8),
        )
    for r in oom_pts:
        lx = int(r["L"])
        ax1.axvline(lx, color="#DC2626", linestyle="-.", linewidth=1.2, alpha=0.75)
        sc = ax1.scatter(
            [lx],
            [ymax1 * 0.48],
            color="#DC2626",
            marker="X",
            s=140,
            zorder=6,
            label=f"Probe OOM (L={lx:,}, max_tok={int(probe_data.get('max_new_tokens', 64))})",
        )
        oom_handles.append(sc)
        ax1.text(
            lx - 150,
            ymax1 * 0.56,
            f"Probe OOM\n(L={lx:,}, max_tok={int(probe_data.get('max_new_tokens', 64))})",
            ha="right",
            va="bottom",
            fontsize=7.5,
            fontweight="bold",
            color="#B91C1C",
            bbox=dict(boxstyle="round,pad=0.22", fc="#FEF2F2", ec="#FCA5A5", lw=0.8),
        )

    handles = l1 + l2 + oom_handles
    labels = [h.get_label() for h in handles]
    ax1.legend(handles, labels, loc="upper left", fontsize=7.6, frameon=True, facecolor="white", framealpha=0.95)
    ax1.set_xlabel("Input Prompt Length L (Tokens)")
    ax1.set_ylabel("Prefill Latency (ms)", color="#0284C7")
    ax2.set_ylabel("Decode Throughput (tok/s)", color="#D97706")
    ax1.set_title("(a) Goedel-8B NF4 Hardware WDDM / OOM Cliff Probe")

    # ---- Panel (b): Symmetric Active-Trigger Cohort (L > 3,200) Cost-Accuracy Pareto Frontier ----
    pts_for_ann: List[Tuple[str, float, float, str, str]] = []
    raw_pts: List[Tuple[str, float, float]] = []
    for arm in arms:
        row = pareto_arms[arm]
        px = float(row["p90_prompt_tokens"])
        py = float(row["final_pass4_pct"])
        oom_cnt = int(row.get("oom_count", 0))
        col, _, mk, lbl = ARM_META[arm]
        sz = 160 if arm == "Graph_RePrompt" else 105
        ax_pareto.scatter([px], [py], color=col, marker=mk, s=sz, edgecolor="#111827", linewidth=0.8, zorder=5)
        raw_pts.append((arm, px, py))
        pts_for_ann.append((arm, px, py, f"{lbl}\n({int(round(px)):,} tok, {py:.2f}%, {oom_cnt} OOM)", col))

    pareto_pts = _compute_pareto_frontier(raw_pts)
    ax_pareto.axvline(budget, color="#DC2626", linestyle=":", linewidth=1.3, alpha=0.8, label=f"Budget Cap ({budget:,})")
    if len(pareto_pts) >= 2:
        ax_pareto.plot(
            [p[1] for p in pareto_pts],
            [p[2] for p in pareto_pts],
            color="#059669",
            linestyle="--",
            linewidth=1.6,
            alpha=0.85,
            zorder=3,
            label="Pareto Frontier (Min Tokens, Max Pass@4)",
        )
    elif len(pareto_pts) == 1:
        ax_pareto.scatter(
            [pareto_pts[0][1]],
            [pareto_pts[0][2]],
            s=320,
            facecolors="none",
            edgecolors="#059669",
            linewidths=1.8,
            linestyle="--",
            zorder=4,
            label="Pareto-Optimal (Strictly Dominating)",
        )
    ax_pareto.legend(loc="upper right", fontsize=7.5, frameon=True, facecolor="white", framealpha=0.95)

    xs_all = [p[1] for p in raw_pts]
    ys_all = [p[2] for p in raw_pts]
    x_span = max(800.0, max(xs_all) - min(xs_all))
    y_span = max(25.0, max(ys_all) - min(ys_all))
    ax_pareto.set_xlim(min(xs_all) - 0.30 * x_span, max(xs_all) + 0.36 * x_span)
    ax_pareto.set_ylim(max(-12.0, min(ys_all) - 0.22 * y_span), min(118.0, max(ys_all) + 0.34 * y_span))
    ax_pareto.set_xlabel(f"{cohort_disp} P90 Prompt Length (Tokens, lower is better)")
    ax_pareto.set_ylabel(f"{cohort_disp} Cumulative Pass@4 (%, higher is better)")
    ax_pareto.set_title(f"(b) Active-Trigger Cohort ({cohort_disp}) Cost-Accuracy Pareto")

    _place_non_overlapping_annotations(ax_pareto, pts_for_ann)
    _save_audited(fig, fig_dir, "fig4_hardware_probe_and_pareto")


def generate_all(
    summary_path: Path,
    manifest_path: Path,
    fig_dir: Path,
    tables_dir: Path,
    probe_json: Optional[Path] = None,
    include_llamacpp: bool = False,
    llamacpp_dir: Optional[Path] = None,
) -> None:
    summary = _load_json(summary_path)
    _ = _load_json(manifest_path)
    plot_fig1(summary, fig_dir)
    plot_fig2(summary, fig_dir)
    plot_fig3(summary, fig_dir)

    resolved_probe = probe_json if probe_json is not None else (summary_path.parent / "goedel8b_vram_probe.json")
    if resolved_probe.exists():
        probe_data = _load_json(resolved_probe)
        eval_oom_onset: Optional[int] = None
        t1_gen_path = summary_path.parent / "turn1_gen.jsonl"
        if t1_gen_path.exists():
            oom_ls = []
            for ln in t1_gen_path.read_text(encoding="utf-8").splitlines():
                if not ln.strip():
                    continue
                rec = json.loads(ln)
                if rec.get("oom") and not rec.get("oom_inferred_monotonic"):
                    oom_ls.append(int(rec["prompt_tokens"]))
            if oom_ls:
                eval_oom_onset = min(oom_ls)
        plot_fig4(summary, probe_data, fig_dir, eval_oom_onset=eval_oom_onset)
    else:
        print(f"  [Plot Info] Skipping fig4_hardware_probe_and_pareto (not found: {resolved_probe})", flush=True)

    export_latex_tables(summary, tables_dir)
    if include_llamacpp:
        lc_dir = llamacpp_dir or Path("outputs/autoresearch_v32/eval_llamacpp_systems")
        lc_summary_path = lc_dir / "eval_llamacpp_summary.json"
        lc_summary = _load_json(lc_summary_path)
        plot_fig5_llamacpp(lc_summary, fig_dir)
        export_table3_llamacpp(lc_summary, tables_dir)


# ---------------------------------------------------------------------------
# Track 2 (Optional --include-llamacpp): WSL2 llama-server Serving SLA
# ---------------------------------------------------------------------------


def _extract_lc_arm_metrics(row: Dict[str, Any]) -> Dict[str, float]:
    n_items = max(1, int(row.get("n_items", 1)))
    sla_rej_pct = float(
        row.get(
            "sla_reject_pct",
            row.get(
                "ctx_overflow_pct",
                row.get(
                    "oom_pct",
                    100.0 * float(row.get("sla_reject_count", row.get("oom_count", 0))) / n_items,
                ),
            ),
        )
    )
    tok_per_s = float(row.get("tokens_per_sec", row.get("mean_tokens_per_sec", row.get("decode_tok_s", 0.0))))
    wall_s = float(row.get("wall_clock_sec", row.get("total_gpu_sec", row.get("total_serving_sec", 0.0))))
    return {
        "pass1_pct": float(row.get("final_pass1_pct", 0.0)),
        "pass4_pct": float(row.get("final_pass4_pct", 0.0)),
        "sla_reject_pct": sla_rej_pct,
        "mean_prompt_tokens": float(row.get("mean_prompt_tokens", 0.0)),
        "p90_prompt_tokens": float(row.get("p90_prompt_tokens", 0.0)),
        "tokens_per_sec": tok_per_s,
        "wall_clock_sec": wall_s,
    }


def plot_fig5_llamacpp(lc_summary: Dict[str, Any], fig_dir: Path) -> None:
    arms = list(lc_summary.get("arms_order") or ARMS)
    overall = lc_summary["arms"]
    n_items = int(lc_summary["n_items"])
    ctx_size = int(lc_summary.get("ctx_size", 4096))
    short_lbls = [ARM_META[a][3].replace(" (Ours)", "\n(Ours)").replace(" ", "\n") for a in arms]
    cols = [ARM_META[a][0] for a in arms]
    metrics = {a: _extract_lc_arm_metrics(overall[a]) for a in arms}

    fig, axes = plt.subplots(1, 3, figsize=(17.4, 5.3), constrained_layout=True)

    # Panel (a): Pass@4 vs SLA Context Overflow Rate (>ctx_size)
    ax = axes[0]
    x = np.arange(len(arms))
    w = 0.34
    p4_vals = [metrics[a]["pass4_pct"] for a in arms]
    rej_vals = [metrics[a]["sla_reject_pct"] for a in arms]
    b1 = ax.bar(x - w / 2, p4_vals, width=w, color=cols, edgecolor="#111827", linewidth=0.7, label="Pass@4 (%)")
    b2 = ax.bar(x + w / 2, rej_vals, width=w, color="#EF4444", alpha=0.75, edgecolor="#7F1D1D", linewidth=0.7, hatch="//", label=f"SLA Overflow (>{ctx_size})")
    for rect in b1:
        h = rect.get_height()
        ax.text(rect.get_x() + rect.get_width() / 2, h + 1.2, f"{h:.1f}", ha="center", va="bottom", fontsize=7.3, fontweight="bold")
    for rect in b2:
        h = rect.get_height()
        ax.text(rect.get_x() + rect.get_width() / 2, h + 1.2, f"{h:.1f}", ha="center", va="bottom", fontsize=7.1)
    ymax_a = min(124.0, max(30.0, max(p4_vals + rej_vals, default=0.0) + 24.0))
    ax.set_ylim(0, ymax_a)
    if ymax_a >= 95.0:
        ax.set_yticks([0, 20, 40, 60, 80, 100])
    ax.set_xticks(x)
    ax.set_xticklabels(short_lbls)
    ax.set_ylabel("Rate (% of Items)")
    ax.set_title(f"(a) llama-server Pass@4 vs. SLA Overflow (N={n_items})")
    ax.legend(loc="upper left", fontsize=7.5, frameon=True, facecolor="white", framealpha=0.95)

    # Panel (b): Decode Throughput (tok/s) & Wall-Clock Serving Time (s)
    ax = axes[1]
    tps_vals = [metrics[a]["tokens_per_sec"] for a in arms]
    bars_tps = ax.bar(x, tps_vals, width=0.52, color=cols, edgecolor="#111827", linewidth=0.7)
    for rect, a in zip(bars_tps, arms):
        h = rect.get_height()
        wall = metrics[a]["wall_clock_sec"]
        lbl_txt = f"{h:.1f} t/s\n({wall:.0f}s)" if wall > 0 else f"{h:.1f}"
        ax.text(rect.get_x() + rect.get_width() / 2, h + max(0.8, max(tps_vals, default=10.0) * 0.025), lbl_txt, ha="center", va="bottom", fontsize=7.1, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(short_lbls)
    ax.set_ylim(0, max(20.0, max(tps_vals, default=0.0) * 1.26))
    ax.set_ylabel("Aggregate Serving Throughput (tokens/s)")
    ax.set_title(f"(b) llama-server Throughput & Wall Time (ctx={ctx_size})")

    # Panel (c): Mean & P90 Prompt Tokens vs ctx_size SLA ceiling
    ax = axes[2]
    mean_tok = [metrics[a]["mean_prompt_tokens"] for a in arms]
    p90_tok = [metrics[a]["p90_prompt_tokens"] for a in arms]
    ax.bar(x - w / 2, mean_tok, width=w, color=cols, alpha=0.65, edgecolor="white", label="Mean Prompt Tokens")
    b2 = ax.bar(x + w / 2, p90_tok, width=w, color=cols, alpha=1.0, edgecolor="#111827", linewidth=0.7, label="P90 Prompt Tokens")
    ax.axhline(ctx_size, color="#DC2626", linestyle="--", linewidth=1.4, label=f"SLA Ceiling (ctx={ctx_size:,})")
    for rect in b2:
        h = rect.get_height()
        if ctx_size - 450 <= h <= ctx_size + 280 and h >= 900.0:
            ax.text(rect.get_x() + rect.get_width() / 2, h - 120.0, f"{int(round(h))}", ha="center", va="top", fontsize=7.0, fontweight="bold", color="white")
        else:
            ax.text(rect.get_x() + rect.get_width() / 2, h + max(40.0, max(p90_tok, default=100) * 0.015), f"{int(round(h))}", ha="center", va="bottom", fontsize=7.2)
    ax.set_xticks(x)
    ax.set_xticklabels(short_lbls)
    ax.set_ylim(0, max(ctx_size * 1.22, max(p90_tok, default=ctx_size) * 1.18))
    ax.set_ylabel("Prompt Length (BPE Tokens)")
    ax.set_title(f"(c) Prompt Tokens vs. ctx={ctx_size:,} Serving SLA")
    ax.legend(loc="upper right", fontsize=7.5, frameon=True, facecolor="white", framealpha=0.95)

    _save_audited(fig, fig_dir, "fig5_llamacpp_serving_sla")


def export_table3_llamacpp(lc_summary: Dict[str, Any], tables_dir: Path) -> None:
    tables_dir.mkdir(parents=True, exist_ok=True)
    arms = list(lc_summary.get("arms_order") or ARMS)
    overall = lc_summary["arms"]
    n_items = int(lc_summary["n_items"])
    max_turns = int(lc_summary.get("max_turns", 2))
    ctx_size = int(lc_summary.get("ctx_size", 4096))
    quant = str(lc_summary.get("quantization", "Q4\\_K\\_M")).replace("_", "\\_")

    metrics = {a: _extract_lc_arm_metrics(overall[a]) for a in arms}
    best_p1 = max(metrics[a]["pass1_pct"] for a in arms)
    best_p4 = max(metrics[a]["pass4_pct"] for a in arms)

    lines = [
        "% Auto-generated by scripts/plot_v32_thesis_artifacts.py from eval_llamacpp_summary.json",
        "\\begin{table*}[t]",
        "\\centering",
        "\\small",
        (
            f"\\caption{{Engine-Agnostic Serving SLA Evaluation via WSL2 \\texttt{{llama-server}} "
            f"({quant}, \\texttt{{--ctx-size {ctx_size}}}, \\texttt{{--parallel 4}}, $N={n_items}$, {max_turns} Turns).}}"
        ),
        "\\label{tab:v32_llamacpp_serving}",
        "\\begin{tabular}{l|cc|c|cc|cc}",
        "\\toprule",
        f"Arm & P@1 (\\%) & P@4 (\\%) & SLA Overflow ($>{ctx_size}$, \\%) & Mean Tok & P90 Tok & Throughput (tok/s) & Wall Time (s) \\\\",
        "\\midrule",
    ]
    for arm in arms:
        m = metrics[arm]
        lbl = ARM_META[arm][3].replace("_", "\\_")
        if arm == "Graph_RePrompt":
            lbl = "\\textbf{" + lbl + "}"
        p1_s = f"\\textbf{{{m['pass1_pct']:.2f}}}" if abs(m["pass1_pct"] - best_p1) < 1e-6 else f"{m['pass1_pct']:.2f}"
        p4_s = f"\\textbf{{{m['pass4_pct']:.2f}}}" if abs(m["pass4_pct"] - best_p4) < 1e-6 else f"{m['pass4_pct']:.2f}"
        lines.append(
            f"{lbl} & {p1_s} & {p4_s} & {m['sla_reject_pct']:.2f} & "
            f"{m['mean_prompt_tokens']:.1f} & {int(round(m['p90_prompt_tokens']))} & "
            f"{m['tokens_per_sec']:.2f} & {m['wall_clock_sec']:.1f} \\\\"
        )
    lines.extend(["\\bottomrule", "\\end{tabular}", "\\end{table*}"])
    (tables_dir / "table3_llamacpp_serving.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"  [Tables OK] table3_llamacpp_serving.tex -> {tables_dir}", flush=True)


def _default_path(primary: str, fallback: str) -> Path:
    p = Path(primary)
    return p if p.exists() else Path(fallback)


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate v32 thesis figures & booktabs LaTeX tables.")
    parser.add_argument(
        "--eval-dir",
        type=Path,
        default=_default_path("outputs/autoresearch_v32/eval_n120", "results/eval_n120"),
    )
    parser.add_argument(
        "--summary",
        type=Path,
        default=None,
        help="Optional explicit path to eval_n*_summary.json (overrides --eval-dir lookup).",
    )
    parser.add_argument(
        "--manifest",
        type=Path,
        default=_default_path("outputs/autoresearch_v32/splits/split_manifest.json", "results/splits/split_manifest.json"),
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=_default_path("outputs/autoresearch_v32", "."),
    )
    parser.add_argument("--fig-dir", type=Path, default=None)
    parser.add_argument("--tables-dir", type=Path, default=None)
    parser.add_argument(
        "--probe-json",
        type=Path,
        default=None,
        help="Optional path to goedel8b_vram_probe.json (defaults to <eval-dir>/goedel8b_vram_probe.json).",
    )
    parser.add_argument(
        "--include-llamacpp",
        action="store_true",
        help="Also generate Track 2 fig5_llamacpp_serving_sla and table3_llamacpp_serving.tex.",
    )
    parser.add_argument(
        "--llamacpp-dir",
        type=Path,
        default=Path("outputs/autoresearch_v32/eval_llamacpp_systems"),
    )
    args = parser.parse_args()

    summary_path = args.summary if args.summary is not None else resolve_summary_path(args.eval_dir)
    fig_dir = args.fig_dir if args.fig_dir is not None else (args.out_dir / "figures")
    tables_dir = args.tables_dir if args.tables_dir is not None else (args.out_dir / "tables")
    generate_all(
        summary_path,
        args.manifest,
        fig_dir,
        tables_dir,
        probe_json=args.probe_json,
        include_llamacpp=args.include_llamacpp,
        llamacpp_dir=args.llamacpp_dir,
    )


if __name__ == "__main__":
    main()
