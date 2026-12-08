#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Figure 1 - Research design: three evaluation protocols applied to the same model suite.

Writes fig1_research_design.png (300 dpi) and fig1_research_design.pdf (vector).
Leakage percentages are the four-category values from Table 1
(model_results/split_protocol/leakage_diagnostics.csv).

Author:  Andy Supriyadi (andy.supriyadi@staff.uns.ac.id)
License: MIT
"""
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

# ------------------------------------------------------------------ EDIT HERE
PROTOCOLS = [  # title, two description lines, note, local %, global %, edge, fill
    ("(a) random_loo", "one random interaction per user", "held out as test",
     "neither timeline respected", "88.9%", "83.6%", "#C0392B", "#FBE3E1"),
    ("(b) user_temporal", "last interaction per user", "held out as test",
     "local timeline only", "0.0%", "58.8%", "#D35400", "#FCEBD9"),
    ("(c) global_temporal", "train ≤ t₀ (80th percentile);", "test = first interaction after t₀",
     "local and global timeline respected", "0.0%", "0.0%", "#1E8449", "#DFF3E6"),
]
SUITE = ("Same 11 models × 2 negative-sampling schemes × corrected tie handling",
         "evaluated identically under each protocol (2,000-resample bootstrap CIs)")
COMPARE = ("Compare: rank stability (Kendall’s τ, significant reversals)",
           "versus shift in absolute metric values across protocols")
NAVY, GREEN, GREY = "#1B3A4B", "#2E6B4F", "#4D4D4D"
# ----------------------------------------------------------------------------

fig, ax = plt.subplots(figsize=(6.4, 4.8))
ax.set_xlim(0, 100); ax.set_ylim(0, 75); ax.axis("off")

def box(x, y, w, h, fc, ec, lw=1.2):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=1.6",
                                fc=fc, ec=ec, lw=lw))

def arrow(x0, y0, x1, y1, rad=0.0):
    ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle="-|>", mutation_scale=9,
                                 lw=1.0, color=GREY, connectionstyle=f"arc3,rad={rad}"))

# timeline banner
box(4, 68, 92, 5.5, "#ECEEF1", "#9AA3AD")
ax.text(50, 70.75, "Global interaction timeline of the scenario (all users and items)",
        ha="center", va="center", fontsize=8, color="#333333")

xs = [4, 35.5, 67]; w = 29
for (title, d1, d2, note, loc, glo, ec, fc), x in zip(PROTOCOLS, xs):
    cx = x + w / 2
    arrow(50, 68, cx, 60.5, rad=0.0)
    box(x, 47, w, 13.5, fc, ec)
    ax.text(cx, 57.6, title, ha="center", va="center", fontsize=8, weight="bold", color="#111111")
    ax.text(cx, 54.4, d1, ha="center", va="center", fontsize=6.6)
    ax.text(cx, 51.9, d2, ha="center", va="center", fontsize=6.6)
    ax.text(cx, 49.2, note, ha="center", va="center", fontsize=6.2, style="italic", color=ec)
    arrow(cx, 47, cx, 42.2)
    box(x + 1.5, 32.5, w - 3, 9.7, "white", ec)
    ax.text(cx, 39.6, "Measured leakage (4-category)", ha="center", va="center", fontsize=6.4,
            weight="bold")
    ax.text(cx, 36.9, f"local-timeline violation: {loc}", ha="center", va="center", fontsize=6.3)
    ax.text(cx, 34.5, f"global-timeline violation: {glo}", ha="center", va="center", fontsize=6.3)
    arrow(cx, 32.5, 50 + (cx - 50) * 0.55, 25.2, rad=0.0)

box(10, 16.5, 80, 8.7, NAVY, NAVY)
ax.text(50, 22.2, SUITE[0], ha="center", va="center", fontsize=7.4, weight="bold", color="white")
ax.text(50, 18.9, SUITE[1], ha="center", va="center", fontsize=6.6, color="#E6EEF2")
arrow(50, 16.5, 50, 11.2)
box(10, 2.5, 80, 8.7, GREEN, GREEN)
ax.text(50, 8.2, COMPARE[0], ha="center", va="center", fontsize=7.4, weight="bold", color="white")
ax.text(50, 4.9, COMPARE[1], ha="center", va="center", fontsize=6.6, color="#E5F2EA")

fig.subplots_adjust(0, 0, 1, 1)
fig.savefig("fig1_research_design.png", dpi=300, facecolor="white")
fig.savefig("fig1_research_design.pdf", facecolor="white")
print("Saved fig1_research_design.png / .pdf")
