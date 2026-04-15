"""
Generate Count-Guided Attention (Exp 10) visualizations for Section 13.

Produces:
  fig11_cga_gamma_trajectory.png  — γ growth curve (HP vs PA) during Stage 2
  fig12_cga_loss_curves.png       — cnt_early + seg loss curves (HP vs PA)
  fig13_cga_miou_comparison.png   — val mIoU: baseline vs +CGA (HP & PA)

Run from Code/HiddenObjectv2/:
    conda run -n hiddenfruit python tools/generate_cga_figures.py
"""

import re
import os
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np

OUT_DIR = "report_combined/figures"
os.makedirs(OUT_DIR, exist_ok=True)

# ─────────────────────────────────────────────────────────────────────────────
# Parse CGA training logs
# ─────────────────────────────────────────────────────────────────────────────

def parse_cga_log(path):
    """Return lists of (epoch, total, seg, pde, cnt, cnt_early, gamma, val_miou)."""
    epochs, totals, segs, pdes, cnts, cnt_earlies, gammas = [], [], [], [], [], [], []
    val_epochs, val_mious = [], []

    s2_re = re.compile(
        r"\[S2\] Epoch\s+(\d+)/\d+\s+total=([\d.]+)\s+seg=([\d.]+)\s+pde=([\d.]+)"
        r"\s+cnt=([\d.]+)\s+cnt_early=([\d.]+)\s+γ=([\d.]+)"
    )
    val_re = re.compile(r"Val\s+mIoU\s*=\s*([\d.]+)")

    last_ep = None
    with open(path) as f:
        for line in f:
            m = s2_re.search(line)
            if m:
                ep, tot, seg, pde, cnt, cnte, gam = m.groups()
                last_ep = int(ep)
                epochs.append(last_ep)
                totals.append(float(tot))
                segs.append(float(seg))
                pdes.append(float(pde))
                cnts.append(float(cnt))
                cnt_earlies.append(float(cnte))
                gammas.append(float(gam))
            m2 = val_re.search(line)
            if m2 and last_ep is not None:
                val_mious.append(float(m2.group(1)))
                val_epochs.append(last_ep)
                last_ep = None  # only first val after each epoch

    return dict(epochs=epochs, totals=totals, segs=segs, pdes=pdes,
                cnts=cnts, cnt_earlies=cnt_earlies, gammas=gammas,
                val_epochs=val_epochs, val_mious=val_mious)


def parse_baseline_log(path):
    """Parse older-format log (no γ / cnt_early fields) for val mIoU."""
    val_epochs, val_mious = [], []
    s2_re = re.compile(r"\[S2\] Epoch\s+(\d+)/\d+")
    val_re = re.compile(r"Val\s+mIoU\s*=\s*([\d.]+)")
    last_ep = None
    with open(path) as f:
        for line in f:
            m = s2_re.search(line)
            if m:
                last_ep = int(m.group(1))
            m2 = val_re.search(line)
            if m2 and last_ep is not None:
                val_mious.append(float(m2.group(1)))
                val_epochs.append(last_ep)
                last_ep = None
    return dict(val_epochs=val_epochs, val_mious=val_mious)


hp = parse_cga_log("logs/cg_attn_heatpulse/train.log")
pa = parse_cga_log("logs/cg_attn_passive/train.log")
hp_base = parse_baseline_log("logs/compare_heat_pulse/train.log")
pa_base = parse_baseline_log("logs/compare_passive/train.log")

# Colour palette
C_HP   = "#E05C3A"   # warm orange-red  → HeatPulse
C_PA   = "#3A7EC0"   # cool blue        → Passive
C_BASE = "#888888"   # grey             → baseline

# ─────────────────────────────────────────────────────────────────────────────
# Fig 11 — γ trajectory
# ─────────────────────────────────────────────────────────────────────────────

fig, ax = plt.subplots(figsize=(7, 4))

ax.plot(hp['epochs'], hp['gammas'], color=C_HP, lw=2.2, label="HeatPulse  (ΔT≈21.7°C)")
ax.plot(pa['epochs'], pa['gammas'], color=C_PA, lw=2.2, label="Passive  (ΔT≈1.5°C)")

# Annotate final γ
ax.annotate(f"γ = {hp['gammas'][-1]:.4f}",
            xy=(hp['epochs'][-1], hp['gammas'][-1]),
            xytext=(-50, 6), textcoords='offset points',
            fontsize=9, color=C_HP,
            arrowprops=dict(arrowstyle='->', color=C_HP, lw=1.2))
ax.annotate(f"γ = {pa['gammas'][-1]:.4f}",
            xy=(pa['epochs'][-1], pa['gammas'][-1]),
            xytext=(-50, -14), textcoords='offset points',
            fontsize=9, color=C_PA,
            arrowprops=dict(arrowstyle='->', color=C_PA, lw=1.2))

ax.set_xlabel("Stage 2 Epoch", fontsize=11)
ax.set_ylabel("Learned gate  γ", fontsize=11)
ax.set_title("Fig 11 — Count-Guided Attention: γ Trajectory\n"
             "(γ = 0 → identity; larger γ = stronger density modulation)",
             fontsize=11)
ax.legend(fontsize=10)
ax.set_xlim(1, 30)
ax.set_ylim(0, 0.075)
ax.grid(True, alpha=0.3)

fig.tight_layout()
out = os.path.join(OUT_DIR, "fig11_cga_gamma_trajectory.png")
fig.savefig(out, dpi=150, bbox_inches='tight')
plt.close(fig)
print(f"  Saved {out}")

# ─────────────────────────────────────────────────────────────────────────────
# Fig 12 — Loss curves (seg + cnt_early)
# ─────────────────────────────────────────────────────────────────────────────

fig, axes = plt.subplots(1, 2, figsize=(11, 4), sharey=False)

for ax, data, color, label in [
    (axes[0], hp, C_HP, "HeatPulse  (ΔT≈21.7°C)"),
    (axes[1], pa, C_PA, "Passive  (ΔT≈1.5°C)"),
]:
    ep = data['epochs']
    ax.plot(ep, data['segs'],        color=color, lw=2.0, label="seg loss")
    ax.plot(ep, data['cnt_earlies'], color=color, lw=2.0, ls='--', label="count_early L1")
    ax.plot(ep, data['cnts'],        color=color, lw=1.5, ls=':',  label="count L1 (decoder)")

    ax.set_xlabel("Stage 2 Epoch", fontsize=11)
    ax.set_ylabel("Loss", fontsize=11)
    ax.set_title(label, fontsize=11)
    ax.legend(fontsize=9)
    ax.set_xlim(1, 30)
    ax.grid(True, alpha=0.3)

fig.suptitle("Fig 12 — Count-Guided Attention: Loss Curves (Stage 2)", fontsize=12, y=1.02)
fig.tight_layout()
out = os.path.join(OUT_DIR, "fig12_cga_loss_curves.png")
fig.savefig(out, dpi=150, bbox_inches='tight')
plt.close(fig)
print(f"  Saved {out}")

# ─────────────────────────────────────────────────────────────────────────────
# Fig 13 — Val mIoU comparison (baseline vs +CGA)
# ─────────────────────────────────────────────────────────────────────────────

fig, axes = plt.subplots(1, 2, figsize=(11, 4.5), sharey=True)

for ax, cga, base, color, label in [
    (axes[0], hp, hp_base, C_HP, "HeatPulse  (ΔT≈21.7°C)"),
    (axes[1], pa, pa_base, C_PA, "Passive  (ΔT≈1.5°C)"),
]:
    # baseline
    ax.plot(base['val_epochs'], [v * 100 for v in base['val_mious']],
            color=C_BASE, lw=1.8, ls='--', marker='s', markersize=5,
            label="Baseline (no CGA)")
    # +CGA
    ax.plot(cga['val_epochs'], [v * 100 for v in cga['val_mious']],
            color=color, lw=2.2, marker='o', markersize=6,
            label="+CGA (Exp 10)")

    # annotate best
    best_cga = max(cga['val_mious']) * 100
    ax.axhline(best_cga, color=color, lw=0.8, ls=':', alpha=0.7)
    ax.text(1, best_cga + 0.02, f"best {best_cga:.2f}%", color=color, fontsize=9)

    best_base = max(base['val_mious']) * 100
    ax.axhline(best_base, color=C_BASE, lw=0.8, ls=':', alpha=0.7)
    ax.text(1, best_base - 0.08, f"best {best_base:.2f}%", color=C_BASE, fontsize=9)

    ax.set_xlabel("Stage 2 Epoch", fontsize=11)
    ax.set_ylabel("Val mIoU (%)", fontsize=11)
    ax.set_title(label, fontsize=11)
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3)
    ax.set_xlim(0, 31)

fig.suptitle("Fig 13 — Count-Guided Attention: Baseline vs +CGA Val mIoU", fontsize=12, y=1.02)
fig.tight_layout()
out = os.path.join(OUT_DIR, "fig13_cga_miou_comparison.png")
fig.savefig(out, dpi=150, bbox_inches='tight')
plt.close(fig)
print(f"  Saved {out}")

print("\nAll CGA figures generated.")
