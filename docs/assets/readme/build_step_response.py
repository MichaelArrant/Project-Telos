"""Illustrate an analytic 0 -> 10 N*m torque step, with and without a 6 Hz lag.
This is an educational mathematical illustration, not measured hardware data.
Run from the repository root with the project Python environment.
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

OUT = Path(__file__).resolve().parent
fc, command = 6.0, 10.0
tau_ms = 1000 / (2 * np.pi * fc)
torque_tau = command * (1 - np.exp(-1))
assert 26 < tau_ms < 27 and 6.3 < torque_tau < 6.4
INK, IDEAL, LAG = "#17263a", "#53667c", "#0f766e"
fig, ax = plt.subplots(figsize=(8.7, 4.8), dpi=112, facecolor="white")
fig.subplots_adjust(left=0.115, right=0.965, top=0.76, bottom=0.18)
fig.text(0.115, 0.95, "One torque command, two actuator responses", fontsize=17,
         color=INK, weight="bold", va="top")
fig.text(0.115, 0.875, "At time zero, the controller requests a jump from 0 to 10 N·m.",
         fontsize=11, color=INK, va="top")
ax.set_xlim(-15, 150)
ax.set_ylim(-0.35, 11.4)
ax.set_xticks([0, 25, 50, 75, 100, 125, 150])
ax.set_yticks([0, 2, 4, 6, 8, 10])
ax.set_xlabel("Time after command (milliseconds)", fontsize=11, labelpad=8)
ax.set_ylabel("Delivered torque (N·m)", fontsize=11)
ax.grid(alpha=0.2)
ax.spines[["right", "top"]].set_visible(False)
ax.spines[["left", "bottom"]].set_color("#aab4bf")
ax.axvline(0, color="#b6c1cb", lw=1, zorder=1)
ideal, = ax.plot([], [], lw=2.4, ls="--", color=IDEAL, label="Ideal actuator (no lag)")
limited, = ax.plot([], [], lw=3, color=LAG, label="Non-ideal actuator (6 Hz)")
ax.legend(frameon=False, ncol=2, loc="upper left", bbox_to_anchor=(0, 1.13),
          borderaxespad=0, fontsize=10.5)
guide, = ax.plot([], [], color=LAG, lw=1.1, ls=":")
hguide, = ax.plot([], [], color=LAG, lw=1.1, ls=":")
dot, = ax.plot([], [], "o", ms=7, color=LAG, zorder=5)
annotation = ax.annotate("26.5 ms: 6.3 N·m\n63% of requested change",
                         (tau_ms, torque_tau), xytext=(44, 3.0),
                         textcoords="data", fontsize=10.2,
                         color=LAG, weight="bold",
                         arrowprops=dict(arrowstyle="->", color=LAG, lw=1.3))
footnote = fig.text(0.115, 0.033, "Illustration of the first-order model; animation slowed for visibility.",
                   fontsize=9, color=IDEAL)

def set_frame(t):
    if t < 0:
        ideal.set_data([-15, t], [0, 0])
        limited.set_data([-15, t], [0, 0])
    else:
        ideal.set_data([-15, 0, 0, t], [0, 0, command, command])
        times = np.linspace(0, t, max(2, int(t * 5)))
        values = command * (1 - np.exp(-times / tau_ms))
        limited.set_data(np.r_[-15, times], np.r_[0, values])
    show = t >= tau_ms - 1e-8
    guide.set_data([tau_ms, tau_ms] if show else [], [0, torque_tau] if show else [])
    hguide.set_data([0, tau_ms] if show else [], [torque_tau, torque_tau] if show else [])
    dot.set_data([tau_ms] if show else [], [torque_tau] if show else [])
    annotation.set_visible(show)

frames, durations = [], []
times = sorted(set(np.linspace(-15, 150, 51).tolist() + [tau_ms, 0.0]))
for i, t in enumerate(times):
    set_frame(t)
    fig.canvas.draw()
    pixels = np.asarray(fig.canvas.buffer_rgba())[:, :, :3].copy()
    frames.append(Image.fromarray(pixels).convert("P", palette=Image.Palette.ADAPTIVE, colors=128))
    durations.append(850 if abs(t - tau_ms) < 1e-8 else (450 if i == 0 else 75))
durations[-1] = 1600
frames[0].save(OUT / "actuator_step_response.gif", save_all=True,
               append_images=frames[1:], loop=0, duration=durations,
               disposal=2, optimize=True)
set_frame(150)
footnote.set_text("Illustration of the first-order model; not measured hardware data.")
fig.savefig(OUT / "actuator_step_response.png", dpi=112)
plt.close(fig)
print(f"Loaded {len(frames)} frames; tau={tau_ms:.4f} ms; torque={torque_tau:.4f} N*m")
