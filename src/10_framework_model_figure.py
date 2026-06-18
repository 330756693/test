from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import Circle, Ellipse, FancyArrowPatch, FancyBboxPatch, Rectangle
from matplotlib.path import Path as MplPath
from matplotlib.patches import PathPatch


ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "results" / "04_paper_framework"


C = {
    "ink": "#111827",
    "line": "#334155",
    "muted": "#64748B",
    "border": "#CBD5E1",
    "soft": "#F8FAFC",
    "field": "#F1F5F9",
    "blue": "#2563EB",
    "blue_fill": "#DCE8FF",
    "teal": "#0F766E",
    "teal_fill": "#C9F0E8",
    "green": "#15803D",
    "green_fill": "#D7F5D9",
    "amber": "#B45309",
    "amber_fill": "#FDE68A",
    "rose": "#BE123C",
    "rose_fill": "#FCE7F3",
    "red": "#DC2626",
    "red_fill": "#FEE2E2",
    "purple": "#7C3AED",
    "purple_fill": "#EDE9FE",
    "orange": "#EA580C",
    "orange_fill": "#FED7AA",
}


def setup():
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "svg.fonttype": "none",
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )
    fig, ax = plt.subplots(figsize=(18.8, 9.0), dpi=230)
    ax.set_xlim(0, 100)
    ax.set_ylim(58, 0)
    ax.axis("off")
    fig.patch.set_facecolor("white")
    return fig, ax


def text(ax, x, y, s, size=8, weight="normal", color=None, ha="center", va="center", z=30):
    ax.text(x, y, s, fontsize=size, fontweight=weight, color=color or C["ink"], ha=ha, va=va, zorder=z)


def soft_box(ax, x, y, w, h, fc="#FFFFFF", ec=None, lw=0.9, radius=0.55, alpha=1.0, z=1):
    patch = FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle=f"round,pad=0.02,rounding_size={radius}",
        facecolor=fc,
        edgecolor=ec if ec else "none",
        linewidth=lw,
        alpha=alpha,
        zorder=z,
    )
    ax.add_patch(patch)
    return patch


def pill(ax, x, y, w, h, label, fc, ec, size=5.8, z=12):
    soft_box(ax, x, y, w, h, fc=fc, ec=ec, lw=0.9, radius=h / 2, z=z)
    text(ax, x + w / 2, y + h / 2, label, size=size, weight="bold", color=C["ink"], z=z + 2)


def arrow(ax, p0, p1, color=None, lw=1.15, dashed=False, ms=8, rad=0.0, z=18):
    ls = (0, (3, 3)) if dashed else "-"
    arr = FancyArrowPatch(
        p0,
        p1,
        arrowstyle="-|>",
        mutation_scale=ms,
        linewidth=lw,
        linestyle=ls,
        color=color or C["line"],
        connectionstyle=f"arc3,rad={rad}",
        shrinkA=0,
        shrinkB=0,
        zorder=z,
    )
    ax.add_patch(arr)


def poly_arrow(ax, pts, color=None, lw=1.05, dashed=False, ms=8, z=18):
    color = color or C["line"]
    ls = (0, (3, 3)) if dashed else "-"
    xs, ys = zip(*pts)
    if len(pts) > 2:
        ax.plot(xs[:-1], ys[:-1], color=color, lw=lw, ls=ls, solid_capstyle="round", zorder=z)
    ax.add_patch(
        FancyArrowPatch(
            pts[-2],
            pts[-1],
            arrowstyle="-|>",
            mutation_scale=ms,
            linewidth=lw,
            linestyle=ls,
            color=color,
            shrinkA=0,
            shrinkB=0,
            zorder=z,
        )
    )


def network(ax, x, y, w, h, color, z=16):
    pts = [
        (x + 0.12 * w, y + 0.25 * h),
        (x + 0.18 * w, y + 0.72 * h),
        (x + 0.48 * w, y + 0.50 * h),
        (x + 0.80 * w, y + 0.25 * h),
        (x + 0.86 * w, y + 0.76 * h),
    ]
    for a, b in [(0, 2), (1, 2), (2, 3), (2, 4), (0, 1), (3, 4)]:
        ax.plot([pts[a][0], pts[b][0]], [pts[a][1], pts[b][1]], color=color, lw=0.75, alpha=0.9, zorder=z)
    for px, py in pts:
        ax.add_patch(Circle((px, py), 0.17, facecolor="white", edgecolor=color, linewidth=0.8, zorder=z + 1))


def token_strip(ax, x, y, n=6, color="#93C5FD", z=15):
    for i in range(n):
        ax.add_patch(Rectangle((x + i * 0.45, y), 0.32, 1.22, facecolor=color, edgecolor="white", linewidth=0.35, zorder=z))


def heatmap(ax, x, y, rows=5, cols=6, z=14):
    pal = ["#BFDBFE", "#FED7AA", "#BBF7D0", "#FBCFE8", "#DDD6FE"]
    for i in range(rows):
        for j in range(cols):
            ax.add_patch(Rectangle((x + j * 0.44, y + i * 0.44), 0.34, 0.34, facecolor=pal[(i + 2 * j) % len(pal)], edgecolor="white", linewidth=0.2, zorder=z))


def database(ax, cx, cy, scale=1.0):
    w = 5.4 * scale
    h = 6.5 * scale
    ax.add_patch(Ellipse((cx, cy - h / 2), w, 1.05 * scale, facecolor=C["soft"], edgecolor=C["ink"], linewidth=0.85, zorder=10))
    ax.add_patch(Rectangle((cx - w / 2, cy - h / 2), w, h * 0.72, facecolor=C["soft"], edgecolor=C["ink"], linewidth=0.85, zorder=9))
    ax.add_patch(Ellipse((cx, cy + h * 0.22), w, 1.05 * scale, facecolor=C["soft"], edgecolor=C["ink"], linewidth=0.85, zorder=10))
    for i, col in enumerate([C["blue"], C["teal"], C["purple"], C["rose"]]):
        px = cx - 1.8 * scale + i * 1.2 * scale
        ax.add_patch(Circle((px, cy - 1.0 * scale), 0.26 * scale, facecolor=col, edgecolor="white", linewidth=0.3, zorder=12))
        ax.plot([px, px], [cy - 0.7 * scale, cy + 1.25 * scale], color=col, lw=0.8 * scale, zorder=12)
        ax.plot([px, px - 0.65 * scale], [cy + 0.1 * scale, cy + 0.9 * scale], color=col, lw=0.6 * scale, zorder=12)
        ax.plot([px, px + 0.65 * scale], [cy + 0.1 * scale, cy + 0.9 * scale], color=col, lw=0.6 * scale, zorder=12)


def mini_roc(ax, x, y, w, h):
    ax.plot([x, x], [y + h, y], color=C["ink"], lw=0.7, zorder=13)
    ax.plot([x, x + w], [y + h, y + h], color=C["ink"], lw=0.7, zorder=13)
    curves = [
        (C["blue"], [(0, 1), (0.16, 0.77), (0.45, 0.31), (1, 0.11)]),
        (C["orange"], [(0, 1), (0.12, 0.68), (0.37, 0.26), (1, 0.09)]),
        (C["purple"], [(0, 1), (0.26, 0.86), (0.58, 0.38), (1, 0.10)]),
    ]
    for col, pts in curves:
        path = MplPath([(x + px * w, y + py * h) for px, py in pts], [MplPath.MOVETO, MplPath.CURVE4, MplPath.CURVE4, MplPath.CURVE4])
        ax.add_patch(PathPatch(path, fill=False, edgecolor=col, linewidth=1.0, zorder=14))


def mini_bars(ax, x, y, w, h):
    vals = [0.62, 0.78, 0.88]
    cols = [C["blue"], C["teal"], C["orange"]]
    ax.plot([x, x], [y, y + h], color=C["ink"], lw=0.7, zorder=13)
    ax.plot([x, x + w], [y + h, y + h], color=C["ink"], lw=0.7, zorder=13)
    bw = w / 6.5
    for i, (v, col) in enumerate(zip(vals, cols)):
        ax.add_patch(Rectangle((x + 1.1 * bw + i * 1.55 * bw, y + h * (1 - v)), bw, h * v, facecolor=col, edgecolor="white", linewidth=0.25, zorder=14))


def draw_inputs(ax):
    text(ax, 10.8, 10.2, "Input sources", size=9.1, weight="bold")

    soft_box(ax, 3.1, 12.4, 15.4, 11.7, fc="#F8FAFC", ec=None, lw=0.0, radius=0.45, z=2)
    text(ax, 4.5, 14.5, "External prior cohort", size=6.8, weight="bold", ha="left")
    text(ax, 4.5, 16.3, "UK Biobank proteomics", size=5.6, color=C["muted"], ha="left")
    database(ax, 7.7, 20.4, 0.7)
    text(ax, 13.5, 19.4, r"$X_{\mathrm{UKB}},y_{\mathrm{UKB}}$", size=6.6, weight="bold")
    text(ax, 13.5, 21.2, "large cohort\nphenotype link", size=5.1, color=C["muted"])

    text(ax, 4.4, 29.1, "Local hospital visit", size=6.8, weight="bold", ha="left")
    text(ax, 4.4, 30.75, "available tests define inference route", size=5.3, color=C["muted"], ha="left")
    mods = [
        ("C", "clean questionnaire", C["blue"], C["blue_fill"], 34.0),
        ("E", "targeted panel", C["teal"], C["teal_fill"], 38.2),
        ("P", "proteomics", C["green"], C["green_fill"], 42.4),
        ("M", "metabolomics", C["amber"], C["amber_fill"], 46.6),
    ]
    for lab, desc, ec, fc, yy in mods:
        soft_box(ax, 4.0, yy - 1.42, 13.5, 2.82, fc=fc, ec=ec, lw=0.9, radius=0.26, z=8)
        network(ax, 4.8, yy - 0.9, 2.3, 1.8, ec)
        text(ax, 8.5, yy, lab, size=6.5, weight="bold")
        text(ax, 10.4, yy, desc, size=5.2, color=C["muted"], ha="left")
    soft_box(ax, 5.0, 50.0, 10.8, 1.9, fc="#F8FAFC", ec=None, lw=0.0, radius=0.18, z=8)
    text(ax, 10.4, 50.95, r"$\mathbf{m}_i=[m_C,m_E,m_P,m_M]$", size=5.6, weight="bold")
    return {
        "ukb": (18.6, 19.2),
        "mods": [(17.5, yy) for *_, yy in mods],
        "mask": (15.8, 50.95),
    }


def draw_prior_stream(ax):
    # A soft island instead of a heavy rectangular panel.
    soft_box(ax, 23.0, 9.3, 48.0, 13.5, fc="#F8FAFC", ec=None, lw=0.0, radius=1.0, z=1)
    text(ax, 25.0, 11.4, "UKB prior stream", size=8.0, weight="bold", ha="left")

    for k in range(4):
        soft_box(ax, 25.0 + 0.45 * k, 13.7 - 0.34 * k, 10.1, 7.8, fc="#F3F6FA", ec="#AAB4C2", lw=0.6, radius=0.28, z=5 + k)
    pill(ax, 28.1, 14.9, 6.9, 2.2, "LightGBM gain", C["blue_fill"], C["blue"], size=5.4)
    pill(ax, 28.1, 17.5, 6.9, 2.2, "ElasticNet", C["green_fill"], C["green"], size=5.4)
    pill(ax, 28.1, 20.1, 6.9, 2.2, "Tabular encoder", C["orange_fill"], C["orange"], size=5.4)
    text(ax, 31.7, 22.2, r"$T_{\mathrm{UKB}}$", size=6.3, weight="bold")

    soft_box(ax, 39.7, 14.6, 8.3, 6.8, fc="#FFFFFF", ec=C["line"], lw=0.85, radius=0.25, z=8)
    heatmap(ax, 41.1, 16.0, rows=4, cols=5)
    text(ax, 43.85, 20.1, "priority\nestimator", size=5.4, weight="bold")

    ax.add_patch(Circle((54.2, 17.5), 2.35, facecolor="#BFDBFE", edgecolor=C["blue"], lw=0.8, alpha=0.72, zorder=10))
    ax.add_patch(Circle((56.5, 17.5), 2.35, facecolor="#FECACA", edgecolor=C["red"], lw=0.8, alpha=0.62, zorder=10))
    text(ax, 54.15, 17.45, "UKB", size=5.0, weight="bold")
    text(ax, 56.55, 17.45, "local", size=5.0, weight="bold")
    ax.plot([52.0, 58.8], [21.0, 21.0], color=C["line"], lw=0.7, zorder=9)
    pill(ax, 52.2, 19.8, 6.4, 1.9, "panel distillation", C["amber_fill"], C["amber"], size=5.4, z=13)

    soft_box(ax, 64.0, 13.7, 4.9, 8.2, fc=C["purple_fill"], ec=C["purple"], lw=0.9, radius=0.35, z=8)
    heatmap(ax, 64.9, 15.8, rows=5, cols=5)
    text(ax, 66.45, 20.25, r"$\Pi_E,S_E$", size=6.0, weight="bold", color=C["purple"])

    arrow(ax, (35.2, 18.4), (39.4, 18.4), lw=0.9, ms=7)
    arrow(ax, (48.2, 18.0), (51.5, 18.0), lw=0.9, ms=7)
    arrow(ax, (58.7, 18.0), (63.7, 18.0), lw=0.9, ms=7)
    text(ax, 46.5, 13.4, "gain + direction + cohort overlap", size=5.2, color=C["muted"])
    return {"memory": (66.45, 21.9)}


def draw_core(ax):
    # Single model field, not a collection of repeated boxes.
    soft_box(ax, 22.7, 25.6, 51.2, 27.8, fc="white", ec="#94A3B8", lw=1.1, radius=0.75, z=1)
    text(ax, 24.1, 28.0, "AGMERF core", size=9.2, weight="bold", ha="left")

    # Encoder bank with light lane background.
    soft_box(ax, 25.0, 30.7, 16.7, 17.6, fc="#F8FAFC", ec=None, lw=0.0, radius=0.4, z=2)
    text(ax, 33.35, 32.4, "modality encoder bank", size=6.6, weight="bold")
    rows = [
        (34.4, C["blue"], C["blue_fill"], r"$\phi_C$"),
        (38.4, C["teal"], C["teal_fill"], r"$\phi_E$"),
        (42.4, C["green"], C["green_fill"], r"$\phi_P$"),
        (46.4, C["amber"], C["amber_fill"], r"$\phi_M$"),
    ]
    enc_inputs = []
    for yy, ec, fc, label in rows:
        network(ax, 26.5, yy - 0.85, 2.6, 1.8, ec)
        text(ax, 31.7, yy, label, size=5.9, weight="bold")
        token_strip(ax, 35.0, yy - 0.55, 6, fc)
        arrow(ax, (29.4, yy), (34.5, yy), color=ec, lw=0.9, ms=6)
        enc_inputs.append((25.0, yy))

    # Prior adapter: translucent computational area.
    soft_box(ax, 44.1, 32.0, 10.7, 10.2, fc=C["purple_fill"], ec=C["purple"], lw=1.0, radius=0.45, alpha=0.9, z=3)
    text(ax, 49.45, 34.1, "prior-guided\npanel adapter", size=6.8, weight="bold")
    heatmap(ax, 45.7, 37.1, rows=4, cols=4)
    network(ax, 50.2, 36.7, 3.0, 2.7, C["purple"])
    text(ax, 49.45, 41.4, r"$\tilde{z}_E=A_E(z_E;\Pi_E)$", size=5.6, weight="bold", color=C["purple"])

    # Router as a node rather than another rectangular block.
    ax.add_patch(Circle((60.6, 37.1), 3.9, facecolor=C["red_fill"], edgecolor=C["red"], linewidth=1.05, zorder=8))
    text(ax, 60.6, 35.35, "availability", size=6.4, weight="bold", color="#7F1D1D")
    text(ax, 60.6, 36.8, "router", size=6.4, weight="bold", color="#7F1D1D")
    for j, alpha in enumerate([1.0, 0.78, 0.55, 0.38, 0.24]):
        ax.add_patch(Rectangle((58.7 + j * 0.55, 38.6), 0.37, 1.0, facecolor=C["red"], alpha=0.24 + 0.5 * alpha, edgecolor="white", linewidth=0.25, zorder=10))
    text(ax, 60.6, 40.25, r"$\alpha_i$", size=5.8, weight="bold", color=C["red"])

    # Expert bank as stacked heads along a vertical rail.
    ax.plot([67.3, 67.3], [32.8, 47.0], color="#94A3B8", lw=1.0, zorder=6)
    text(ax, 69.9, 32.0, "expert head bank", size=6.7, weight="bold")
    text(ax, 69.9, 33.35, "replaceable kernels", size=4.7, color=C["muted"])
    heads = [
        ("C", C["blue"], C["blue_fill"], 35.0),
        ("CE", C["teal"], C["teal_fill"], 38.0),
        ("CP", C["green"], C["green_fill"], 41.0),
        ("CM", C["amber"], C["amber_fill"], 44.0),
        ("CPM", C["rose"], C["rose_fill"], 47.0),
    ]
    for lab, ec, fc, yy in heads:
        pill(ax, 68.0, yy - 0.85, 4.9, 1.7, lab, fc, ec, size=5.6, z=10)

    # Embedded risk formulation as a model tape, not a pasted validation block.
    soft_box(ax, 43.5, 49.2, 27.7, 3.0, fc="#F8FAFC", ec=None, lw=0.0, radius=0.22, z=3)
    text(ax, 57.35, 50.25, r"$\alpha_i=\mathrm{softmax}(g(\mathbf{m}_i,z_i;\Pi_E))$", size=5.9)
    text(ax, 57.35, 51.55, r"$\ell_i=\sum_r \alpha_{ir}h_r(z_i),\quad \hat{p}_i=\sigma(\ell_i)$", size=5.9)

    # Internal representation flow.
    arrow(ax, (40.0, 34.4), (44.0, 34.4), color=C["blue"], lw=0.9, ms=7)
    arrow(ax, (40.0, 38.4), (44.0, 38.4), color=C["teal"], lw=0.9, ms=7)
    arrow(ax, (40.0, 42.4), (58.0, 42.4), color=C["green"], lw=0.9, ms=7, rad=0.0)
    arrow(ax, (40.0, 46.4), (58.4, 40.1), color=C["orange"], lw=0.9, ms=7, rad=-0.08)
    arrow(ax, (54.8, 37.2), (56.8, 37.2), color=C["purple"], lw=0.9, ms=7)
    arrow(ax, (64.6, 37.1), (67.2, 37.1), color=C["red"], lw=0.9, ms=7)
    arrow(ax, (67.3, 47.0), (67.3, 49.0), color=C["line"], lw=0.75, ms=6)
    arrow(ax, (60.6, 41.1), (60.6, 49.0), color=C["red"], lw=0.8, ms=6)
    return {"enc_inputs": enc_inputs, "prior_in": (49.45, 32.0), "router_in": (60.6, 33.2), "out": (73.0, 39.0)}


def draw_outputs(ax):
    text(ax, 86.7, 10.2, "Prediction & evidence", size=9.1, weight="bold")
    soft_box(ax, 78.2, 13.0, 17.4, 38.8, fc="#F8FAFC", ec=None, lw=0.0, radius=0.5, z=2)

    text(ax, 86.9, 16.3, r"patient risk $\hat{p}_i$", size=7.0, weight="bold")
    ax.add_patch(Rectangle((82.2, 18.1), 6.4, 0.9, facecolor="#C94A50", edgecolor="white", linewidth=0.25, zorder=13))
    ax.add_patch(Rectangle((88.6, 18.1), 2.1, 0.9, facecolor=C["border"], edgecolor="white", linewidth=0.25, zorder=13))

    text(ax, 86.9, 25.1, "route comparison", size=6.3, weight="bold")
    pill(ax, 80.4, 27.0, 4.3, 2.1, "C", "white", C["blue"], size=5.5)
    pill(ax, 85.1, 27.0, 5.2, 2.1, "C+UKB", "white", C["teal"], size=5.5)
    pill(ax, 90.8, 27.0, 4.4, 2.1, "C+omics", "white", C["orange"], size=5.4)

    text(ax, 86.9, 35.3, "performance landscape", size=6.3, weight="bold")
    mini_roc(ax, 81.4, 37.2, 5.4, 4.0)
    mini_bars(ax, 88.7, 37.0, 4.4, 4.2)

    text(ax, 86.9, 47.0, "ablation / sensitivity", size=6.3, weight="bold")
    text(ax, 86.9, 49.3, "prior, gate, expert bank,\nlocal omics branch", size=5.2, color=C["muted"])
    return {"in": (78.2, 39.0)}


def draw():
    fig, ax = setup()

    text(ax, 50, 3.0, "AGMERF: Availability-Gated Multimodal Expert Risk Framework", size=14.4, weight="bold")
    text(ax, 50, 5.0, "clinical-only screening, UKB-guided targeted-panel inference, and local multi-omics risk estimation in one architecture", size=7.0, color=C["muted"])
    soft_box(ax, 1.4, 7.2, 97.2, 48.2, fc="#FBFCFE", ec=None, lw=0.0, radius=0.65, z=0)

    inputs = draw_inputs(ax)
    prior = draw_prior_stream(ax)
    core = draw_core(ax)
    outputs = draw_outputs(ax)

    # Cross-module flows. Curves are used sparingly to avoid the template-like grid look.
    arrow(ax, inputs["ukb"], (22.7, 17.8), lw=1.1, ms=8, rad=-0.04)
    for src, dst, col, rad in zip(inputs["mods"], core["enc_inputs"], [C["blue"], C["teal"], C["green"], C["orange"]], [-0.03, -0.015, 0.01, 0.03]):
        arrow(ax, src, dst, color=col, lw=1.1, ms=8, rad=rad)

    # Knowledge and availability signals are visual streams, not rigid rectangular routes.
    poly_arrow(ax, [prior["memory"], (66.45, 24.6), (49.45, 24.6), core["prior_in"]], color=C["purple"], lw=0.95, dashed=True, ms=8)
    text(ax, 57.7, 23.55, "external proteomic prior", size=5.7, weight="bold", color=C["purple"])
    poly_arrow(ax, [inputs["mask"], (21.2, 50.95), (21.2, 24.0), (60.6, 24.0), core["router_in"]], color=C["red"], lw=0.95, dashed=True, ms=8)
    text(ax, 39.8, 23.1, "availability mask", size=5.7, weight="bold", color=C["red"])
    arrow(ax, core["out"], outputs["in"], lw=1.2, ms=9)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for name in [
        "framework_model_architecture_agmerf_cs_style",
        "framework_model_architecture_agmerf_final",
        "framework_diagram_agmerf_final",
    ]:
        fig.savefig(OUT_DIR / f"{name}.svg", bbox_inches="tight", pad_inches=0.08)
        fig.savefig(OUT_DIR / f"{name}.pdf", bbox_inches="tight", pad_inches=0.08)
        fig.savefig(OUT_DIR / f"{name}.png", bbox_inches="tight", pad_inches=0.08, dpi=260)
    fig.savefig(OUT_DIR / "framework_diagram_draft.svg", bbox_inches="tight", pad_inches=0.08)
    plt.close(fig)


if __name__ == "__main__":
    draw()
