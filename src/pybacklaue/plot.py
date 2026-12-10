"""Plotting. Text inside figures is always English. / 描画．図中の文字は常に英語．"""
from __future__ import annotations

import numpy as np
import matplotlib.pyplot as plt

from .simulate import LaueResult


def _axes_labels(res: LaueResult):
    if res.detector.kind == "cylinder":
        return "s (mm, arc length)", "v (mm)"
    return "x (mm)", "y (mm)"


def plot_pattern(res: LaueResult, ax=None, scale: str = "log", min_rel: float = 1e-3, n_labels: int = 15,
                 size: float = 60.0, flip_h: bool = False, title: str | None = None, label_fontsize: float = 8):
    """Draw the spots as dots; area and darkness show the intensity (scale='log' or 'linear').

    min_rel: do not draw spots weaker than this fraction of the strongest. n_labels: number of spots to index.
    size: dot size of the strongest spot. flip_h: mirror left-right (to match the plate seen from behind
    or the orientation of a scanned image).

    スポットを点で描く．点の面積と濃さが強度 (scale='log' か 'linear')．
    flip_h: 左右を反転 (IP を裏から見た向きや読み取り画像の向きに合わせるとき)
    """
    if ax is None:
        _, ax = plt.subplots(1, 1, figsize=(7, 5), layout="constrained")
    df = res.spots[res.spots["I_rel"] >= min_rel]
    u = -df["u"].to_numpy() if flip_h else df["u"].to_numpy()
    v = df["v"].to_numpy()
    r = df["I_rel"].to_numpy()
    if scale == "log":
        w = (np.log10(r) - np.log10(min_rel)) / -np.log10(min_rel)
    else:
        w = r
    w = np.clip(w, 0.02, 1)
    order = np.argsort(w)
    ax.scatter(u[order], v[order], s=size * w[order], c=w[order], cmap="Greys", vmin=-0.15, vmax=1,
               edgecolors="none", zorder=3, clip_on=True)
    W, H = res.detector.outline()
    ax.plot([0], [0], "+", color="C1", ms=10, mew=1.2, zorder=4)  # beam position (centre)
    for i in range(min(n_labels, len(df))):
        h, k, l = df.iloc[i][["h", "k", "l"]].astype(int)
        ax.annotate(f"{h}{k}{l}" if max(abs(h), abs(k), abs(l)) < 10 else f"{h},{k},{l}",
                    (u[i], v[i]), xytext=(3, 3), textcoords="offset points", fontsize=label_fontsize, color="C0", zorder=5)
    # the axes frame itself is the edge of the plate
    ax.set_xlim(-W / 2, W / 2)
    ax.set_ylim(-H / 2, H / 2)
    ax.set_aspect("equal")
    xl, yl = _axes_labels(res)
    ax.set_xlabel(xl)
    ax.set_ylabel(yl)
    o = res.orientation
    ax.set_title(title or f"{res.crystal.name}, {res.source.target} {res.source.kV:g} kV, "
                          f"{o.toward_source[0]}{o.toward_source[1]} to source", loc="left")
    ax.tick_params(labelleft=True, labelbottom=True, which="both", pad=6, direction="in",
                   bottom=True, top=True, left=True, right=True)
    ax.grid(color="k", linestyle=":", linewidth=0.5)
    return ax


def render_image(res: LaueResult, pixel: float = 0.1, spot_sigma: float = 0.3, flip_h: bool = False):
    """Array that looks like an imaging-plate image (linear intensity). pixel and spot_sigma in mm.
    Returns (image, extent).

    IP の画像のように描く配列 (強度は線形)．pixel と spot_sigma は mm．戻り値 (image, extent)．
    """
    W, H = res.detector.outline()
    nx, ny = int(round(W / pixel)), int(round(H / pixel))
    img = np.zeros((ny, nx))
    xs = (np.arange(nx) + 0.5) * pixel - W / 2
    ys = (np.arange(ny) + 0.5) * pixel - H / 2
    rad = int(np.ceil(4 * spot_sigma / pixel))
    for _, row in res.spots.iterrows():
        u = -row["u"] if flip_h else row["u"]
        ix, iy = int((u + W / 2) / pixel), int((row["v"] + H / 2) / pixel)
        x0, x1 = max(ix - rad, 0), min(ix + rad + 1, nx)
        y0, y1 = max(iy - rad, 0), min(iy + rad + 1, ny)
        if x0 >= x1 or y0 >= y1:
            continue
        gx = np.exp(-0.5 * ((xs[x0:x1] - u) / spot_sigma) ** 2)
        gy = np.exp(-0.5 * ((ys[y0:y1] - row["v"]) / spot_sigma) ** 2)
        img[y0:y1, x0:x1] += row["I"] * np.outer(gy, gx)
    return img, (-W / 2, W / 2, -H / 2, H / 2)


def show_image(res: LaueResult, ax=None, gamma: float = 0.3, **kw):
    """Show render_image in grey scale (gamma lifts weak spots).
    render_image を灰色で描く (gamma で弱いスポットを持ち上げる)．"""
    img, ext = render_image(res, **kw)
    if ax is None:
        _, ax = plt.subplots(1, 1, figsize=(7, 5), layout="constrained")
    m = img.max() if img.max() > 0 else 1
    ax.imshow((img / m) ** gamma, extent=ext, origin="lower", cmap="Greys", vmin=0, vmax=1)
    xl, yl = _axes_labels(res)
    ax.set_xlabel(xl)
    ax.set_ylabel(yl)
    ax.set_title(f"{res.crystal.name} (simulated IP image)", loc="left")
    return ax
