"""Real-space views: a plane (hkl) and a direction [uvw] in the unit cell, and the crystal inside the camera.
Text inside figures is always English.

実空間で見る図：単位胞の中の面 (hkl) と方向 [uvw]，装置の中での結晶の向き．

図中の文字は常に英語．
"""
from __future__ import annotations

from itertools import product

import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d.art3d import Poly3DCollection

from .crystal import Crystal
from .geometry import CylinderDetector, Orientation

_EDGES = [(a, b) for a in product((0, 1), repeat=3) for b in product((0, 1), repeat=3)
          if sum(abs(np.subtract(a, b))) == 1 and a < b]
_AXIS_COLORS = {"a": "C1", "b": "C2", "c": "C0"}


def _plane_polygon(hkl) -> np.ndarray:
    """Polygon (fractional coordinates) cut from the unit cell by the (hkl) plane nearest to the origin.
    With negative indices the origin is moved to the opposite corner along that axis, as is customary.

    面 (hkl) のうち原点にいちばん近い 1 枚が単位胞を切る多角形 (分率座標)．

    負の指数があるときは，慣例どおり原点をその軸の反対側の角に移す．
    """
    h = np.asarray(hkl, float)
    c = 1.0 + h[h < 0].sum()
    pts = []
    for a, b in _EDGES:
        a, b = np.array(a, float), np.array(b, float)
        da, db = h @ a - c, h @ b - c
        if abs(da - db) < 1e-12:
            continue
        t = da / (da - db)
        if -1e-9 <= t <= 1 + 1e-9:
            pts.append(a + t * (b - a))
    if len(pts) < 3:
        return np.empty((0, 3))
    pts = np.unique(np.round(pts, 9), axis=0)
    return pts


def _order_polygon(xyz: np.ndarray, normal: np.ndarray) -> np.ndarray:
    cen = xyz.mean(axis=0)
    n = normal / np.linalg.norm(normal)
    e1 = xyz[0] - cen
    e1 -= (e1 @ n) * n
    e1 /= np.linalg.norm(e1)
    e2 = np.cross(n, e1)
    ang = np.arctan2((xyz - cen) @ e2, (xyz - cen) @ e1)
    return xyz[np.argsort(ang)]


def _fmt(kind, v) -> str:
    if all(abs(x) < 10 and float(x).is_integer() for x in v):
        s = "".join(str(int(x)) for x in v)
    else:  # an index with two digits or a fraction: separate all of them
        s = ",".join(f"{x:g}" for x in v)
    return f"({s})" if kind == "hkl" else f"[{s}]"


def _set_equal(ax, pts: np.ndarray, pad: float = 0.05, center=None):
    """Equal scale on the three axes. With center, the ranges are symmetric about that point.
    縦横奥行きの縮尺をそろえる．center を渡すと，その点が図の中心に来るよう範囲を対称に取る．"""
    lo, hi = pts.min(axis=0), pts.max(axis=0)
    if center is not None:
        c = np.asarray(center, float)
        half = np.maximum(hi - c, c - lo)
        lo, hi = c - half, c + half
    span = np.maximum(hi - lo, 1e-6)
    lo, hi = lo - pad * span, hi + pad * span
    ax.set_xlim(lo[0], hi[0])
    ax.set_ylim(lo[1], hi[1])
    ax.set_zlim(lo[2], hi[2])
    ax.set_box_aspect(hi - lo)


def _face_verts(i: int, side: int) -> list[tuple]:
    """Four corners (in order) of the face x_i = side in fractional coordinates. / 分率座標で x_i = side の面の 4 頂点．"""
    j, k = [m for m in range(3) if m != i]
    out = []
    for a, b in [(0, 0), (1, 0), (1, 1), (0, 1)]:
        f = [0, 0, 0]
        f[i], f[j], f[k] = side, a, b
        out.append(tuple(f))
    return out


def _draw_cell(ax, crystal: Crystal, M: np.ndarray, origin=np.zeros(3), atoms: bool = True, lw: float = 0.8,
               view=None, face_alpha: float = 0.0, back_faces: bool = False):
    """M: fractional coordinates → figure coordinates (3×3). Returns the drawn corners.

    view: unit vector toward the viewer (figure coordinates). If given, hidden edges are drawn as thin dashed
    lines and the front faces are shaded slightly according to their tilt (when face_alpha > 0), so that the
    front and back of the transparent box can be told apart.

    M: 分率座標 → 図の座標 (3×3)．戻り値は描いた頂点．

    view: 視点の向き (図の座標，視点の側を向く単位ベクトル)．渡すと，奥に隠れる辺を細い破線にし，
    手前の面は傾きで濃さを少し変える．面は半透明なので，重なって見えるところは濃くなる (face_alpha > 0 のとき)．透明な箱の前後が分かるようにするため．
    """
    corners = np.array([origin + M @ np.array(f, float) for f in product((0, 1), repeat=3)])
    center = origin + M @ np.full(3, 0.5)
    front = {}
    for i in range(3):
        for side in (0, 1):
            xyz = np.array([origin + M @ np.array(f, float) for f in _face_verts(i, side)])
            n = np.cross(M[:, (i + 1) % 3], M[:, (i + 2) % 3])
            n = n if n @ (xyz.mean(axis=0) - center) > 0 else -n
            n = n / np.linalg.norm(n)
            front[(i, side)] = view is None or n @ view > 1e-9
            if face_alpha > 0 and (back_faces or front[(i, side)]):
                # by default only the front faces are filled; filling the back faces too would muddy the colours
                # front faces are shaded slightly according to their tilt to the line of sight
                shade = 0.7 + 0.3 * abs(n @ view) if (view is not None and front[(i, side)]) else 1.0
                # a face takes the colour of the axis that pierces it (the bc face has the colour of a)
                ax.add_collection3d(Poly3DCollection([xyz], facecolor=_AXIS_COLORS["abc"[i]], alpha=face_alpha * shade,
                                                     edgecolor="none"))
    for a, b in _EDGES:
        p, q = origin + M @ np.array(a, float), origin + M @ np.array(b, float)
        d = next(m for m in range(3) if a[m] != b[m])
        hidden = all(not front[(j, a[j])] for j in range(3) if j != d)
        if hidden:
            ax.plot(*np.column_stack([p, q]), color="0.45", lw=lw * 0.7, ls=(0, (3, 2)))
        else:
            ax.plot(*np.column_stack([p, q]), color="k", lw=lw)
    if atoms:
        elements = list(dict.fromkeys(at.element for at in crystal.atoms))
        for i, el in enumerate(elements):
            f = np.array([at.xyz for at in crystal.atoms if at.element == el])
            Z = next(at.Z for at in crystal.atoms if at.element == el)
            p = origin + f @ M.T
            ax.scatter(p[:, 0], p[:, 1], p[:, 2], s=12 + 1.6 * Z, color=f"C{(i + 3) % 8}", alpha=0.85,
                       edgecolors="k", linewidths=0.3, label=el, depthshade=False)
    return corners


def _arrow(ax, p0, v, color, label=None, ls="-", lw=1.8):
    ax.quiver(*p0, *v, color=color, arrow_length_ratio=0.12, linewidths=lw, linestyles=ls)
    if label:
        ax.text(*(np.asarray(p0) + 1.08 * np.asarray(v)), label, color=color, fontsize=10, ha="center", va="center")


def plot_cell(crystal: Crystal, hkl=None, uvw=None, ax=None, atoms: bool = True, title: str | None = None):
    """Draw the unit cell in real space with planes (hkl), their normals, and directions [uvw].

    hkl, uvw: one triple (h, k, l) or a list of triples.
    The normal of a plane (the direction of the reciprocal-lattice vector G) and the direct-lattice direction
    with the same indices are in general not parallel except in cubic crystals; this figure shows that.

    単位胞を実空間で描き，面 (hkl) とその法線，方向 [uvw] を重ねる．

    hkl, uvw はそれぞれ 1 組 (h, k, l) か，複数の組のリスト．
    面の法線 (逆格子ベクトル G の向き) と同じ指数の実格子の方向 [hkl] は，立方晶以外では一般に平行でない．
    それを目で確かめるための図．
    """
    if ax is None:
        fig = plt.figure(figsize=(6, 6), layout="constrained")
        ax = fig.add_subplot(projection="3d")
    A = crystal.A
    pts = [_draw_cell(ax, crystal, A, atoms=atoms)]
    L = max(crystal.cell[:3])
    for i, name in enumerate("abc"):
        _arrow(ax, np.zeros(3), A[:, i], _AXIS_COLORS[name], name)

    def as_list(v):
        if v is None:
            return []
        v = np.asarray(v, float)
        return [v] if v.ndim == 1 else list(v)

    cen = A @ np.full(3, 0.5)
    for i, h in enumerate(as_list(hkl)):
        col = ["C3", "C5", "C4"][i % 3]
        poly = _plane_polygon(h)
        G = crystal.B @ h
        n = G / np.linalg.norm(G)
        if len(poly):
            xyz = _order_polygon(poly @ A.T, n)
            ax.add_collection3d(Poly3DCollection([xyz], facecolor=col, alpha=0.25, edgecolor=col, linewidths=1.2))
            p0 = xyz.mean(axis=0)
        else:
            p0 = cen
        _arrow(ax, p0, 0.45 * L * n, col, f"{_fmt('hkl', h)} normal")
        pts.append((p0 + 0.5 * L * n)[None, :])
    for i, u in enumerate(as_list(uvw)):
        v = A @ u
        v = v / np.linalg.norm(v) * min(np.linalg.norm(v), 1.2 * L)
        _arrow(ax, np.zeros(3), v, "k", _fmt("uvw", u), ls="--")
        pts.append(v[None, :])
    _set_equal(ax, np.vstack(pts))
    ax.set_xlabel("x (Å)")
    ax.set_ylabel("y (Å)")
    ax.set_zlabel("z (Å)")
    if atoms:
        ax.legend(loc="upper left", fontsize=9, fancybox=True)
    ax.set_title(title or f"{crystal.name}: unit cell (real space)", loc="left")
    ax.view_init(elev=18, azim=-60)
    return ax


def _lab(v):
    """Laboratory frame (x right, y up, z beam) → figure coordinates (beam, right, up); a cyclic permutation.
    実験室座標 (x 右, y 上, z ビーム) → 図の座標 (ビーム, 右, 上)．巡回置換なので右手系のまま．"""
    v = np.asarray(v, float)
    return np.stack([v[..., 2], v[..., 0], v[..., 1]], axis=-1)


def _cube() -> Crystal:
    """Placeholder cubic cell used when no crystal is given. / 結晶の入力がないときの仮の単位胞 (立方体)．"""
    return Crystal("cubic cell (no crystal given)", (1.0, 1.0, 1.0, 90, 90, 90), [])


def _azim(beam_from: str, azim: float) -> float:
    """Choose the viewpoint so that the source is on the right ('right') or the left ('left') of the figure.
    beam_from='right' なら線源が図の右，'left' なら左に来るように視点を決める．"""
    if beam_from not in ("right", "left"):
        raise ValueError("beam_from must be 'right' or 'left' / beam_from は 'right' か 'left'")
    return abs(azim) if beam_from == "right" else -abs(azim)


def plot_setup(crystal: Crystal | None = None, orientation: Orientation | None = None, detector=None, ax=None,
               cell_size: float = 30.0, atoms: bool = False, title: str | None = None,
               beam_from: str = "left", elev: float = 25.0, azim: float = 90.0, frame: bool = False,
               cell_alpha: float = 0.25, center_cell: bool = False):
    """Draw the crystal inside the camera: imaging plate, incident beam, and an enlarged unit cell with its
    a, b, c axes at the sample position.

    The shape of the cell (ratios and angles) follows the lattice constants; crystal=None draws a cube.
    cell_size: length in mm (on the figure, not the real size) of the longest cell edge.
    beam_from: 'right' or 'left', the side of the figure from which the X-rays come.
    frame: True shows the background axes and grid.
    cell_alpha: opacity of the cell faces (0 = transparent). The three visible faces take the colour of the
        axis that pierces them (a orange, b green, c blue); hidden edges are grey dashed lines.
    center_cell: True puts the cell at the centre of the figure. Default: the centre of everything drawn.
    elev, azim: viewpoint (deg). With azim=90 the beam is horizontal on the figure.

    装置の中での結晶の向きを描く：IP，入射ビーム，試料位置に拡大した単位胞と a, b, c 軸．

    単位胞の形 (a, b, c の比と角度) は入力した結晶の格子定数のとおりに描く．crystal=None なら立方体．
    cell_size: 単位胞のいちばん長い辺を図の上で何 mm に描くか (実際の大きさではない)．
    beam_from: 'right' なら X 線が図の右から，'left' なら左から来る向きで眺める．
    frame: True で背景の軸とグリッドを出す．
    cell_alpha: 単位胞の面の濃さ (0 で透明)．手前に見える 3 面を，その面を貫く軸の色 (a 橙，b 緑，c 青) で塗る．
        奥に隠れる辺は灰色の破線で描く．
    center_cell: True で単位胞の中心を図の中心にする (線源と反対の側に余白ができる)．既定は図全体の中心．
    """
    crystal = crystal or _cube()
    orientation = orientation or Orientation()
    detector = detector or CylinderDetector()
    if ax is None:
        fig = plt.figure(figsize=(7, 6), layout="constrained")
        ax = fig.add_subplot(projection="3d")
    U = orientation.U(crystal)
    D = detector.distance
    pts = []
    # --- IP
    if detector.kind == "cylinder":
        R = detector.radius
        zc = R - D
        phi = np.linspace(-detector.arc / 2 / R, detector.arc / 2 / R, 40)
        yy = np.array([-detector.height / 2, detector.height / 2])
        P, Y = np.meshgrid(phi, yy)
        surf = _lab(np.stack([R * np.sin(P), Y, zc - R * np.cos(P)], -1))
    else:
        zp = -D if detector.back else D
        X, Y = np.meshgrid([-detector.width / 2, detector.width / 2], [-detector.height / 2, detector.height / 2])
        surf = _lab(np.stack([X, Y, np.full_like(X, zp)], -1))
    ax.plot_surface(surf[..., 0], surf[..., 1], surf[..., 2], color="C5", alpha=0.15, edgecolor="none")
    pts.append(surf.reshape(-1, 3))
    ax.text(*_lab([0, detector.outline()[1] / 2 + 6, -D if getattr(detector, "back", True) else D]), "IP", color="C5", ha="center")
    # --- beam
    z0 = -(D + 35)
    ax.plot(*np.column_stack([_lab([0, 0, z0]), _lab([0, 0, 0])]), color="C1", lw=1.5)
    _arrow(ax, _lab([0, 0, z0]), _lab([0, 0, 20]), "C1")
    ax.text(*_lab([0, 5, z0]), "X-ray", color="C1", ha="center")
    pts.append(_lab([[0, 0, z0]]))
    # --- unit cell at the sample position (enlarged)
    A = crystal.A
    scale = cell_size / max(crystal.cell[:3])
    M_lab = U @ A * scale
    M = np.column_stack([_lab(M_lab[:, i]) for i in range(3)])
    origin = -M @ np.full(3, 0.5)
    az, el = np.radians(_azim(beam_from, azim)), np.radians(elev)
    view = np.array([np.cos(el) * np.cos(az), np.cos(el) * np.sin(az), np.sin(el)])  # toward the viewer
    corners = _draw_cell(ax, crystal, M, origin=origin, atoms=atoms, lw=1.0, view=view, face_alpha=cell_alpha)
    pts.append(corners)
    cell_bottom = corners[:, 2].min()
    pts.append(np.array([[0.0, 0.0, cell_bottom - 20.0]]))
    for i, name in enumerate("abc"):
        v = M[:, i] / np.linalg.norm(M[:, i]) * (np.linalg.norm(M[:, i]) + 8)
        _arrow(ax, origin, v, _AXIS_COLORS[name], name)
        pts.append((origin + 1.1 * v)[None, :])
    # --- the two specified directions (after the rotations rx, ry, rz)
    for (kind, v), col, lab in [(orientation.toward_source, "C3", "to source"), (orientation.up, "k", "up")]:
        vec = crystal.B @ np.asarray(v, float) if kind == "hkl" else A @ np.asarray(v, float)
        d = _lab(U @ vec)
        d = d / np.linalg.norm(d) * (cell_size * 0.9)
        tag = _fmt(kind, v) + (" normal" if kind == "hkl" else "")
        p0 = np.zeros(3)
        if kind == "hkl":  # draw the plane itself inside the cell too
            poly = _plane_polygon(v)
            if len(poly):
                xyz = _order_polygon(origin + poly @ M.T, d)
                ax.add_collection3d(Poly3DCollection([xyz], facecolor=col, alpha=0.25, edgecolor=col, linewidths=1.0))
                p0 = xyz.mean(axis=0)
        _arrow(ax, p0, d, col, ls="--")
        if lab == "up":
            # put the label above the arrow tip (laboratory y) so that it does not cover the arrow
            tip = p0 + d
            ax.text(tip[0], tip[1], tip[2] + 3.0, f"{tag}\n({lab})", color=col, fontsize=10, ha="center", va="bottom")
        else:
            # put the label below the cell (clear of the beam and normal arrows)
            ax.text(0.0, 0.0, cell_bottom - 13.0, f"{tag} ({lab})", color=col, fontsize=10, ha="center", va="top")
        pts.append(1.3 * d[None, :])
    # default: centre on everything drawn; center_cell=True centres on the cell (sample position)
    _set_equal(ax, np.vstack(pts), center=np.zeros(3) if center_cell else None)
    ax.set_xlabel("z: beam (mm)")
    ax.set_ylabel("x: right (mm)")
    ax.set_zlabel("y: up (mm)")
    o = orientation
    ax.set_title(title or f"{crystal.name} in the camera (rx={o.rx:g}, ry={o.ry:g}, rz={o.rz:g} deg; cell not to scale)",
                 loc="left")
    ax.view_init(elev=elev, azim=_azim(beam_from, azim))  # view from the side
    if not frame:
        ax.set_axis_off()
        ax.set_box_aspect(ax.get_box_aspect(), zoom=1.25)  # enlarge the drawing since the axes are hidden
    return ax


def describe_orientation(crystal: Crystal, orientation: Orientation | None = None) -> str:
    """Which crystal direction [uvw] and which plane normal (hkl) lie along the three laboratory directions
    (toward the source, up, right). The largest component is scaled to 1 (near-integers mean low-index directions).

    実験室の 3 方向 (線源向き，上，右) が，結晶のどの方向 [uvw] とどの面の法線 (hkl) にあたるか．

    最大の成分を 1 にそろえて出す (整数に近ければ低指数の方向)．
    """
    orientation = orientation or Orientation()
    U = orientation.U(crystal)
    A = crystal.A
    lines = ["lab direction      [u v w] (real space)        (h k l) normal (reciprocal)"]
    for name, v in [("to source (-z)", (0, 0, -1)), ("up (+y)", (0, 1, 0)), ("right (+x)", (1, 0, 0))]:
        vc = U.T @ np.array(v, float)  # crystal Cartesian axes
        uvw = np.linalg.solve(A, vc)
        hkl = A.T @ vc
        uvw, hkl = uvw / np.abs(uvw).max(), hkl / np.abs(hkl).max()
        f = lambda x: " ".join(f"{t:+.3f}" for t in np.where(np.abs(x) < 5e-4, 0.0, x))  # noqa: E731
        lines.append(f"{name:<18} [{f(uvw)}]   ({f(hkl)})")
    return "\n".join(lines)


def show_orientation(crystal: Crystal | None = None, orientation: Orientation | None = None, detector=None,
                     beam_from: str = "left", elev: float = 25.0, azim: float = 90.0, frame: bool = False,
                     cell_alpha: float = 0.25, center_cell: bool = False):
    """Draw the crystal inside the camera in one figure and print the table of corresponding directions.

    The view is from the side, slightly above. The default beam_from='left' has the X-rays coming from the left.
    The cell shape follows the lattice constants (enlarged; atoms are not drawn); crystal=None draws a cube.
    The plane facing the source, its normal, and the up direction are drawn too. elev, azim (deg) set the viewpoint.

    装置の中での結晶の向きを 1 枚で描き，対応表を表示する．
    真横のやや上から眺めた図．既定の beam_from='left' は X 線が左から来る向き．'right' ならその逆．
    単位胞の形は入力した格子定数のとおり (拡大．原子は描かない)．crystal=None なら立方体．
    線源に向ける面 (hkl) とその法線，上に向ける方向も重ねる．視点は elev, azim (deg) で変えられる．
    """
    crystal = crystal or _cube()
    orientation = orientation or Orientation()
    fig = plt.figure(figsize=(9, 6), layout="constrained")
    ax = fig.add_subplot(projection="3d")
    o = orientation
    plot_setup(crystal, orientation, detector, ax=ax, beam_from=beam_from, elev=elev, azim=azim, frame=frame,
               cell_alpha=cell_alpha, center_cell=center_cell,
               title=f"{crystal.name} in the camera (rx={o.rx:g}, ry={o.ry:g}, rz={o.rz:g} deg; cell not to scale)")
    print(describe_orientation(crystal, orientation))
    return fig
