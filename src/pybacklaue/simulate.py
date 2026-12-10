"""Calculation of the Laue pattern.

Laue condition: with k0 = ẑ/λ, k = k0 + G and |k| = |k0|, the wavelength is λ = −2 G_z / |G|².
G vectors in the same direction (hkl and n·hkl) fall on the same spot (harmonics), so the intensities are
summed for each primitive hkl.

Intensity of one reflection (integrated intensity with white X-rays)
    I = i(λ) · λ⁴ · |F(hkl, λ)|² · P(2θ) / (2 sin²θ) · A(λ)
- i(λ): spectrum of the source (source.py)
- λ⁴/(2 sin²θ): term that includes the Lorentz factor of the Laue method
- P = (1 + cos²2θ)/2: polarisation factor for an unpolarised beam
- A = 1/[μ(λ)(1 + sinα/sinβ)]: absorption for reflection from a thick crystal (α incidence angle,
  β exit angle; the surface is given by surface_normal)

ラウエパターンの計算．
ラウエ条件: k0 = ẑ/λ，k = k0 + G，|k| = |k0| から λ = −2 G_z / |G|²．
同じ向きの G (hkl と n·hkl) は同じスポットに重なる (高調波) ので，既約な hkl ごとに強度を足す．

1 本の反射の強度 (白色 X 線の積分強度)
    I = i(λ) · λ⁴ · |F(hkl, λ)|² · P(2θ) / (2 sin²θ) · A(λ)
- i(λ): 線源のスペクトル (source.py)
- λ⁴/(2 sin²θ): ラウエ法のローレンツ因子を含む項
- P = (1 + cos²2θ)/2: 非偏光の偏光因子
- A = 1/[μ(λ)(1 + sinα/sinβ)]: 厚い結晶の反射の吸収 (α 入射角，β 出射角．表面は surface_normal)
"""
from __future__ import annotations

from dataclasses import dataclass, field
from math import gcd

import numpy as np
import pandas as pd

from ._lang import tr
from .crystal import Crystal
from .geometry import CylinderDetector, FlatDetector, Orientation
from .source import Source


@dataclass
class LaueResult:
    """Result of simulate(). / simulate() の結果．

    spots: one row per primitive hkl (harmonics summed), strongest first / 既約 hkl ごと．強度の大きい順
    reflections: every reflection including harmonics / 高調波を含む全反射
    fig, axes, fit, image: filled by show, show_both and show_overlay (None after simulate alone).
        fig: the figure. axes: dict with 'pattern' and, if drawn, 'setup'. fit: FitResult. image: MeasuredImage
    """

    crystal: Crystal
    orientation: Orientation
    source: Source
    detector: object
    spots: pd.DataFrame
    reflections: pd.DataFrame = field(repr=False)
    fig: object = field(repr=False, default=None)
    axes: dict = field(repr=False, default=None)
    fit: object = field(repr=False, default=None)
    image: object = field(repr=False, default=None)

    def top(self, n=20):
        """The n strongest spots. / 強い順に n 個の斑点．"""
        return self.spots.head(n)

    def describe(self) -> str:
        """Text summary of the conditions. / 条件の要約．"""
        U = self.orientation
        return "\n".join([
            self.crystal.summary(),
            tr(f"orientation: toward source {U.toward_source}, up {U.up}, rx={U.rx:g} ry={U.ry:g} rz={U.rz:g}°",
               f"方位: 線源向き {U.toward_source}，上 {U.up}，rx={U.rx:g} ry={U.ry:g} rz={U.rz:g}°"),
            tr(f"source: {self.source}", f"線源: {self.source}"),
            tr(f"detector: {self.detector}", f"検出器: {self.detector}"),
            tr(f"{len(self.spots)} spots ({len(self.reflections)} reflections)",
               f"スポット {len(self.spots)} 個 (反射 {len(self.reflections)} 本)"),
        ])


def ipx_angles(x, y, L):
    """Angles (deg), defined as in IPX-Ray3 Laue Alignment, from the coordinates (x, y) on the plane-converted
    image (mm, origin at the beam, right and up positive) and the sample distance L.

    - alpha: tilt of the plane normal from the beam axis. A = atan(r/L), α = A/2
    - beta: direction of the tilt, counter-clockwise from the right of the image, 0–360°
    - gamma, delta: goniometer corrections up/down and left/right (IPX-LC manual, appendix A, eqs. (1), (2))

    平面展開した画像の座標 (x, y) (mm，原点はビーム，右・上が正) と試料距離 L から，
    IPX-Ray3 Laue Alignment と同じ定義の角度 (deg) を返す．

    - alpha: 面法線とビーム軸の傾き．A = atan(r/L)，α = A/2 (IPX-Ray3 操作編 図26)
    - beta: 面法線が傾く向き．画像の右を 0° として反時計回り，0–360° (同 図26)
    - gamma, delta: 上下・左右のゴニオ補正角 (IPX-LC マニュアル 付録 A の式 (1)・(2))
    """
    x = np.asarray(x, float)
    y = np.asarray(y, float)
    r2 = x**2 + y**2
    r = np.sqrt(r2)
    alpha = np.degrees(np.arctan2(r, L)) / 2
    beta = np.degrees(np.arctan2(y, x)) % 360
    w = np.sqrt(L**2 + r2) - L
    with np.errstate(invalid="ignore", divide="ignore"):
        gamma = np.where(r2 > 0, np.arctan(y * w / r2), 0.0)
        # eq. (2) δ = atan((x/y) sinγ); at y = 0 use the limit atan(x w / r²)
        delta = np.where(np.abs(y) > 1e-12, np.arctan(np.where(np.abs(y) > 1e-12, x / np.where(y == 0, 1, y), 0) * np.sin(gamma)),
                         np.where(r2 > 0, np.arctan(x * w / np.where(r2 == 0, 1, r2)), 0.0))
    return {"alpha": alpha, "beta": beta, "gamma": np.degrees(gamma), "delta": np.degrees(delta)}


def _empty_frames():
    """Empty spots and reflections tables with the same columns and dtypes as a normal result."""
    def frame(ints, floats, strs=()):
        cols = {c: pd.Series(dtype=int) for c in ints}
        cols.update({c: pd.Series(dtype=float) for c in floats})
        cols.update({c: pd.Series(dtype=str) for c in strs})
        return pd.DataFrame(cols)

    spots = frame(["h", "k", "l", "n_strong"], ["u", "v", "x_plane", "y_plane", "two_theta", "lam_long", "I",
                                                "alpha", "beta", "gamma", "delta", "I_rel"], ["n_list"])
    spots = spots[["h", "k", "l", "u", "v", "x_plane", "y_plane", "two_theta", "lam_long", "I", "n_list", "n_strong",
                   "alpha", "beta", "gamma", "delta", "I_rel"]]
    refl = frame(["h", "k", "l", "n", "ph", "pk", "pl"], ["lam", "d", "absF", "u", "v", "x_plane", "y_plane", "two_theta", "I"])
    return spots, refl


def _hkl_grid(crystal: Crystal, gmax: float) -> np.ndarray:
    A = crystal.A
    hmax = [int(np.floor(gmax * np.linalg.norm(A[:, i]))) for i in range(3)]
    r = [np.arange(-m, m + 1) for m in hmax]
    hkl = np.stack(np.meshgrid(*r, indexing="ij"), -1).reshape(-1, 3)
    hkl = hkl[np.any(hkl != 0, axis=1)]
    return hkl


def simulate(crystal: Crystal, orientation: Orientation | None = None, source: Source | None = None,
             detector=None, absorption: bool = True, anomalous: bool = True,
             surface_normal: tuple | None = None, dmin: float | None = None,
             rel_cut: float = 1e-4) -> LaueResult:
    """Calculate the Laue pattern.

    crystal, orientation, source, detector: Crystal, Orientation, Source, CylinderDetector or FlatDetector.
        Omitted ones take their defaults (W tube 25 kV, cylindrical plate at 40 mm).
    absorption: include absorption in the sample (intensities jump at absorption edges). The correction is for
        reflection from a thick crystal; it is not applied with a transmission detector (FlatDetector(back=False))
    anomalous: include anomalous dispersion f', f''
    surface_normal: outward normal of the sample surface (laboratory frame). Default: toward the source (0, 0, -1)
    dmin: lower limit of the d spacing used (Å). Default: λ_min/2 (smaller d cannot reflect)
    rel_cut: drop spots weaker than this fraction of the strongest spot

    ラウエパターンを計算する．
    absorption: 試料の吸収 (吸収端で濃淡が跳ぶ) を入れるか
    surface_normal: 試料表面の外向き法線 (実験室座標)．既定は線源向き (0, 0, -1)
    dmin: 使う面間隔の下限 (Å)．既定は λ_min/2 (これより小さい d は反射しない)
    rel_cut: 既約スポットの強度がこの比 (最大に対して) 未満なら捨てる
    """
    orientation = orientation or Orientation()
    source = source or Source()
    detector = detector or CylinderDetector()
    lam_min, lam_max = source.lam_min, source.lam_max
    if not crystal.atoms:
        raise ValueError(tr("the crystal has no atoms", "結晶に原子が無い"))
    if lam_min >= lam_max:  # the tube voltage is too low to give any wavelength below lam_max
        return LaueResult(crystal, orientation, source, detector, *_empty_frames())
    if not getattr(detector, "back", True):
        absorption = False  # the correction below is for reflection geometry only
    gmax = 2.0 / lam_min if dmin is None else 1.0 / dmin

    hkl = _hkl_grid(crystal, gmax)
    U = orientation.U(crystal)
    G = hkl @ (U @ crystal.B).T  # G in the laboratory frame (1/Å)
    G2 = np.einsum("ij,ij->i", G, G)
    keep = (G2 <= gmax**2) & (G[:, 2] < 0)
    hkl, G, G2 = hkl[keep], G[keep], G2[keep]
    lam = -2.0 * G[:, 2] / G2
    keep = (lam >= lam_min) & (lam <= lam_max)
    hkl, G, G2, lam = hkl[keep], G[keep], G2[keep], lam[keep]

    kdir = np.array([0, 0, 1.0]) + lam[:, None] * G  # unit vectors of the diffracted beams
    kdir /= np.linalg.norm(kdir, axis=1)[:, None]
    u, v, hit = detector.project(kdir)
    hkl, G, G2, lam, kdir, u, v = hkl[hit], G[hit], G2[hit], lam[hit], kdir[hit], u[hit], v[hit]

    if len(hkl) == 0:
        return LaueResult(crystal, orientation, source, detector, *_empty_frames())

    two_theta = np.degrees(np.arccos(np.clip(kdir[:, 2], -1, 1)))
    sin_t = np.sqrt(G2) * lam / 2.0
    F = crystal.structure_factor(hkl, lam, anomalous=anomalous)
    P = (1 + np.cos(np.radians(two_theta)) ** 2) / 2
    I = source.intensity(lam) * lam**4 * np.abs(F) ** 2 * P / (2 * sin_t**2)
    if absorption:
        n = np.array(surface_normal if surface_normal is not None else (0, 0, -1.0), float)
        n /= np.linalg.norm(n)
        sin_a = np.clip(-n[2], 1e-6, None)  # sine of the angle between the incident beam (+z) and the surface
        sin_b = kdir @ n  # sine of the angle between the exit beam and the surface (outward positive)
        ok = sin_b > 1e-6
        mu = crystal.mu_linear(lam)
        A = np.where(ok, 1.0 / (mu * (1 + sin_a / np.where(ok, sin_b, 1.0))), 0.0)
        I = I * A

    # drop reflections with nearly zero intensity (extinction rules); only the surviving orders go to n_list
    live = I > 1e-12 * I.max() if I.max() > 0 else np.ones(len(I), bool)
    hkl, lam, G2, F, u, v, two_theta, I, kdir = (hkl[live], lam[live], G2[live], F[live], u[live], v[live],
                                                 two_theta[live], I[live], kdir[live])
    # coordinates on the plane-converted image: where the diffracted beam meets a plane at distance L from the sample
    L = detector.distance
    with np.errstate(invalid="ignore", divide="ignore"):
        xp = np.where(kdir[:, 2] < 0, L * kdir[:, 0] / -kdir[:, 2], np.nan)
        yp = np.where(kdir[:, 2] < 0, L * kdir[:, 1] / -kdir[:, 2], np.nan)
    g = np.array([gcd(gcd(int(a), int(b)), int(c)) for a, b, c in hkl])
    prim = hkl // g[:, None]
    refl = pd.DataFrame({"h": hkl[:, 0], "k": hkl[:, 1], "l": hkl[:, 2], "n": g,
                         "ph": prim[:, 0], "pk": prim[:, 1], "pl": prim[:, 2],
                         "lam": lam, "d": 1 / np.sqrt(G2), "absF": np.abs(F),
                         "u": u, "v": v, "x_plane": xp, "y_plane": yp, "two_theta": two_theta, "I": I})
    agg = refl.groupby(["ph", "pk", "pl"]).agg(
        u=("u", "first"), v=("v", "first"), x_plane=("x_plane", "first"), y_plane=("y_plane", "first"),
        two_theta=("two_theta", "first"),
        lam_long=("lam", "max"), I=("I", "sum"),
        n_list=("n", lambda s: ",".join(str(x) for x in sorted(s))),
        n_strong=("I", "idxmax"),
    ).reset_index().rename(columns={"ph": "h", "pk": "k", "pl": "l"})
    agg["n_strong"] = refl.loc[agg["n_strong"], "n"].to_numpy()  # the order that contributes most
    ang = ipx_angles(agg["x_plane"].to_numpy(), agg["y_plane"].to_numpy(), L)
    for k_, v_ in ang.items():
        agg[k_] = v_
    imax = agg["I"].max()
    agg["I_rel"] = agg["I"] / imax if imax > 0 else 0.0
    agg = agg[agg["I_rel"] >= rel_cut].sort_values("I", ascending=False).reset_index(drop=True)
    return LaueResult(crystal, orientation, source, detector, agg, refl)
