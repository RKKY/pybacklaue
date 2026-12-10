"""Laboratory frame, sample orientation, and detectors (cylindrical imaging plate and flat plate).

Laboratory frame (right-handed)
- z: direction of the X-ray beam (source → sample)
- y: vertical, up
- x: to the right when looking from the sample toward the imaging plate (the source side)
Lengths are in mm.

実験室座標系，試料の方位，検出器 (円筒 IP と平板)．
実験室座標系 (右手系)
- z: X 線の進む向き (線源 → 試料)
- y: 鉛直上向き
- x: 試料から IP (線源側) を見たときの右向き
長さは mm．
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ._lang import tr


# ---------------------------------------------------------------- orientation
def _rot(axis: str, deg: float) -> np.ndarray:
    t = np.radians(deg)
    c, s = np.cos(t), np.sin(t)
    if axis == "x":
        return np.array([[1, 0, 0], [0, c, -s], [0, s, c]])
    if axis == "y":
        return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])


def _vec(crystal, kind_vec) -> np.ndarray:
    """("hkl", (h,k,l)) is a plane normal, ("uvw", (u,v,w)) a direct-lattice direction. Returned in crystal Cartesian axes.
    ("hkl", (h,k,l)) は面の法線，("uvw", (u,v,w)) は実格子の方向．結晶直交座標で返す．"""
    kind, v = kind_vec
    v = np.asarray(v, float)
    if kind == "hkl":
        return crystal.B @ v
    if kind == "uvw":
        return crystal.A @ v
    raise ValueError(tr("give ('hkl', (h,k,l)) or ('uvw', (u,v,w))", "('hkl', (h,k,l)) か ('uvw', (u,v,w)) で指定する"))


@dataclass
class Orientation:
    """Sample orientation.

    toward_source: direction that faces the X-ray source (in back reflection its spot comes to the centre)
    up: direction brought closest to vertical up (its component perpendicular to toward_source is used)
    rx, ry, rz: extra rotations (deg) applied afterwards, in this order: about the laboratory x axis
                (horizontal axis: tilt up/down), y axis (vertical axis: swing left/right), z axis (beam axis).

    試料の方位．
    toward_source: 線源の方を向く方向 (背面反射ではこの面のスポットが中心に来る)
    up: 鉛直上向きに近づける方向 (toward_source に直交する成分を使う)
    rx, ry, rz: そのあとに足す回転 (deg)．実験室の x (水平軸まわり＝上下のあおり)，
                y (鉛直軸まわり＝左右の振り)，z (ビーム軸まわり) の順にかける．
    """

    toward_source: tuple = ("hkl", (0, 0, 1))
    up: tuple = ("uvw", (1, 0, 0))
    rx: float = 0.0
    ry: float = 0.0
    rz: float = 0.0

    def U(self, crystal) -> np.ndarray:
        """Rotation matrix from crystal Cartesian axes to the laboratory frame. / 結晶直交座標 → 実験室座標の回転行列．"""
        n = _vec(crystal, self.toward_source)
        u = _vec(crystal, self.up)
        if not np.linalg.norm(n) > 0 or not np.linalg.norm(u) > 0:
            raise ValueError(tr("toward_source and up must not be (0, 0, 0)", "toward_source と up に (0, 0, 0) は使えない"))
        n = n / np.linalg.norm(n)
        u = u / np.linalg.norm(u)
        u = u - (u @ n) * n
        if np.linalg.norm(u) < 1e-8:
            raise ValueError(tr("up is parallel to toward_source", "up が toward_source と平行"))
        u = u / np.linalg.norm(u)
        r = np.cross(u, n)  # laboratory: n → -z, u → +y, r = y × (-z) = -x
        # map the orthonormal crystal basis (r, u, n) onto the laboratory (-x, y, -z)
        Mc = np.column_stack([r, u, n])
        Ml = np.column_stack([[-1, 0, 0], [0, 1, 0], [0, 0, -1]])
        U0 = Ml @ Mc.T
        R = _rot("z", self.rz) @ _rot("y", self.ry) @ _rot("x", self.rx)
        return R @ U0


# ---------------------------------------------------------------- detectors
@dataclass
class CylinderDetector:
    """Cylindrical imaging plate with a vertical axis. Defaults follow the Rigaku IPX-LC Laue camera.

    radius: radius of the cylinder (mm); half of the camera diameter 114.6 mm
    distance: distance from the sample to the centre of the plate (mm). If equal to radius the sample is on the axis
    arc: length along the circumference (mm). height: vertical length (mm)
    hole_radius: radius of the shadow of the collimator at the centre (mm); a provisional value
    Coordinates (s, v): s is the arc length from the centre of the plate (right is positive), v the height (up is positive).

    円筒の IP (軸は鉛直)．既定値は IPX-LC．
    radius: 円筒の半径 (mm)．カメラ径 114.6 mm の半分
    distance: 試料から IP 中央までの距離 (mm)．radius と同じなら試料は円筒の軸上
    arc: 円周方向の長さ (mm)．height: 縦の長さ (mm)
    座標 (s, v): s は IP 中央から円周に沿った弧長 (右が正)，v は高さ (上が正)．
    """

    radius: float = 57.3
    distance: float = 40.0
    arc: float = 120.0
    height: float = 80.0
    hole_radius: float = 5.0
    kind: str = "cylinder"

    def project(self, d: np.ndarray):
        """Unit vectors of the diffracted beams d (N,3) → (s, v, hit). / 回折線の単位ベクトル d (N,3) → (s, v, hit)．"""
        R = self.radius
        zc = R - self.distance  # z of the cylinder axis (the plate centre is at z = -distance)
        dx, dy, dz = d.T
        a = dx**2 + dz**2
        b = -2 * dz * zc
        c = zc**2 - R**2
        with np.errstate(invalid="ignore", divide="ignore"):
            t = (-b + np.sqrt(b**2 - 4 * a * c)) / (2 * a)
        px, py, pz = t * dx, t * dy, t * dz
        phi = np.arctan2(px, -(pz - zc))
        s, v = R * phi, py
        hit = np.isfinite(t) & (t > 0) & (pz - zc < 0) & (np.abs(s) <= self.arc / 2) & (np.abs(v) <= self.height / 2)
        hit &= np.hypot(s, v) >= self.hole_radius
        return s, v, hit

    def outline(self):
        return self.arc, self.height

    def __str__(self):
        return tr(f"cylindrical IP (radius {self.radius:g} mm, sample distance {self.distance:g} mm, "
                  f"{self.arc:g} × {self.height:g} mm, central shadow radius {self.hole_radius:g} mm)",
                  f"円筒 IP (半径 {self.radius:g} mm，試料距離 {self.distance:g} mm，{self.arc:g} × {self.height:g} mm，"
                  f"中央の影 半径 {self.hole_radius:g} mm)")


@dataclass
class FlatDetector:
    """Flat detector. back=True is back reflection (source side), False is transmission. Coordinates (x, y) in mm.
    hole_radius: radius of the central hole or beam stop (mm).
    In transmission (back=False) simulate() does not apply the absorption correction, which is written for
    reflection from a thick crystal. / 透過 (back=False) では，simulate() は吸収の補正をかけない．

    平板の検出器．back=True で背面反射 (線源側)，False で透過側．座標 (x, y) mm．
    """

    distance: float = 40.0
    width: float = 120.0
    height: float = 80.0
    back: bool = True
    hole_radius: float = 0.0
    kind: str = "flat"

    @classmethod
    def converted(cls, width: float = 240.0, height: float = 80.0, distance: float = 40.0):
        """Flat plate equivalent to the plane-converted image of the IPX-Ray3 reader software ("240 Converted").

        The default 240 × 80 mm is the size of an image read at 120 × 80 mm / 200 μm (1200 × 400 pixels).
        A measured Ce5Si3 (001) image of this kind agreed with a projection onto a flat plate at about 40 mm
        from the sample. For other reader settings use (number of pixels) × (pixel size).

        IPX-Ray3 の平面展開 (240 Converted) に相当する平板．
        既定の 240 × 80 mm は，読み取り 120 × 80 mm / 200 μm の画像 (1200 × 400 ピクセル) の大きさ．
        Ce5Si3 (001) の実測で，この画像が「試料から距離 約 40 mm の平板への投影」として計算と合うことを確かめた．
        ほかの読み取りの設定では，画像のピクセル数 × 分解能で決める．
        """
        return cls(distance=distance, width=width, height=height, back=True)

    def project(self, d: np.ndarray):
        dx, dy, dz = d.T
        zp = -self.distance if self.back else self.distance
        with np.errstate(invalid="ignore", divide="ignore"):
            t = zp / dz
            x, y = t * dx, t * dy  # a beam parallel to the plate (dz = 0) gives inf × 0 = nan; it is dropped by hit below
        hit = np.isfinite(t) & (t > 0) & (np.abs(x) <= self.width / 2) & (np.abs(y) <= self.height / 2)
        hit &= np.hypot(x, y) >= self.hole_radius
        return x, y, hit

    def outline(self):
        return self.width, self.height

    def __str__(self):
        return tr(f"flat plate ({'back reflection' if self.back else 'transmission'}, distance {self.distance:g} mm, "
                  f"{self.width:g} × {self.height:g} mm)",
                  f"平板 ({'背面' if self.back else '透過'}，距離 {self.distance:g} mm，{self.width:g} × {self.height:g} mm)")
