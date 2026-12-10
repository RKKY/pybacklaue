"""Read a measured imaging-plate image, overlay the simulation on it, and fit the orientation.

The images handled are those exported by the reader software after plane conversion (e.g. "240 Converted" of
Rigaku IPX-Ray3). A measured Ce5Si3 (001) image of this kind agreed with a projection onto a flat plate at
about 40 mm from the sample with 0.2 mm per pixel. Images of the unrolled cylinder (before conversion) are
not supported yet.

Coordinates
- pixels (px, py): (0, 0) is the top-left corner; right and down are positive.
- image coordinates (x, y) in mm: the origin is the beam centre; right and up are positive.
  With flip_h=True the image is read mirrored left-right.

実測の IP 画像を読み，計算と重ね，向きを合わせる．
対象は読み取りソフトが平面展開して書き出した画像 (IPX-Ray3 の「240 Converted」など)．
Ce5Si3 (001) の実測で，この画像は「試料から距離 約 40 mm の平板への投影，1 ピクセル 0.2 mm」として計算と合うことを確かめた．
円筒のまま (展開前) の画像は，まだ扱わない．

座標の決まり
- ピクセル (px, py): 画像の左上が (0, 0)，右と下が正．
- 画像の座標 (x, y) mm: ビームの中心が原点，右と上が正．flip_h=True なら左右を反転して読む．
"""
from __future__ import annotations

from dataclasses import dataclass, field, replace
from pathlib import Path

import numpy as np
import pandas as pd

from ._lang import tr
from .geometry import FlatDetector, Orientation, _rot
from .simulate import LaueResult, simulate
from .source import Source


# ---------------------------------------------------------------- image
@dataclass
class MeasuredImage:
    """A measured image with its scale and beam centre.

    data: array (ny, nx). pixel: pixel size (mm). center: beam centre (px, py); found by find_center() when None.
    flip_h: read mirrored left-right. dark_spots: spots are dark (as in images exported by IPX-Ray3).

    実測の画像と，その縮尺・中心．
    pixel: 1 ピクセルの大きさ (mm)．center: ビームの中心 (px, py)．None なら find_center() で探す．
    flip_h: 左右を反転して読む．dark_spots: 斑点が暗い (IPX-Ray3 の書き出しはこちら)．
    """

    data: np.ndarray
    pixel: float = 0.2
    center: tuple | None = None
    flip_h: bool = False
    dark_spots: bool = True
    path: str = ""
    _spots: pd.DataFrame | None = field(default=None, repr=False)

    def __post_init__(self):
        self.data = np.asarray(self.data, float)
        if self.center is None:
            self.center = self.find_center()

    # ---- size
    @property
    def shape_px(self):
        """Number of pixels (width, height). / (横, 縦) のピクセル数．"""
        return self.data.shape[1], self.data.shape[0]

    @property
    def size_mm(self):
        """Size (width, height) in mm = number of pixels × pixel. / (横, 縦) の大きさ (mm)．"""
        nx, ny = self.shape_px
        return nx * self.pixel, ny * self.pixel

    @property
    def extent(self):
        """Extent for imshow (left, right, bottom, top) in mm; the origin is the beam centre.
        Pixel (px, py) has its centre at to_mm(px, py), so the edges lie half a pixel outside.
        imshow に渡す範囲 (左, 右, 下, 上) mm．ビームの中心が原点．
        ピクセル (px, py) の中心が to_mm(px, py) に来るように，端は半ピクセル外側に取る．"""
        nx, ny = self.shape_px
        cx, cy = self.center
        x0, x1 = -(cx + 0.5) * self.pixel, (nx - 0.5 - cx) * self.pixel
        if self.flip_h:
            x0, x1 = -x1, -x0
        return x0, x1, -(ny - 0.5 - cy) * self.pixel, (cy + 0.5) * self.pixel

    def detector(self, distance: float = 40.0) -> FlatDetector:
        """Flat detector of the same size as this image (assuming the beam is at the centre).
        この画像と同じ大きさ・縦横比の平板の検出器 (ビームが中央にあるとして)．"""
        w, h = self.size_mm
        return FlatDetector(distance=distance, width=w, height=h, back=True)

    def _signal(self):
        """Image with spots positive and the smooth background subtracted.
        斑点が正になるように向きをそろえ，なめらかな背景を引いたもの．"""
        from scipy import ndimage as ndi

        a = -self.data if self.dark_spots else self.data
        return a - ndi.median_filter(a, size=41)

    # ---- centre and spots
    def find_center(self) -> tuple:
        """Rough beam centre (px, py): the darkest place after heavy blurring (the fog around the direct beam).
        ビームの中心の目安: 大きくぼかして最も濃い所 (px, py)．直射まわりのかぶりを使う．"""
        from scipy import ndimage as ndi

        a = -self.data if self.dark_spots else self.data
        s = ndi.gaussian_filter(a, 8)
        py, px = np.unravel_index(np.argmax(s), s.shape)
        return float(px), float(py)

    def to_mm(self, px, py, center=None):
        """Pixels → image coordinates (mm). / ピクセル → 画像の座標 (mm)．"""
        cx, cy = self.center if center is None else center
        x = (np.asarray(px, float) - cx) * self.pixel
        y = -(np.asarray(py, float) - cy) * self.pixel
        return (-x if self.flip_h else x), y

    def find_spots(self, nsigma: float = 4.0, min_area: int = 12, max_area: int = 800,
                   exclude_radius: float = 4.0) -> pd.DataFrame:
        """Find the spots: subtract the background and return the centroids of blobs darker than nsigma times the noise.

        min_area, max_area: range of the blob area (pixels). exclude_radius: drop blobs within this distance (mm)
        of the centre. Columns returned: px, py (pixels), x, y (mm), area, depth (darkness).

        斑点を拾う．背景を引き，雑音の nsigma 倍より濃い塊の重心を返す．

        min_area, max_area: 塊の面積 (ピクセル数) の範囲．exclude_radius: 中心からこの距離 (mm) 以内は捨てる．
        戻り値の列: px, py (ピクセル), x, y (mm), area, depth (濃さ)
        """
        from scipy import ndimage as ndi

        d = self._signal()
        core = d[np.abs(d) < np.percentile(np.abs(d), 90)]
        sg = core.std()
        lab, n = ndi.label(ndi.gaussian_filter(d, 1.5) > nsigma * sg)
        idx = range(1, n + 1)
        com = np.array(ndi.center_of_mass(np.clip(d, 0, None), lab, idx)).reshape(-1, 2)
        area = np.asarray(ndi.sum(np.ones_like(d), lab, idx))
        depth = np.asarray(ndi.maximum(d, lab, idx))
        df = pd.DataFrame({"px": com[:, 1], "py": com[:, 0], "area": area, "depth": depth})
        df = df[(df["area"] >= min_area) & (df["area"] <= max_area)].copy()
        df["x"], df["y"] = self.to_mm(df["px"], df["py"])
        df = df[np.hypot(df["x"], df["y"]) > exclude_radius]
        self._spots = df.sort_values("depth", ascending=False).reset_index(drop=True)
        return self._spots

    @property
    def spots(self) -> pd.DataFrame:
        """Spots found with the default settings (cached). / 既定の設定で拾った斑点．"""
        return self.find_spots() if self._spots is None else self._spots

    def describe(self) -> str:
        """Text summary of the image. / 画像の要約．"""
        nx, ny = self.shape_px
        w, h = self.size_mm
        cx, cy = self.center
        return tr(f"measured image: {nx} × {ny} pixels, {self.pixel:g} mm/pixel → {w:g} × {h:g} mm, "
                  f"beam centre ({cx:.1f}, {cy:.1f}) px" + (", mirrored left-right" if self.flip_h else ""),
                  f"実測画像: {nx} × {ny} ピクセル，{self.pixel:g} mm/ピクセル → {w:g} × {h:g} mm，"
                  f"ビーム中心 ({cx:.1f}, {cy:.1f}) ピクセル" + ("，左右反転" if self.flip_h else ""))


def load_image(path, pixel: float = 0.2, center: tuple | None = None, flip_h: bool = False,
               dark_spots: bool = True) -> MeasuredImage:
    """Read a measured image (TIFF, PNG, JPEG, BMP; 8, 16 or 32 bit; colour images are converted to brightness).

    path: file path; "~/..." is read as the home folder.
    pixel: pixel size (mm), i.e. the reading resolution (0.2 for 200 μm). The image size in mm is
           (number of pixels) × pixel, so it need not be given separately.
    center: beam centre (px, py). Found automatically when None (fit_orientation refines it later).
    flip_h: read mirrored left-right. dark_spots: True if the spots are dark.

    実測の画像 (TIFF など) を読む．

    pixel: 1 ピクセルの大きさ (mm)．IPX-Ray3 の読み取りの分解能 (200 μm なら 0.2)．
           画像の大きさ (mm) は「ピクセル数 × pixel」で決まるので，別に入れる必要はない．
    center: ビームの中心 (px, py)．None なら自動で探す (あとで fit_orientation が合わせ直す)．
    flip_h: 左右を反転して読む．dark_spots: 斑点が暗い画像なら True．
    """
    from PIL import Image

    path = Path(path).expanduser()  # "~/..." is read as the home folder
    im = Image.open(path)
    if im.mode in ("P", "PA"):  # palette → colours
        im = im.convert("RGB")
    elif im.mode in ("LA", "La"):  # grey + alpha → grey
        im = im.getchannel(0)
    data = np.array(im)
    if data.ndim == 3:  # colour → brightness (an alpha channel is ignored)
        data = data[..., :3].mean(axis=2)
    return MeasuredImage(data, pixel=pixel, center=center, flip_h=flip_h, dark_spots=dark_spots, path=str(path))


# ---------------------------------------------------------------- overlay
def _wide_detector(img: MeasuredImage, distance: float, margin: float = 1.0) -> FlatDetector:
    """Flat plate centred on the beam that covers the whole image (even when the beam is off the image centre).
    画像の全体を覆う，ビーム中心の平板 (中心が画像の中央からずれていても漏れないように)．"""
    x0, x1, y0, y1 = img.extent
    return FlatDetector(distance=distance, width=2 * max(abs(x0), abs(x1)) + margin,
                        height=2 * max(abs(y0), abs(y1)) + margin, back=True)


def overlay(img: MeasuredImage, sim=None, crystal=None, orientation=None, source=None, distance: float = 40.0,
            ax=None, min_rel: float = 3e-3, n_labels: int = 12, color: str = "C1", show_found: bool = False,
            title: str | None = None, clip=(1.0, 99.5), label_fontsize: float = 8):
    """Overlay the simulated spots as circles on the measured image.

    sim: the return value of fit_orientation (FitResult) or a LaueResult. If None, it is simulated from
         crystal and orientation.
    min_rel: draw spots at least this fraction of the strongest. n_labels: number of spots to index.
    show_found: mark the spots found in the image with ×. clip: lower and upper grey limits (percentiles).

    実測の画像に，計算の斑点を丸で重ねる．

    sim: fit_orientation の戻り値 (FitResult) か LaueResult．None なら crystal と orientation から計算する．
    min_rel: 最も強い斑点に対する比がこれ以上のものを描く．n_labels: 指数を付ける数．
    show_found: 画像から拾った斑点に × を付ける．clip: 濃淡の下限と上限 (百分位)．
    """
    import matplotlib.pyplot as plt

    if isinstance(sim, FitResult):
        res = sim.result
    elif isinstance(sim, LaueResult):
        res = sim
    elif sim is None and crystal is not None:
        res = simulate(crystal, orientation, source, _wide_detector(img, distance))
    else:
        res = None
    if ax is None:
        w, h = img.size_mm
        _, ax = plt.subplots(1, 1, figsize=(12, 12 * h / w + 1.0), layout="constrained")
    lo, hi = np.percentile(img.data, clip)
    data = img.data[:, ::-1] if img.flip_h else img.data
    ext = img.extent
    ax.imshow(data, cmap="gray", vmin=lo, vmax=hi, extent=ext, aspect="equal", interpolation="nearest")
    if show_found:
        s = img.spots
        ax.plot(s["x"], s["y"], "x", color="C0", ms=5, mew=0.8, zorder=3)
    if res is not None:
        df = res.spots[res.spots["I_rel"] >= min_rel]
        x, y, r = df["x_plane"].to_numpy(), df["y_plane"].to_numpy(), df["I_rel"].to_numpy()
        ax.scatter(x, y, s=30 + 50 * np.log10(r / min_rel), facecolors="none", edgecolors=color, linewidths=0.8, zorder=4)
        k = 0
        for i in range(len(df)):
            if k >= n_labels:
                break
            if not (ext[0] <= x[i] <= ext[1] and ext[2] <= y[i] <= ext[3]):
                continue
            h_, k_, l_ = df.iloc[i][["h", "k", "l"]].astype(int)
            ax.annotate(f"{h_}{k_}{l_}" if max(abs(h_), abs(k_), abs(l_)) < 10 else f"{h_},{k_},{l_}",
                        (x[i], y[i]), xytext=(4, 4), textcoords="offset points", fontsize=label_fontsize, color="C0", zorder=5)
            k += 1
    ax.plot([0], [0], "+", color=color, ms=10, mew=1.2, zorder=5)
    ax.set_xlim(ext[0], ext[1])
    ax.set_ylim(ext[2], ext[3])
    ax.set_xlabel("x (mm)")
    ax.set_ylabel("y (mm)")
    if title is None:
        title = "Measured" if res is None else f"Measured + simulated {res.crystal.name}"
    ax.set_title(title, loc="left")
    ax.tick_params(labelleft=True, labelbottom=True, which="both", pad=6, direction="in",
                   bottom=True, top=True, left=True, right=True)
    return ax


# ---------------------------------------------------------------- orientation fit
@dataclass
class FitResult:
    """Result of fit_orientation. / fit_orientation の結果．

    orientation: fitted orientation (rx, ry, rz refined) / 合わせた向き
    distance: fitted distance (mm) / 合わせた距離
    center: fitted beam centre (px, py) / 合わせたビーム中心
    n_match: number of measured spots matched within tol / tol 以内で一致した実測の斑点の数
    n_spots: number of measured spots / 実測の斑点の数
    rms: rms deviation of the matched spots (mm) / 一致した斑点のずれの rms
    baseline: mean number of matches of random positions with the fitted pattern held fixed. This is NOT the
        chance level of the whole fit: the search picks the best of thousands of orientations, and for a wrong
        crystal or a wrong starting orientation it still reaches roughly a fifth to a third of the spots.
        / 合わせた向きを固定したとき，でたらめな位置が一致する数の平均．自動合わせ全体の偶然の水準ではない
        (探索は多数の向きから最良を選ぶので，誤った結晶や出発点でも斑点の 2〜3 割は一致する)．
    null_match: mean n_match when the same fit is run on random positions (only with null_trials > 0); this is
        the chance level of the whole fit / 同じ自動合わせをでたらめな位置にかけたときの一致数 (null_trials > 0 のとき)
    warnings: list of reasons to doubt the fit (empty when none); ok is True when it is empty
        / 結果を疑う理由のリスト．空なら ok が True
    tol: matching distance (mm) / 一致とみなす距離
    result: simulation with the fitted conditions / 合わせた条件での計算
    residuals: distance from each measured spot to the nearest simulated spot (mm) / 実測の斑点ごとの最近接距離
    """

    orientation: Orientation
    distance: float
    center: tuple
    n_match: int
    n_spots: int
    rms: float
    baseline: float
    tol: float
    result: LaueResult = field(repr=False)
    residuals: np.ndarray = field(repr=False, default=None)
    null_match: float | None = None
    warnings: list = field(default_factory=list)

    @property
    def ok(self) -> bool:
        """True when the fit raised no warning. / 警告が無ければ True．"""
        return not self.warnings

    def describe(self) -> str:
        """Text summary of the fit. / 合わせた結果の要約．"""
        o = self.orientation
        cx, cy = self.center
        null = "" if self.null_match is None else tr(
            f"\nchance level of the whole fit (same fit on random positions): {self.null_match:.1f} matches",
            f"\n自動合わせ全体の偶然の水準 (同じ合わせをでたらめな位置にかけた場合): {self.null_match:.1f} 個")
        warn = "".join(tr(f"\nWARNING: {w}", f"\n警告: {w}") for w in self.warnings)
        return "\n".join([
            tr(f"match: {self.n_match} of {self.n_spots} measured spots within {self.tol:g} mm "
               f"(random positions against this fixed pattern: {self.baseline:.1f} on average)",
               f"一致: 実測の斑点 {self.n_spots} 個のうち {self.n_match} 個が {self.tol:g} mm 以内 "
               f"(この向きに固定して，でたらめな位置なら平均 {self.baseline:.1f} 個)") + null + warn,
            tr(f"deviation (rms of the matched spots): {self.rms:.2f} mm", f"ずれ (一致した分の rms): {self.rms:.2f} mm"),
            tr(f"orientation: toward source {o.toward_source}, up {o.up}, rx={o.rx:.2f} ry={o.ry:.2f} rz={o.rz:.2f}°",
               f"向き: 線源向き {o.toward_source}，上 {o.up}，rx={o.rx:.2f} ry={o.ry:.2f} rz={o.rz:.2f}°"),
            tr(f"distance: {self.distance:.2f} mm, beam centre: ({cx:.1f}, {cy:.1f}) px",
               f"距離: {self.distance:.2f} mm，ビーム中心: ({cx:.1f}, {cy:.1f}) ピクセル"),
        ])


def fit_orientation(img: MeasuredImage, crystal, orientation: Orientation | None = None, source: Source | None = None,
                    distance: float = 40.0, search: float = 10.0, step: float = 1.0, rz_search: float | None = None,
                    top: int = 300, tol: float = 1.0, fit_distance: bool = True, fit_center: bool = True,
                    n_starts: int = 6, seed: int = 0, null_trials: int = 0) -> FitResult:
    """Fit rx, ry, rz of the orientation (and the distance and the beam centre) to the measured spots.

    orientation: starting orientation (e.g. (001) toward the source, [100] up). A range of ±search degrees is
                 scanned in steps of step degrees, then the best candidates are refined. rz_search sets the
                 range of rz separately (default: search).
    top: number of simulated spots used for matching (strongest first). Too many increases chance matches.
    n_starts: number of best coarse candidates that are refined (the best result is kept).
    tol: matching distance (mm). fit_distance, fit_center: refine the distance and the beam centre too.
    The lattice constants are not refined (distance and lattice ratio compensate each other, so the fitted
    distance absorbs errors of the lattice constants).
    Note: img.center is updated to the fitted centre.

    How far to trust the result: a correct fit matches most of the spots (52 of 70 for the bundled example).
    A wrong crystal, a wrong starting orientation or a wrong beam centre still matches roughly a fifth to a
    third, because the search picks the best of thousands of orientations. FitResult.warnings lists the
    reasons for doubt (fewer than half matched, a value at the edge of the search range, the centre moved far).
    null_trials > 0 runs the same fit that many times on random positions and reports the mean number of
    matches as FitResult.null_match (each trial takes as long as the fit).
    A mirrored image (wrong flip_h) fits equally well, with the signs of ry and rz reversed.

    実測の斑点に合うように，向きの rx, ry, rz (と距離，ビーム中心) を合わせる．

    orientation: 出発点の向き (例: (001) を線源，[100] を上)．ここから ±search 度の範囲を step 度きざみで探し，
                 いちばん合う所から細かく詰める．rz_search で rz の範囲だけ別に指定できる (既定は search)．
    top: 照合に使う計算の斑点の数 (強い順)．多すぎると偶然の一致が増える．
    n_starts: 粗い探索の上位いくつから詰め直すか (その中で最もよく合ったものを採る)．
    tol: 一致とみなす距離 (mm)．fit_distance, fit_center: 距離とビーム中心も動かすか．
    格子定数は動かさない (距離と格子定数の比は補い合うので，距離の値には格子定数の誤差が混じる)．

    結果をどこまで信じるか: 正しく合えば斑点の大半が一致する (同梱の例で 70 個中 52 個)．結晶，出発の向き，
    ビーム中心のどれかが違っていても，多数の向きから最良を選ぶので斑点の 2〜3 割は一致する．
    FitResult.warnings に疑う理由 (一致が半分未満，探索範囲の端，中心が大きく動いた) が入る．
    null_trials > 0 にすると，同じ合わせをでたらめな位置にその回数かけ，一致数の平均を FitResult.null_match に入れる．
    左右が反転した画像 (flip_h の誤り) は，ry と rz の符号が逆の解で同じだけ合うので，一致数では見分けられない．
    """
    from scipy.optimize import minimize
    from scipy.spatial import cKDTree

    o0 = orientation or Orientation()
    source = source or Source()
    rz_search = search if rz_search is None else rz_search
    sp = img.spots
    if len(sp) < 5:
        raise ValueError(tr("fewer than 5 spots were found in the image; try a lower nsigma in find_spots",
                            "画像から拾えた斑点が 5 個未満．find_spots の nsigma を下げて試す"))
    px, py = sp["px"].to_numpy(), sp["py"].to_numpy()

    # simulate a wide range of reflections at the starting orientation and keep the plane normals (laboratory
    # frame); positions after rotation are computed from the normals
    ref = simulate(crystal, o0, source, FlatDetector(distance=distance, width=1e4, height=1e4), rel_cut=1e-3)
    s = ref.spots
    if len(s) == 0:
        raise ValueError(tr("the simulation gives no spots for this crystal and source", "この結晶と線源では計算の斑点が 0 個"))
    d = np.c_[s["x_plane"], s["y_plane"], -distance * np.ones(len(s))]
    d /= np.linalg.norm(d, axis=1)[:, None]
    n = d - np.array([0, 0, 1.0])
    n /= np.linalg.norm(n, axis=1)[:, None]
    inten = s["I_rel"].to_numpy()
    Rbase = _rot("z", o0.rz) @ _rot("y", o0.ry) @ _rot("x", o0.rx)
    x0, x1, y0, y1 = img.extent
    wx, wy = max(abs(x0), abs(x1)) + 5, max(abs(y0), abs(y1)) + 5

    def predict(rx, ry, rz, D):
        # rotations in the same order as Orientation (x → y → z); ref contains the rotation of o0, so undo it first
        R = _rot("z", rz) @ _rot("y", ry) @ _rot("x", rx) @ Rbase.T
        nn = n @ R.T
        dd = np.array([0, 0, 1.0]) - 2 * nn[:, 2:3] * nn
        ok = dd[:, 2] < -0.05
        z = np.where(ok, -dd[:, 2], 1.0)
        x, y = D * dd[:, 0] / z, D * dd[:, 1] / z
        k = ok & (np.abs(x) < wx) & (np.abs(y) < wy)
        o = np.argsort(-inten[k])[:top]
        return np.c_[x[k][o], y[k][o]]

    def dists(p):
        rx, ry, rz, cx, cy, D = p
        t = cKDTree(predict(rx, ry, rz, D))
        mx, my = img.to_mm(px, py, center=(cx, cy))
        return t.query(np.c_[mx, my])[0]

    cx0, cy0 = img.center
    # coarse search: number of matches
    cand = []
    for rz in np.arange(o0.rz - rz_search, o0.rz + rz_search + 1e-9, step):
        for rx in np.arange(o0.rx - search, o0.rx + search + 1e-9, step):
            for ry in np.arange(o0.ry - search, o0.ry + search + 1e-9, step):
                c = np.exp(-dists((rx, ry, rz, cx0, cy0, distance)) ** 2 / (2 * 1.5**2)).sum()
                cand.append((c, rx, ry, rz))
    cand.sort(reverse=True)
    starts, seen = [], []
    for c, rx, ry, rz in cand:  # keep several well-separated top candidates (the coarse winner can be wrong when the centre is off)
        if all(max(abs(rx - a), abs(ry - b), abs(rz - c_)) > 2 * step for a, b, c_ in seen):
            seen.append((rx, ry, rz))
            starts.append((rx, ry, rz))
        if len(starts) >= n_starts:
            break

    # refinement: smooth (Gaussian) score with decreasing width
    free = [0, 1, 2] + ([3, 4] if fit_center else []) + ([5] if fit_distance else [])

    def cost(q, sig, p):
        pp = p.copy()
        pp[free] = q
        return -np.exp(-dists(pp) ** 2 / (2 * sig**2)).sum()

    bestf, p = np.inf, None
    for st in starts:
        q = np.array([*st, cx0, cy0, distance], float)
        for sig in (2.5, 1.5, 0.8, 0.5):
            r = minimize(cost, q[free], args=(sig, q), method="Nelder-Mead", options=dict(xatol=1e-3, fatol=1e-4, maxiter=4000))
            q[free] = r.x
        if r.fun < bestf:
            bestf, p = r.fun, q
    rx, ry, rz, cx, cy, D = p
    dist = dists(p)
    m = dist < tol
    rng = np.random.default_rng(seed)
    t = cKDTree(predict(rx, ry, rz, D))
    base = np.mean([(t.query(np.c_[rng.uniform(x0, x1, len(px)), rng.uniform(y0, y1, len(px))])[0] < tol).sum()
                    for _ in range(200)])
    ofit = replace(o0, rx=float(rx), ry=float(ry), rz=float(rz))
    img2 = replace(img, center=(float(cx), float(cy)), _spots=None)
    res = simulate(crystal, ofit, source, _wide_detector(img2, float(D)))
    # reasons to doubt the result
    warn = []
    n_match = int(m.sum())
    if n_match < 0.5 * len(px):
        warn.append(tr(f"only {n_match} of {len(px)} spots match; a wrong crystal, starting orientation or beam centre "
                       "typically still matches a fifth to a third of the spots",
                       f"一致は {len(px)} 個中 {n_match} 個だけ．結晶，出発の向き，ビーム中心が違っていても 2〜3 割は一致する"))
    for nm, val, v0, rng_ in (("rx", rx, o0.rx, search), ("ry", ry, o0.ry, search), ("rz", rz, o0.rz, rz_search)):
        if rng_ > 0 and abs(val - v0) > rng_ - 0.5 * step:
            warn.append(tr(f"{nm} = {val:.2f} is at the edge of the search range ({v0:g} ± {rng_:g}); widen search or change the start",
                           f"{nm} = {val:.2f} が探索範囲 ({v0:g} ± {rng_:g}) の端にある．search を広げるか出発の向きを変える"))
    moved = float(np.hypot(cx - cx0, cy - cy0) * img.pixel)
    if moved > 3.0:
        warn.append(tr(f"the beam centre moved {moved:.1f} mm from its starting value; check it and give center=(px, py)",
                       f"ビーム中心が出発の値から {moved:.1f} mm 動いた．中心を確かめて center=(px, py) で与える"))
    null = None
    if null_trials > 0:  # the same fit on random positions: the chance level of the whole procedure
        nx_, ny_ = img.shape_px
        got = []
        for i in range(null_trials):
            fake = replace(img, center=(cx0, cy0))
            fake._spots = pd.DataFrame({"px": rng.uniform(0, nx_, len(px)), "py": rng.uniform(0, ny_, len(px))})
            got.append(fit_orientation(fake, crystal, o0, source, distance, search, step, rz_search, top, tol,
                                       fit_distance, fit_center, n_starts, seed + 1 + i, 0).n_match)
        null = float(np.mean(got))
    img.center = (float(cx), float(cy))  # update the image centre so that overlay draws with the fitted centre
    img._spots = None
    return FitResult(ofit, float(D), (float(cx), float(cy)), n_match, len(px),
                     float(np.sqrt((dist[m] ** 2).mean())) if m.any() else float("nan"), float(base), tol, res, dist,
                     null, warn)
