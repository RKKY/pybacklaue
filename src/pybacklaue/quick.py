"""One-line functions that simulate and draw (show, show_both, show_overlay) and their defaults (defaults).

This is the upper of two layers. The functions only chain the parts (simulate, plot_pattern, plot_setup,
load_image, fit_orientation, overlay); use the parts directly to build your own figures.

Priority of values: argument of the call > pybacklaue.defaults > built-in standard value.

1 行で計算して描く関数 (show, show_both, show_overlay) と，その既定値 (defaults)．
2 層の作りの上の層．中身は部品を並べるだけなので，自分で図を組みたいときは部品を直接使う．
既定値の優先順位: 呼ぶときの引数 > pybacklaue.defaults > 標準値．
"""
from __future__ import annotations

import copy
from dataclasses import dataclass, field, fields
from pathlib import Path

from ._lang import set_lang, tr
from .geometry import CylinderDetector, FlatDetector, Orientation
from .measured import MeasuredImage, fit_orientation, load_image, overlay
from .plot import plot_pattern
from .simulate import simulate
from .source import Source
from .view import describe_orientation, plot_setup


@dataclass
class Defaults:
    """Values used by show, show_both and show_overlay when an argument is omitted.

    Change them like ``bl.defaults.source = bl.Source(kV=20)``; ``bl.defaults.reset()`` restores the standard values.
    A misspelt name raises AttributeError.

    show, show_both, show_overlay が，引数を省かれたときに使う値．
    ``bl.defaults.source = bl.Source(kV=20)`` のように書き換える．``bl.defaults.reset()`` で標準値に戻す．

    source: X-ray source (W tube, 25 kV, 15 mA) / 線源
    detector: detector. Standard: a flat plate equal to the plane-converted image of IPX-Ray3 (240 × 80 mm, 40 mm).
        Use bl.CylinderDetector() for the unrolled cylindrical plate / 検出器．標準は平面展開と同じ平板
    pixel: pixel size of measured images (mm) / 実測の画像の 1 ピクセル (mm)
    distance: starting sample-to-plane distance for overlays (mm) / 実測と重ねるときの距離の出発値 (mm)
    fig_dir: folder for saved figures, used only when name is given / 図の保存先 (name を渡したときだけ使う)
    min_rel: do not draw spots weaker than this fraction of the strongest / これより弱い斑点は描かない
    overlay_min_rel: the same for overlays / 実測に重ねるときの同じもの
    n_labels: number of spots to index, strongest first / 強い順に指数を付ける数
    beam_from: side from which the X-rays come in the geometry panel / 配置の図で X 線の来る側
    elev, azim: viewpoint of the geometry panel (deg); azim=90 makes the beam horizontal / 配置の図の視点 (度)
    cell_alpha: opacity of the cell faces / 単位胞の面の濃さ
    cell_size: drawn size of the unit cell (mm) / 単位胞の絵の大きさ (mm)
    zoom: magnification of the geometry panel / 配置の図の拡大率
    width: figure width of show_both and show_overlay (inches) / 図の幅 (インチ)
    formats: file formats to save / 保存する形式
    dpi: resolution of PNG files / PNG の解像度
    transparent: save with a transparent background / 背景を透明にして保存する
    verbose: print the conditions and the orientation table below the figure / 図の下に条件や向きの表を表示する
    lang: language of printed text, "en" or "ja" / 画面に出る文の言語
    """

    source: Source = field(default_factory=Source)
    detector: object = field(default_factory=FlatDetector.converted)
    pixel: float = 0.2
    distance: float = 40.0
    fig_dir: Path = Path("fig")
    min_rel: float = 1e-3
    overlay_min_rel: float = 3e-3
    n_labels: int = 12
    beam_from: str = "left"
    elev: float = 25.0
    azim: float = 90.0
    cell_alpha: float = 0.25
    cell_size: float = 30.0
    zoom: float = 1.25
    width: float = 12.0
    formats: tuple = ("pdf", "png")
    dpi: int = 300
    transparent: bool = True
    verbose: bool = True
    lang: str = "en"

    def __setattr__(self, k, v):
        names = ", ".join(f.name for f in fields(self))
        if k not in {f.name for f in fields(self)}:
            raise AttributeError(tr(f"defaults has no setting named {k}. Available: {names}",
                                    f"defaults に {k} は無い．使える名前: {names}"))
        if k == "fig_dir":
            v = Path(v).expanduser()  # "~/..." is read as the home folder
        if k == "formats" and isinstance(v, str):
            v = (v,)
        if k == "lang":
            if v not in ("en", "ja"):
                raise ValueError('lang must be "en" or "ja" / lang は "en" か "ja"')
            if self is globals().get("defaults"):  # only the module-level defaults switches the language
                set_lang(v)
        object.__setattr__(self, k, v)

    def reset(self):
        """Restore all standard values (including lang = "en"). / すべて標準値に戻す．"""
        new = Defaults()
        for f in fields(self):
            setattr(self, f.name, getattr(new, f.name))

    def __str__(self):
        return "\n".join(f"{f.name:16s} {getattr(self, f.name)}" for f in fields(self))


defaults = Defaults()


def _pick(value, name):
    """The value from defaults when the argument is None. / 引数が None なら defaults の値．"""
    if value is not None:
        return value
    value = getattr(defaults, name)
    # a copy, so that a later change of defaults.source / defaults.detector does not alter earlier results
    return copy.copy(value) if name in ("source", "detector") else value


def _save(fig, name):
    if not name:
        return
    d = defaults.fig_dir
    d.mkdir(parents=True, exist_ok=True)
    for ext in defaults.formats:
        fig.savefig(d / f"{name}.{ext}", transparent=defaults.transparent, bbox_inches="tight",
                    dpi=600 if ext == "pdf" else defaults.dpi)


def _finish(fig, display):
    if display:
        import matplotlib.pyplot as plt

        plt.show()


def _two_panels(aspect, ratio, shrink):
    """3D axes on the left, 2D axes on the right. The height follows the aspect ratio of the right panel.
    左に 3D，右に 2D の枠．高さは右の図の縦横比 (縦/横) から決める (上下に空きを作らない)．"""
    import matplotlib.pyplot as plt

    w = defaults.width
    height = max(w * ratio[1] / (ratio[0] + ratio[1]) * shrink * aspect + 0.9, 3.0)
    fig = plt.figure(figsize=(w, height), layout="constrained")
    gs = fig.add_gridspec(1, 2, width_ratios=ratio)
    return fig, fig.add_subplot(gs[0], projection="3d"), fig.add_subplot(gs[1])


def _setup_panel(ax3d, crystal, orientation, distance, beam_from, elev, azim, cell_alpha, cell_size, zoom, detector=None):
    """Geometry panel on the left. The plate is always drawn as the real cylinder, even when the right panel
    uses plane-converted coordinates.
    左の配置の図．IP は実機と同じ円筒で描く (右が平面展開の座標でも，装置の IP は円筒なので)．"""
    det = detector if getattr(detector, "kind", "") == "cylinder" else CylinderDetector(distance=distance)
    plot_setup(crystal, orientation, det, ax=ax3d, beam_from=_pick(beam_from, "beam_from"), elev=_pick(elev, "elev"),
               azim=_pick(azim, "azim"), cell_alpha=_pick(cell_alpha, "cell_alpha"), cell_size=_pick(cell_size, "cell_size"))
    ax3d.set_title("", loc="left")  # the title is written by _align_title at the height of the right title
    ax3d.set_box_aspect(ax3d.get_box_aspect(), zoom=_pick(zoom, "zoom"))


def _align_title(fig, ax3d, ax, text="(a) Orientation"):
    """Put the left title at the same height as the right title. / 左のタイトルを右と同じ高さに置く．"""
    fig.draw_without_rendering()
    fig.set_layout_engine("none")  # freeze the layout from here on
    y = fig.transFigure.inverted().transform(ax._left_title.get_window_extent().p0)[1]
    fig.text(ax3d.get_position().x0, y, text, ha="left", va="bottom", fontsize=ax._left_title.get_fontsize())


def show(crystal, orientation=None, source=None, detector=None, name=None, figsize=None, display=True, **kw):
    """Simulate and draw the pattern. Returns the result (LaueResult).

    source, detector: taken from defaults when omitted. figsize: from the aspect ratio of the detector when omitted.
    name: if given, the figure is saved in defaults.fig_dir under this name.
    display=False returns without showing the figure, so that you can add to res.fig and res.axes['pattern']
    and show it yourself. Other arguments (flip_h, scale, title, min_rel, n_labels, ...) go to plot_pattern.

    計算してパターンを描く．結果 (LaueResult) を返す．
    source, detector: 省くと defaults の値．figsize: 省くと検出器の縦横比から決める．name: 渡すと defaults.fig_dir に保存する．
    display=False にすると図を表示せずに返す (res.fig，res.axes['pattern'] に手を加えてから自分で表示する)．
    残りの引数 (flip_h, scale, title, min_rel, n_labels など) は plot_pattern に渡す．
    """
    import matplotlib.pyplot as plt

    source, detector = _pick(source, "source"), _pick(detector, "detector")
    kw.setdefault("min_rel", defaults.min_rel)
    kw.setdefault("n_labels", defaults.n_labels)
    res = simulate(crystal, orientation, source, detector)
    if figsize is None:  # from the aspect ratio of the detector (no empty space above and below)
        W, H = detector.outline()
        w = 7.0 if H / W > 0.5 else 9.0
        figsize = (w, w * 0.82 * H / W + 1.0)
    fig, ax = plt.subplots(1, 1, figsize=figsize, layout="constrained")
    plot_pattern(res, ax=ax, **kw)
    res.fig, res.axes = fig, {"pattern": ax}
    _save(fig, name)
    _finish(fig, display)
    if defaults.verbose:
        print(res.describe())
    return res


def show_both(crystal, orientation=None, source=None, detector=None, name=None, ratio=(1, 2), beam_from=None,
              elev=None, azim=None, cell_alpha=None, cell_size=None, zoom=None, display=True, **kw):
    """Draw the geometry (crystal, plate, X-ray beam) on the left and the pattern on the right.
    Returns the result (LaueResult).

    ratio: width ratio of the two panels. beam_from, elev, azim, cell_alpha, cell_size, zoom: appearance of the
    left panel (from defaults when omitted). Other arguments go to plot_pattern.
    The figure is in res.fig, the axes in res.axes['setup'] and res.axes['pattern'].

    左に配置の図 (結晶・IP・X 線)，右にパターンを並べて描く．結果 (LaueResult) を返す．
    ratio: 左右の幅の比．beam_from, elev, azim, cell_alpha, cell_size, zoom: 左の図の見え方 (省くと defaults)．
    残りの引数は plot_pattern に渡す．res.fig，res.axes['setup']，res.axes['pattern'] に図が入る．
    """
    orientation = orientation or Orientation()
    source, detector = _pick(source, "source"), _pick(detector, "detector")
    kw.setdefault("min_rel", defaults.min_rel)
    kw.setdefault("n_labels", defaults.n_labels)
    kw.setdefault("title", f"(b) {crystal.name}, {source.target} {source.kV:g} kV")
    res = simulate(crystal, orientation, source, detector)
    W, H = detector.outline()
    fig, ax3d, ax = _two_panels(H / W, ratio, 0.82)
    _setup_panel(ax3d, crystal, orientation, detector.distance, beam_from, elev, azim, cell_alpha, cell_size, zoom, detector)
    plot_pattern(res, ax=ax, **kw)
    _align_title(fig, ax3d, ax)
    res.fig, res.axes = fig, {"setup": ax3d, "pattern": ax}
    _save(fig, name)
    _finish(fig, display)
    if defaults.verbose:
        print(describe_orientation(crystal, orientation))
        print()
        print(res.describe())
    return res


def show_overlay(image, crystal, orientation=None, fit=True, name=None, source=None, pixel=None, distance=None,
                 center=None, flip_h=None, ratio=(1, 2.6), beam_from=None, elev=None, azim=None, cell_alpha=None,
                 cell_size=None, zoom=None, search=10.0, rz_search=None, display=True, fit_kw=None, **kw):
    """Overlay the simulation on a measured image: geometry on the left, measured + simulated on the right.
    Returns the result (LaueResult).

    image: path of the image, or an image read with load_image.
    fit=True: fit the orientation, the distance and the beam centre automatically; the left panel is drawn with
        the fitted orientation. The fit is in res.fit.
    fit=False: overlay with the given orientation as it is (res.fit is None).
    pixel, distance, source: from defaults when omitted. center: beam centre (px, py); found automatically when omitted.
    flip_h: read the image mirrored left-right. A mirrored image fits equally well with the signs of ry and rz
        reversed, so the number of matches cannot tell which is right. When res.fit.warnings is not empty the
        fit should not be trusted; the warnings are printed below the figure.
    search, rz_search: range searched by the fit (deg). fit_kw: dict of further arguments for fit_orientation.
    Other arguments (min_rel, n_labels, show_found, clip, title, ...) go to overlay.
    res.image is the measured image (MeasuredImage); the figure is in res.fig, res.axes['setup'], res.axes['pattern'].

    実測の画像に計算を重ねる．左に配置の図，右に実測 + 計算．結果 (LaueResult) を返す．
    image: 画像のパスか，load_image で読んだもの．
    fit=True: 向き・距離・ビーム中心を自動で合わせ，左の図も合わせた向きで描く．結果は res.fit に入る．
    fit=False: 指定した向きのまま重ねる (res.fit は None)．
    pixel, distance, source: 省くと defaults．center: ビーム中心 (px, py)．省くと自動．
    flip_h: 画像を左右反転して読む．反転した画像は ry と rz の符号が逆の解で同じだけ合うので，一致数では見分けられない．
    res.fit.warnings が空でないときは，合わせた結果を信用しない (警告は図の下に表示される)．
    search, rz_search: 自動合わせで探す範囲 (度)．fit_kw: fit_orientation に渡すその他の引数の辞書．
    残りの引数 (min_rel, n_labels, show_found, clip, title など) は overlay に渡す．
    res.image に実測 (MeasuredImage)，res.fig，res.axes['setup']，res.axes['pattern'] に図が入る．
    """
    orientation = orientation or Orientation()
    source, distance = _pick(source, "source"), _pick(distance, "distance")
    kw.setdefault("min_rel", defaults.overlay_min_rel)
    kw.setdefault("n_labels", defaults.n_labels)
    if isinstance(image, MeasuredImage):
        if pixel is not None or center is not None or flip_h is not None:
            raise ValueError(tr("pixel, center and flip_h are for an image path; an image read with load_image already has them",
                                "pixel, center, flip_h は画像のパスを渡すときの引数．load_image で読んだ画像には設定済み"))
        img = image
    else:
        img = load_image(image, pixel=_pick(pixel, "pixel"), center=center, flip_h=bool(flip_h))
    if fit:
        f = fit_orientation(img, crystal, orientation, source, distance=distance, search=search, rz_search=rz_search,
                            **(fit_kw or {}))
        res, ori = f.result, f.orientation
        tag = f"fitted: rx={ori.rx:.2f}, ry={ori.ry:.2f}, rz={ori.rz:.2f} deg"
    else:
        f, ori = None, orientation
        x0, x1, y0, y1 = img.extent  # simulate on a plate that covers the whole image even when the beam centre is off the image centre
        wide = FlatDetector(distance=distance, width=2 * max(abs(x0), abs(x1)) + 1, height=2 * max(abs(y0), abs(y1)) + 1)
        res = simulate(crystal, ori, source, wide)
        tag = "not fitted"
    kw.setdefault("title", f"(b) Measured + simulated {crystal.name} ({tag})")
    W, H = img.size_mm
    fig, ax3d, ax = _two_panels(H / W, ratio, 0.9)
    _setup_panel(ax3d, crystal, ori, res.detector.distance, beam_from, elev, azim, cell_alpha, cell_size, zoom)
    overlay(img, res, ax=ax, **kw)
    _align_title(fig, ax3d, ax)
    res.fig, res.axes, res.fit, res.image = fig, {"setup": ax3d, "pattern": ax}, f, img
    _save(fig, name)
    _finish(fig, display)
    if defaults.verbose:
        print(img.describe())
        if f is not None:
            print(f.describe())
        print()
        print(describe_orientation(crystal, ori))
    elif f is not None:  # warnings are shown even when verbose is off
        for w in f.warnings:
            print(tr(f"WARNING: {w}", f"警告: {w}"))
    return res
