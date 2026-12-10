"""pybacklaue: simulate back-reflection Laue patterns and overlay them on measured images.

背面反射ラウエのパターン (斑点の位置と濃淡) を計算し，実測の画像に重ねる．

Example (JupyterLab) / 使い方の例::

    import pybacklaue as bl
    cr = bl.presets.Ce5Si3()
    ori = bl.Orientation(("hkl", (0, 0, 1)), ("uvw", (1, 0, 0)))
    res = bl.show_both(cr, ori)                      # geometry + pattern in one line
    res = bl.show_overlay("image.tif", cr, ori)     # overlay on a measured image and fit the orientation
    res.top(20)                                      # table of the strongest spots

Text printed by the package is English by default; ``bl.defaults.lang = "ja"`` switches it to Japanese.
画面に出る文は標準で英語．``bl.defaults.lang = "ja"`` で日本語になる．
"""
from pathlib import Path  # re-exported as bl.Path so that a notebook needs only one import line

from . import presets
from .crystal import Atom, Crystal
from .geometry import CylinderDetector, FlatDetector, Orientation
from .measured import FitResult, MeasuredImage, fit_orientation, load_image, overlay
from .plot import plot_pattern, render_image, show_image
from .quick import Defaults, defaults, show, show_both, show_overlay
from .simulate import LaueResult, simulate
from .source import Source
from .view import describe_orientation, plot_cell, plot_setup, show_orientation

__version__ = "0.4.3"


def example_image(name="Ce5Si3_001.tif"):
    """Path of a measured image bundled with the package (a pathlib.Path).

    'Ce5Si3_001.tif': back-reflection Laue image of a Ce5Si3 single crystal, (001) toward the source,
    W tube at 25 kV, IPX-LC image plate read as a 240 x 80 mm plane-converted image (0.2 mm per pixel).

    パッケージに同梱した実測の画像のパス (pathlib.Path) を返す．
    'Ce5Si3_001.tif': Ce5Si3 の単結晶の背面反射ラウエ像．(001) が線源側，W 管球 25 kV，
    IPX-LC のイメージングプレートを 240 x 80 mm の平面展開 (0.2 mm / ピクセル) で読んだもの．
    """
    p = Path(__file__).parent / "data" / name
    if not p.exists():
        raise FileNotFoundError(f"no such example image: {name}")
    return p

__all__ = ["Atom", "Crystal", "CylinderDetector", "FlatDetector", "Orientation", "Source", "LaueResult",
           "simulate", "plot_cell", "plot_setup", "show_orientation", "describe_orientation", "plot_pattern", "render_image", "show_image", "presets", "interactive",
           "MeasuredImage", "FitResult", "load_image", "overlay", "fit_orientation",
           "Defaults", "defaults", "show", "show_both", "show_overlay", "Path", "example_image"]


def interactive(crystal, orientation=None, source=None, detector=None, **plot_kw):
    """Move rx, ry, rz and the tube voltage with ipywidgets sliders (for JupyterLab).

    ipywidgets のスライダーで rx, ry, rz と管電圧を動かす (JupyterLab 用)．
    """
    from dataclasses import replace

    import ipywidgets as w
    import matplotlib.pyplot as plt

    o0 = orientation or Orientation()
    s0 = source or Source()

    def _draw(rx, ry, rz, kV):
        o = Orientation(o0.toward_source, o0.up, rx, ry, rz)
        s = replace(s0, kV=kV)
        res = simulate(crystal, o, s, detector)
        plot_pattern(res, **plot_kw)
        plt.show()

    sl = dict(min=-30, max=30, step=0.5, continuous_update=False)
    return w.interact(_draw, rx=w.FloatSlider(value=o0.rx, **sl), ry=w.FloatSlider(value=o0.ry, **sl),
                      rz=w.FloatSlider(value=o0.rz, min=-180, max=180, step=1, continuous_update=False),
                      kV=w.FloatSlider(value=s0.kV, min=10, max=60, step=1, continuous_update=False))
