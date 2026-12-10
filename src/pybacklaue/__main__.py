"""Command line. / コマンドライン．

`python -m pybacklaue --check` checks the dependencies / 依存を確かめる
`python -m pybacklaue Ce5Si3 --out fig.png` draws one pattern / 1 枚描く
`python -m pybacklaue Ce5Si3 --hkl 1,0,0 --up 0,0,1 --view` draws the real-space view / 実空間の図を出す
"""
import argparse
import importlib
import sys


def check() -> int:
    ok = True
    for m in ["numpy", "scipy", "pandas", "matplotlib", "PIL", "spglib", "xraylib", "pymatgen", "ipywidgets"]:
        try:
            mod = importlib.import_module(m)
            print(f"  OK  {m} {getattr(mod, '__version__', '')}")
        except Exception as e:  # noqa: BLE001
            print(f"  NG  {m}: {e}")
            ok = ok and m in ("pymatgen", "ipywidgets")  # the calculation works without these two
    try:
        import pybacklaue as bl
        res = bl.simulate(bl.presets.NaCl(), bl.Orientation(("hkl", (1, 1, 1)), ("hkl", (1, -1, 0))))
        print(f"  OK  NaCl (111): {len(res.spots)} spots")
    except Exception as e:  # noqa: BLE001
        print(f"  NG  simulation: {e}")
        ok = False
    return 0 if ok else 1


def main():
    p = argparse.ArgumentParser(prog="pybacklaue")
    p.add_argument("crystal", nargs="?", choices=["NaCl", "Fe", "Ce5Si3"], help="preset name")
    p.add_argument("--check", action="store_true")
    p.add_argument("--hkl", default="0,0,1", help="plane facing the source (h,k,l)")
    p.add_argument("--up", default="1,0,0", help="direction pointing up [u,v,w]")
    p.add_argument("--kV", type=float, default=25)
    p.add_argument("--mA", type=float, default=15)
    p.add_argument("--distance", type=float, default=40, help="sample-to-plate distance (mm)")
    p.add_argument("--target", default="W")
    p.add_argument("--rx", type=float, default=0)
    p.add_argument("--ry", type=float, default=0)
    p.add_argument("--rz", type=float, default=0)
    p.add_argument("--view", action="store_true", help="draw the real-space view (unit cell in the camera) instead of the pattern")
    p.add_argument("--beam-from", choices=["right", "left"], default="left", help="side from which the X-rays come in the --view figure")
    p.add_argument("--out", default=None)
    a = p.parse_args()
    if a.check or (not a.crystal and not a.view):
        sys.exit(check())
    import matplotlib
    if a.out:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import pybacklaue as bl

    cr = bl.presets.PRESETS[a.crystal]() if a.crystal else None  # with --view and no crystal, a cube is drawn
    o = bl.Orientation(("hkl", tuple(int(x) for x in a.hkl.split(","))), ("uvw", tuple(int(x) for x in a.up.split(","))),
                       a.rx, a.ry, a.rz)
    if a.view:
        if cr is not None:
            print(cr.summary())
        bl.show_orientation(cr, o, bl.CylinderDetector(distance=a.distance), beam_from=a.beam_from)
        if a.out:
            plt.savefig(a.out, dpi=200, bbox_inches="tight")
        else:
            plt.show()
        return
    det = bl.CylinderDetector(distance=a.distance)
    res = bl.simulate(cr, o, bl.Source(a.target, a.kV, mA=a.mA), det)
    print(res.describe())
    print(res.top(20).to_string())
    bl.plot_pattern(res)
    if a.out:
        plt.savefig(a.out, dpi=200, bbox_inches="tight")
    else:
        plt.show()


if __name__ == "__main__":
    main()
