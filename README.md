# pybacklaue

[日本語の説明はこちら (README.ja.md)](https://github.com/RKKY/pybacklaue/blob/main/README.ja.md)

**pybacklaue** simulates back-reflection Laue patterns — the positions *and* the intensities of the spots — and
overlays them on measured images to find the orientation of a single crystal.

It was written for a laboratory back-reflection Laue camera with a cylindrical imaging plate (Rigaku IPX-LC) and
a tungsten tube, but flat detectors and other tube targets (Cu, Mo, Ag) work too.

![overlay](https://raw.githubusercontent.com/RKKY/pybacklaue/main/docs/fig/show_overlay_Ce5Si3_001.png)

*Left: the crystal inside the camera with the fitted orientation. Right: a measured image of Ce5Si3 (001)
with the simulated spots (circles) on top. One line of code: `bl.show_overlay(image, crystal, orientation)`.*

## Install

```bash
pip install pybacklaue
```

Optional extras: `pip install "pybacklaue[cif]"` to read CIF files (pymatgen), `"pybacklaue[jupyter]"` for sliders (ipywidgets).

In a conda environment, install the dependencies with conda first and then pybacklaue without them,
so that pip does not replace packages managed by conda:

```bash
conda install -c conda-forge numpy scipy pandas matplotlib pillow spglib xraylib
pip install --no-deps pybacklaue
```

The development version: `pip install git+https://github.com/RKKY/pybacklaue`

Check the installation with `python -m pybacklaue --check`.

## Quick start

```python
import pybacklaue as bl

cr = bl.presets.Ce5Si3()                                              # presets: NaCl, Fe, Ce5Si3
ori = bl.Orientation(("hkl", (0, 0, 1)), ("uvw", (1, 0, 0)))          # (001) faces the source, [100] points up

res = bl.show(cr, ori)                                                # pattern
res = bl.show_both(cr, ori, name="Ce5Si3_001")                        # geometry + pattern, saved as fig/Ce5Si3_001.pdf/.png
res = bl.show_overlay(bl.example_image(), cr, ori)                    # overlay on a measured image, orientation fitted
res.top(20)                                                           # table of the strongest spots
```

Your own crystal is entered with a space group and the atoms of the asymmetric unit, or read from a CIF:

```python
hematite = bl.Crystal.from_spacegroup(
    "Fe2O3", 167, (5.038, 5.038, 13.772, 90, 90, 120),                # name, space group (number or symbol), a b c α β γ
    [("Fe", 0.0, 0.0, 0.3553), ("O", 0.3059, 0.0, 0.25)])             # (element, x, y, z[, occupancy, B])
mine = bl.Crystal.from_cif("structure.cif")                           # needs pymatgen
```

The notebooks walk through every function: [demo_en.ipynb](https://github.com/RKKY/pybacklaue/blob/main/notebooks/demo_en.ipynb) in English, [demo_ja.ipynb](https://github.com/RKKY/pybacklaue/blob/main/notebooks/demo_ja.ipynb) in Japanese.

## Two layers

| Layer | Functions | Use |
|---|---|---|
| One line | `bl.show`, `bl.show_both`, `bl.show_overlay` | See everything at once while aligning a crystal |
| Parts | `bl.simulate`, `bl.plot_pattern`, `bl.plot_setup`, `bl.plot_cell`, `bl.render_image`, `bl.load_image`, `bl.fit_orientation`, `bl.overlay` | Build your own figures and analyses |

The one-line functions return the same `LaueResult` as `bl.simulate`, with extras: `res.fig`, `res.axes`
(`'pattern'`, `'setup'`), `res.fit` (the fit) and `res.image` (the measured image). Call them with
`display=False` to add to the figure before showing it.

Arguments you omit are taken from `bl.defaults`; priority is *argument > `bl.defaults` > built-in value*.

```python
bl.defaults.source = bl.Source(target="W", kV=20, mA=15)              # change only what you need
bl.defaults.detector = bl.CylinderDetector()                          # unrolled cylindrical plate instead of the flat image
bl.defaults.pixel = 0.1                                               # pixel size of measured images (mm)
bl.defaults.fig_dir = "~/laue/fig"                                    # where named figures are saved
bl.defaults.lang = "ja"                                               # printed text in Japanese (default "en")
print(bl.defaults)                                                    # all settings
bl.defaults.reset()
```

## Measured images

`bl.load_image` reads TIFF (8/16/32 bit), PNG, JPEG and BMP. The size in mm is *number of pixels × pixel size*, so
only the pixel size has to be given. The images supported are those exported by the reader software after plane
conversion (for IPX-Ray3: "240 Converted", 240 × 80 mm at 0.2 mm per pixel); they are treated as a projection
onto a flat plate. Images of the unrolled cylinder are not supported yet.

```python
img = bl.load_image(bl.example_image(), pixel=0.2)
fit = bl.fit_orientation(img, cr, ori)        # refines rx, ry, rz, the distance and the beam centre
print(fit.describe())                         # number of matched spots, deviation, orientation
bl.overlay(img, fit)
```

For the bundled example image, 52 of 70 spots found in the image match within 1 mm.
The fit searches ±10° around the starting orientation by default (`search=`); the lattice constants are not refined.

**How far to trust a fit.** The search picks the best of thousands of orientations, so some spots always match:
the same fit applied to random positions matches about 13 of 70, and a wrong crystal or a wrong starting
orientation matched 11 to 26 of 70 on this image. A correct fit matches most of the spots. `fit.warnings` lists
the reasons for doubt (fewer than half of the spots match, a value at the edge of the search range, the beam
centre moved far) and `fit.ok` is `False` when there is any; `null_trials=3` measures the chance level for your
own image. A mirrored image (wrong `flip_h`) fits equally well with the signs of `ry` and `rz` reversed, so the
number of matches cannot tell you whether the image is mirrored.

## Conventions

- Laboratory frame: z along the beam (source → sample), y up, x to the right when looking from the sample toward the plate.
- `Orientation(toward_source, up, rx, ry, rz)`: the first two set the crystal; then rotations (deg) about x, y, z are applied in this order.
- Cylindrical plate coordinates (s, v): arc length from the plate centre and height, in mm. Flat plate: (x, y) in mm.
- Lengths: Å for the crystal, mm for the detector. The reciprocal lattice has no 2π (|G| = 1/d).
- `res.spots` columns: `h k l` (primitive), `u v` (detector coordinates), `two_theta`, `lam_long` (longest contributing
  wavelength), `n_list` (contributing harmonic orders), `n_strong`, `I`, `I_rel`, `x_plane y_plane` (coordinates on the
  plane-converted image), and `alpha beta gamma delta` (angles as defined in IPX-Ray3 Laue Alignment).

## What the intensities include

Included: structure factors (f0, f′, f″ from xraylib, isotropic displacement), Kramers continuum of the tube,
λ⁴/(2 sin²θ), polarisation factor for an unpolarised beam, absorption in a thick crystal (surface normal to the
beam by default), sum over harmonics. Characteristic lines can be added with `Source(include_lines=True)` (their
height is a rough guide).

Not included: absorption by the Be window and air, wavelength dependence of the plate sensitivity, oblique
incidence on the plate, spot size and shape, mosaicity. Intensities are therefore a guide, not a quantitative prediction.

## Tests

```bash
git clone https://github.com/RKKY/pybacklaue
cd pybacklaue
pip install ".[test]"
python -m pytest -q tests
```

## Credits and licence

MIT licence. Copyright (c) 2026 Riki Kobayashi, Multidimensional Freedom Correlation Laboratory (MFCL).

The atomic coordinates of the Ce5Si3 preset are from the Materials Project (mp-570175), licensed under CC BY 4.0.
pybacklaue uses [spglib](https://spglib.readthedocs.io) for space-group operations and
[xraylib](https://github.com/tschoonj/xraylib) for scattering factors and absorption coefficients.
