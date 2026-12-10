"""Build the demo notebooks demo_en.ipynb and demo_ja.ipynb from one source.

Run:  python build_demo.py      (then execute the notebooks with jupyter nbconvert --execute --inplace)
Text is written as pairs (English, Japanese). In code cells, {{English|Japanese}} is replaced per language.

デモのノートブック (英語版と日本語版) を 1 つの元から作る．
"""
import re
from pathlib import Path

import nbformat as nbf

CELLS = []


def md(en, ja):
    CELLS.append(("md", en.strip("\n"), ja.strip("\n")))


def code(src):
    CELLS.append(("code", src.strip("\n"), None))


def build(lang):
    nb = nbf.v4.new_notebook()
    for kind, a, b in CELLS:
        if kind == "md":
            nb.cells.append(nbf.v4.new_markdown_cell(a if lang == "en" else b))
        else:
            src = re.sub(r"\{\{(.*?)\|(.*?)\}\}", lambda m: m.group(1 if lang == "en" else 2), a)
            nb.cells.append(nbf.v4.new_code_cell(src))
    nb.metadata["kernelspec"] = {"display_name": "Python 3", "language": "python", "name": "python3"}
    return nb


# ================================================================ 0
md(r"""
# pybacklaue demo: back-reflection Laue simulation

This notebook walks through the functions of `pybacklaue` one by one.

| Section | Content | Main functions |
|---|---|---|
| 1 | Setup and the one-line functions | `bl.defaults`, `bl.show`, `bl.show_both` |
| 2 | Crystals | `bl.presets`, `bl.Crystal.from_spacegroup`, `bl.Crystal.from_cif` |
| 3 | X-ray source | `bl.Source` |
| 4 | Orientation and real-space views | `bl.Orientation`, `bl.show_orientation`, `bl.plot_cell` |
| 5 | Detectors | `bl.FlatDetector`, `bl.CylinderDetector` |
| 6 | Simulation and its result | `bl.simulate`, `LaueResult` |
| 7 | Drawing with the parts | `bl.plot_pattern`, `bl.show_image`, `bl.plot_setup` |
| 8 | Measured images | `bl.load_image`, `bl.fit_orientation`, `bl.overlay`, `bl.show_overlay` |
| 9 | Summary of functions | |

**Geometry.** The X-ray beam passes through a hole in the imaging plate (IP), hits the sample, and the
back-reflected beams are recorded on the plate. Laboratory frame: z along the beam (source → sample), y up,
x to the right when looking from the sample toward the plate. Lengths are in mm (detector) and Å (crystal).
""", r"""
# pybacklaue のデモ：背面反射ラウエのシミュレーション

このノートブックでは，`pybacklaue` の関数を 1 つずつ動かして確かめる．

| 章 | 内容 | 主な関数 |
|---|---|---|
| 1 | 準備と，1 行で描く関数 | `bl.defaults`，`bl.show`，`bl.show_both` |
| 2 | 結晶 | `bl.presets`，`bl.Crystal.from_spacegroup`，`bl.Crystal.from_cif` |
| 3 | X 線源 | `bl.Source` |
| 4 | 向きと，実空間の図 | `bl.Orientation`，`bl.show_orientation`，`bl.plot_cell` |
| 5 | 検出器 | `bl.FlatDetector`，`bl.CylinderDetector` |
| 6 | 計算とその結果 | `bl.simulate`，`LaueResult` |
| 7 | 部品を使って描く | `bl.plot_pattern`，`bl.show_image`，`bl.plot_setup` |
| 8 | 実測の画像 | `bl.load_image`，`bl.fit_orientation`，`bl.overlay`，`bl.show_overlay` |
| 9 | 関数の一覧 | |

**配置．** X 線はイメージングプレート (IP) の穴を通って試料に当たり，後ろへ戻る回折線が IP に写る．
実験室座標は，z が X 線の進む向き (線源 → 試料)，y が上，x が試料から IP を見て右．長さは検出器が mm，結晶が Å．
""")

# ================================================================ 1
md(r"""
## 1. Setup and the one-line functions

### 1.1 Import
""", r"""
## 1. 準備と，1 行で描く関数

### 1.1 import
""")
code(r"""
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt

import pybacklaue as bl

print(bl.__version__)
""")

md(r"""
### 1.2 Parameters: `bl.defaults`

The one-line functions take the values you omit from `bl.defaults`. The priority is
*argument of the call > `bl.defaults` > built-in value*. Change only what you need.

| Name | Built-in value | Meaning |
|---|---|---|
| `source` | W tube, 25 kV, 15 mA | X-ray source (section 3) |
| `detector` | flat plate 240 × 80 mm at 40 mm | detector (section 5). This equals the plane-converted image of the reader software |
| `pixel` | 0.2 | pixel size of measured images (mm) |
| `distance` | 40 | starting sample-to-plane distance for overlays (mm) |
| `fig_dir` | `fig` | folder for saved figures (used only when `name` is given) |
| `min_rel`, `overlay_min_rel` | 1e-3, 3e-3 | do not draw spots weaker than this fraction of the strongest |
| `n_labels` | 12 | number of spots to index |
| `beam_from`, `elev`, `azim`, `cell_alpha`, `cell_size`, `zoom` | `'left'`, 25, 90, 0.25, 30, 1.25 | appearance of the geometry panel |
| `width`, `formats`, `dpi`, `transparent` | 12, `('pdf', 'png')`, 300, `True` | figure width (inches) and saving |
| `verbose` | `True` | print the conditions below the figure |
| `lang` | `'en'` | language of printed text (`'en'` or `'ja'`) |
""", r"""
### 1.2 パラメーター：`bl.defaults`

1 行で描く関数は，省かれた値を `bl.defaults` から取る．優先順位は「呼ぶときの引数 > `bl.defaults` > 標準値」．
変えたいものだけ書けばよい．

| 名前 | 標準値 | 意味 |
|---|---|---|
| `source` | W 管，25 kV，15 mA | X 線源 (3 章) |
| `detector` | 平板 240 × 80 mm，距離 40 mm | 検出器 (5 章)．読み取りソフトが平面展開した画像と同じ |
| `pixel` | 0.2 | 実測の画像の 1 ピクセル (mm) |
| `distance` | 40 | 実測と重ねるときの，試料と面の距離の出発値 (mm) |
| `fig_dir` | `fig` | 図の保存先 (`name` を渡したときだけ使う) |
| `min_rel`，`overlay_min_rel` | 1e-3，3e-3 | 最も強い斑点に対する比がこれより小さい斑点は描かない |
| `n_labels` | 12 | 指数を付ける斑点の数 |
| `beam_from`，`elev`，`azim`，`cell_alpha`，`cell_size`，`zoom` | `'left'`，25，90，0.25，30，1.25 | 配置の図の見え方 |
| `width`，`formats`，`dpi`，`transparent` | 12，`('pdf', 'png')`，300，`True` | 図の幅 (インチ) と保存 |
| `verbose` | `True` | 図の下に条件を表示する |
| `lang` | `'en'` | 画面に出る文の言語 (`'en'` か `'ja'`) |
""")
code(r"""
bl.defaults.reset()                      # {{start from the built-in values|まず標準値に戻す}}
bl.defaults.lang = '{{en|ja}}'                 # {{language of printed text|画面に出る文の言語}}
bl.defaults.fig_dir = 'fig'              # {{folder for saved figures|図の保存先}}
bl.defaults.formats = ('png',)           # {{keep this demo light: PNG only|このデモでは PNG だけ保存する}}

IMAGE = bl.example_image()   # {{measured image bundled with the package|パッケージに同梱した実測の画像}}
print(bl.defaults)
""")

md(r"""
### 1.3 One line: `bl.show`, `bl.show_both`

```python
res = bl.show(crystal, orientation, name=None, display=True, **plot_options)
res = bl.show_both(crystal, orientation, name=None, ratio=(1, 2), display=True, **plot_options)
```

- `bl.show` draws the pattern; `bl.show_both` adds the geometry (crystal, plate, beam) on the left.
- `name='...'` saves the figure in `bl.defaults.fig_dir`.
- Both return a `LaueResult` (section 6) with the figure in `res.fig` and the axes in `res.axes`.
- Dots: area and darkness show the intensity (log scale). The orange `+` is the beam position.
  The frame of the plot is the edge of the detector.
""", r"""
### 1.3 1 行で描く：`bl.show`，`bl.show_both`

```python
res = bl.show(crystal, orientation, name=None, display=True, **plot_options)
res = bl.show_both(crystal, orientation, name=None, ratio=(1, 2), display=True, **plot_options)
```

- `bl.show` はパターンを描く．`bl.show_both` は，左に配置の図 (結晶・IP・X 線) を足す．
- `name='...'` を渡すと，`bl.defaults.fig_dir` に保存する．
- どちらも `LaueResult` (6 章) を返す．図は `res.fig`，枠は `res.axes` に入る．
- 点の面積と濃さが強度 (対数)．橙の `+` がビームの位置．グラフの枠がそのまま検出器の縁．
""")
code(r"""
cr = bl.presets.Ce5Si3()
ori = bl.Orientation(toward_source=('hkl', (0, 0, 1)), up=('uvw', (1, 0, 0)))   # {{(001) faces the source, [100] points up|(001) を線源へ，[100] を上へ}}

res = bl.show(cr, ori)
""")
code(r"""
res = bl.show_both(cr, ori, name='Ce5Si3_001')
""")

md(r"""
With `display=False` the figure is returned without being shown, so you can add to it.
Here a circle of constant scattering angle 2θ = 150° is added to the pattern.
""", r"""
`display=False` にすると，図を表示せずに受け取れるので，手を加えられる．
ここでは，散乱角 2θ = 150° の円をパターンに足す．
""")
code(r"""
res = bl.show_both(cr, bl.Orientation(('hkl', (1, 0, 0)), ('uvw', (0, 0, 1))), display=False)
ax = res.axes['pattern']
r = res.detector.distance * np.tan(np.radians(180 - 150))     # {{radius on a flat plate|平板の上での半径}}
t = np.linspace(0, 2 * np.pi, 200)
ax.plot(r * np.cos(t), r * np.sin(t), color='C2', lw=1)
ax.annotate(r'$2\theta = 150^\circ$', (0, r), xytext=(4, 4), textcoords='offset points', color='C2', fontsize=9)
plt.show()
""")

# ================================================================ 2
md(r"""
## 2. Crystals: `bl.Crystal`

### 2.1 Presets

`bl.presets` holds three crystals. `cr.summary()` prints the lattice, the volume, the density and the number of atoms.
""", r"""
## 2. 結晶：`bl.Crystal`

### 2.1 プリセット

`bl.presets` に 3 つの結晶がある．`cr.summary()` で，格子，体積，密度，原子の数が出る．
""")
code(r"""
for make in bl.presets.PRESETS.values():
    print(make().summary())
    print()
""")

md(r"""
### 2.2 From a space group and the asymmetric unit: `bl.Crystal.from_spacegroup`

```python
cr = bl.Crystal.from_spacegroup(name, spacegroup, cell, asym, hall=None, note='')
```

| Argument | Meaning |
|---|---|
| `spacegroup` | number (1–230) or Hermann–Mauguin symbol such as `'R-3c'` |
| `cell` | `(a, b, c, α, β, γ)` in Å and degrees |
| `asym` | atoms of the asymmetric unit only: `(element, x, y, z)` or `(element, x, y, z, occupancy, B)` |
| `hall` | Hall number for a non-standard setting. Default: origin choice 2, hexagonal axes for rhombohedral groups |

The example is hematite, α-Fe2O3 (R-3c, hexagonal axes; Blake *et al.*, Am. Mineral. **51**, 123 (1966)).
Check that the number of atoms and the density come out right (30 atoms, about 5.26 g/cm³).
""", r"""
### 2.2 空間群と非対称単位から作る：`bl.Crystal.from_spacegroup`

```python
cr = bl.Crystal.from_spacegroup(name, spacegroup, cell, asym, hall=None, note='')
```

| 引数 | 意味 |
|---|---|
| `spacegroup` | 番号 (1–230) か，`'R-3c'` のような Hermann–Mauguin 記号 |
| `cell` | `(a, b, c, α, β, γ)`．Å と度 |
| `asym` | 非対称単位の原子だけ．`(元素, x, y, z)` か `(元素, x, y, z, 占有率, B)` |
| `hall` | 標準でない設定を選ぶときの Hall 番号．既定は原点選択 2，菱面体の群は六方軸 |

例はヘマタイト α-Fe2O3 (R-3c，六方軸．Blake ら，Am. Mineral. **51**, 123 (1966))．
原子の数と密度が正しく出ることを確かめる (30 個，約 5.26 g/cm³)．
""")
code(r"""
fe2o3 = bl.Crystal.from_spacegroup(
    'Fe2O3', 167, (5.038, 5.038, 13.772, 90, 90, 120),
    [('Fe', 0.0,    0.0, 0.3553, 1.0, 0.5),      # Fe 12c
     ('O',  0.3059, 0.0, 0.25,   1.0, 0.5)],     # O 18e
    note='Blake et al., Am. Mineral. 51, 123 (1966)')
print(fe2o3.summary())

res = bl.show_both(fe2o3, bl.Orientation(('hkl', (0, 0, 1)), ('uvw', (1, 0, 0))))   # {{three-fold axis along the beam|3 回軸がビームの向き}}
""")

md(r"""
### 2.3 From a CIF, and what a `Crystal` can compute

`bl.Crystal.from_cif(path)` reads a CIF (needs `pymatgen`: `pip install "pybacklaue[cif]"`).

A `Crystal` gives the lattice matrices `cr.A` (direct) and `cr.B` (reciprocal, without 2π), the structure factor
`cr.structure_factor(hkl, lam)` and the linear absorption coefficient `cr.mu_linear(lam)` (1/cm).
The cell below checks two extinction rules: bcc Fe has no reflections with h + k + l odd, and NaCl (fcc) has
none with mixed parity.
""", r"""
### 2.3 CIF から作る．`Crystal` で計算できるもの

`bl.Crystal.from_cif(path)` は CIF を読む (`pymatgen` が要る：`pip install "pybacklaue[cif]"`)．

`Crystal` からは，格子の行列 `cr.A` (実格子) と `cr.B` (逆格子，2π なし)，構造因子 `cr.structure_factor(hkl, lam)`，
線吸収係数 `cr.mu_linear(lam)` (1/cm) が得られる．
下のセルでは消滅則を 2 つ確かめる．bcc の Fe は h + k + l が奇数の反射がなく，NaCl (fcc) は偶奇が混ざった反射がない．
""")
code(r"""
hkl = np.array([[1, 0, 0], [1, 1, 0], [1, 1, 1], [2, 0, 0], [2, 1, 0], [2, 1, 1], [2, 2, 0]])
lam = np.full(len(hkl), 1.0)
for c in (bl.presets.Fe(), bl.presets.NaCl()):
    F = np.abs(c.structure_factor(hkl, lam))
    print(c.name, ' '.join(f'({h}{k}{l}) {f:6.1f}' for (h, k, l), f in zip(hkl, F)))
""")

# ================================================================ 3
md(r"""
## 3. X-ray source: `bl.Source`

```python
src = bl.Source(target='W', kV=25, mA=15, lam_max=2.5, include_lines=False, line_weight=5.0, line_width=0.002)
```

- `kV` fixes the short-wavelength limit `src.lam_min = 12.398 / kV` (Å). Reflections need λ ≥ λ_min.
- `lam_max` cuts the long wavelengths (they are absorbed by air and the window).
- The continuum follows Kramers' law, with its maximum at λ = 2 λ_min.
- `include_lines=True` adds the characteristic lines whose excitation energy is below `kV` (their height is a rough guide).
- `mA` only scales all intensities.
""", r"""
## 3. X 線源：`bl.Source`

```python
src = bl.Source(target='W', kV=25, mA=15, lam_max=2.5, include_lines=False, line_weight=5.0, line_width=0.002)
```

- `kV` が短波長端 `src.lam_min = 12.398 / kV` (Å) を決める．反射には λ ≥ λ_min が必要．
- `lam_max` は長波長側の打ち切り (空気や窓で吸収される)．
- 連続スペクトルは Kramers の式で，λ = 2 λ_min で最大になる．
- `include_lines=True` で，励起エネルギーが `kV` より低い特性線を足す (高さは目安)．
- `mA` は強度全体に比例でかかるだけ．
""")
code(r"""
lam = np.linspace(0.2, 3.0, 1500)
fig, axs = plt.subplots(1, 2, figsize=(9, 3.2), layout='constrained')
for i, kV in enumerate((20, 25, 40)):
    s = bl.Source('W', kV)
    axs[0].plot(lam, s.intensity(lam), color=f'C{i}', label=f'W {kV} kV')
axs[0].set_title('(a) Continuum vs tube voltage', loc='left')
axs[1].plot(lam, bl.Source('W', 25, include_lines=True).intensity(lam), color='C0', label='W 25 kV with L lines')
axs[1].plot(lam, bl.Source('Cu', 25, include_lines=True).intensity(lam), color='C1', label='Cu 25 kV with K lines')
axs[1].set_title('(b) With characteristic lines', loc='left')
for ax in axs:
    ax.set_xlabel('Wavelength (Å)')
    ax.set_ylabel('Intensity (arb. units)')
    ax.legend(frameon=False, fontsize=8)
    ax.tick_params(labelleft=True, labelbottom=True, which='both', pad=6, direction='in',
                   bottom=True, top=True, left=True, right=True)
plt.show()
print(bl.Source('W', 25, include_lines=True))
""")

# ================================================================ 4
md(r"""
## 4. Orientation and real-space views

### 4.1 `bl.Orientation`

```python
ori = bl.Orientation(toward_source=('hkl', (0, 0, 1)), up=('uvw', (1, 0, 0)), rx=0, ry=0, rz=0)
```

- `toward_source`: the direction that faces the X-ray source. Its spot comes to the centre of the pattern.
- `up`: the direction brought closest to vertical up.
- Each is `('hkl', (h, k, l))` — the **normal of a plane** — or `('uvw', (u, v, w))` — a **direct-lattice direction**.
  The two differ unless the crystal is cubic.
- `rx`, `ry`, `rz`: extra rotations in degrees, applied in this order about the laboratory x axis (tilt up/down),
  y axis (swing left/right) and z axis (about the beam).

`bl.show_orientation` draws the crystal inside the camera and prints which crystal directions lie along the
laboratory axes.
""", r"""
## 4. 向きと，実空間の図

### 4.1 `bl.Orientation`

```python
ori = bl.Orientation(toward_source=('hkl', (0, 0, 1)), up=('uvw', (1, 0, 0)), rx=0, ry=0, rz=0)
```

- `toward_source`：X 線源の方を向く方向．この面の斑点がパターンの中心に来る．
- `up`：上向きにいちばん近づける方向．
- どちらも `('hkl', (h, k, l))` (**面の法線**) か `('uvw', (u, v, w))` (**実格子の方向**) で書く．
  立方晶でなければ，この 2 つは一般に違う向きになる．
- `rx`，`ry`，`rz`：そのあとに足す回転 (度)．実験室の x 軸 (上下のあおり)，y 軸 (左右の振り)，z 軸 (ビームのまわり) の順にかける．

`bl.show_orientation` は，装置の中の結晶を描き，実験室の軸に結晶のどの方向が来ているかの表を出す．
""")
code(r"""
ori2 = bl.Orientation(('hkl', (1, 0, 1)), ('uvw', (0, 1, 0)), ry=10)
fig = bl.show_orientation(cr, ori2)
""")
md(r"""
### 4.2 Planes and directions in the unit cell: `bl.plot_cell`

The normal of (101) and the direction [101] are not parallel in a tetragonal crystal. `bl.plot_cell` shows this.
""", r"""
### 4.2 単位胞の中の面と方向：`bl.plot_cell`

正方晶では，(101) の法線と [101] の方向は平行でない．`bl.plot_cell` でそれを確かめる．
""")
code(r"""
bl.plot_cell(cr, hkl=(1, 0, 1), uvw=(1, 0, 1))
plt.show()
""")
md(r"""
### 4.3 Small rotations

The same crystal with `rx`, `ry`, `rz`. `rx` moves the pattern up/down, `ry` left/right, `rz` turns it about the centre.
""", r"""
### 4.3 向きを少しずらす

同じ結晶に `rx`，`ry`，`rz` を足す．`rx` でパターンが上下に，`ry` で左右に動き，`rz` で中心のまわりに回る．
""")
code(r"""
fig, axs = plt.subplots(2, 2, figsize=(11, 5), layout='constrained')
cases = [('(a) no rotation', {}), ('(b) rx = 5', dict(rx=5)), ('(c) ry = 5', dict(ry=5)), ('(d) rz = 20', dict(rz=20))]
for ax, (title, kw) in zip(axs.flat, cases):
    r = bl.simulate(cr, bl.Orientation(('hkl', (0, 0, 1)), ('uvw', (1, 0, 0)), **kw), bl.defaults.source, bl.defaults.detector)
    bl.plot_pattern(r, ax=ax, n_labels=4, title=title)
plt.show()
""")

# ================================================================ 5
md(r"""
## 5. Detectors

| Class | What it is | Coordinates |
|---|---|---|
| `bl.FlatDetector(distance, width, height, back=True, hole_radius=0)` | flat plate; `back=True` is back reflection | (x, y) in mm |
| `bl.FlatDetector.converted(width=240, height=80, distance=40)` | the plane-converted image written by the reader software (the default of `bl.defaults`) | (x, y) in mm |
| `bl.CylinderDetector(radius=57.3, distance=40, arc=120, height=80, hole_radius=5)` | cylindrical plate with a vertical axis, unrolled | (s, v): arc length and height in mm |

The same crystal on the unrolled cylinder and on the plane-converted image: the cylinder compresses the pattern
horizontally at large angles.
""", r"""
## 5. 検出器

| クラス | 何か | 座標 |
|---|---|---|
| `bl.FlatDetector(distance, width, height, back=True, hole_radius=0)` | 平板．`back=True` で背面反射 | (x, y) mm |
| `bl.FlatDetector.converted(width=240, height=80, distance=40)` | 読み取りソフトが平面展開して書き出す画像 (`bl.defaults` の標準) | (x, y) mm |
| `bl.CylinderDetector(radius=57.3, distance=40, arc=120, height=80, hole_radius=5)` | 軸が鉛直の円筒 IP を広げたもの | (s, v)：弧長と高さ mm |

同じ結晶を，円筒を広げた座標と，平面展開した画像の座標で描く．円筒では，角度の大きい所が横に縮んで見える．
""")
code(r"""
flat = bl.FlatDetector.converted()
cyl = bl.CylinderDetector()
print(flat)
print(cyl)

fig, axs = plt.subplots(1, 2, figsize=(12, 3.6), layout='constrained', width_ratios=(1, 2))
bl.plot_pattern(bl.simulate(cr, ori, bl.defaults.source, cyl), ax=axs[0], n_labels=5, title='(a) Unrolled cylinder')
bl.plot_pattern(bl.simulate(cr, ori, bl.defaults.source, flat), ax=axs[1], n_labels=5, title='(b) Plane-converted image')
plt.show()
""")

# ================================================================ 6
md(r"""
## 6. Simulation and its result: `bl.simulate`

```python
res = bl.simulate(crystal, orientation=None, source=None, detector=None,
                  absorption=True, anomalous=True, surface_normal=None, dmin=None, rel_cut=1e-4)
```

`bl.simulate` is a part: it does **not** read `bl.defaults`. Omitted arguments take the built-in values
(W tube 25 kV; cylindrical plate), so pass `bl.defaults.source` and `bl.defaults.detector` to use your settings.

The result `res` is a `LaueResult`:

| Attribute | Content |
|---|---|
| `res.spots` | table with one row per spot (harmonics summed), strongest first |
| `res.reflections` | every reflection, including harmonics |
| `res.top(n)` | the `n` strongest spots |
| `res.describe()` | the conditions as text |
| `res.crystal`, `res.orientation`, `res.source`, `res.detector` | the inputs |

Columns of `res.spots`: `h k l` (primitive indices), `u v` (position on the detector, mm), `two_theta` (deg),
`lam_long` (longest contributing wavelength, Å), `n_list` (contributing harmonic orders), `n_strong` (strongest order),
`I`, `I_rel` (relative to the strongest), `x_plane y_plane` (position on the plane-converted image),
`alpha beta gamma delta` (angles as defined in IPX-Ray3 Laue Alignment; γ and δ are the goniometer corrections).
""", r"""
## 6. 計算とその結果：`bl.simulate`

```python
res = bl.simulate(crystal, orientation=None, source=None, detector=None,
                  absorption=True, anomalous=True, surface_normal=None, dmin=None, rel_cut=1e-4)
```

`bl.simulate` は部品で，`bl.defaults` を**読まない**．省いた引数は標準値 (W 管 25 kV，円筒 IP) になるので，
自分の設定で計算するには `bl.defaults.source` と `bl.defaults.detector` を渡す．

結果 `res` は `LaueResult`：

| 属性 | 中身 |
|---|---|
| `res.spots` | 斑点ごとに 1 行の表 (高調波は足してある)．強い順 |
| `res.reflections` | 高調波を含むすべての反射 |
| `res.top(n)` | 強い順に `n` 個 |
| `res.describe()` | 条件を文字で |
| `res.crystal`，`res.orientation`，`res.source`，`res.detector` | 入力 |

`res.spots` の列：`h k l` (既約の指数)，`u v` (検出器の上の位置，mm)，`two_theta` (度)，
`lam_long` (効いている反射のうち最も長い波長，Å)，`n_list` (効いている高調波の次数)，`n_strong` (最も強い次数)，
`I`，`I_rel` (最強に対する比)，`x_plane y_plane` (平面展開した画像での位置)，
`alpha beta gamma delta` (IPX-Ray3 Laue Alignment と同じ定義の角度．γ と δ はゴニオの補正角)．
""")
code(r"""
res = bl.simulate(cr, bl.Orientation(('hkl', (0, 0, 1)), ('uvw', (1, 0, 0)), rx=3, ry=-5), bl.defaults.source, bl.defaults.detector)
print(res.describe())
res.top(8)[['h', 'k', 'l', 'u', 'v', 'two_theta', 'lam_long', 'n_list', 'I_rel', 'gamma', 'delta']].round(3)
""")
md(r"""
The row of the plane that faces the source, (001), gives the tilt directly: `gamma` and `delta` are the angles by
which the goniometer must be turned to bring that plane normal onto the beam. Here γ = 3.0° and δ = 5.0°: the same
magnitudes as `rx = 3`, `ry = -5` (the signs follow the convention of IPX-Ray3).
""", r"""
線源を向く面 (001) の行から，傾きがそのまま読める．`gamma` と `delta` は，その面の法線をビームに重ねるために
ゴニオを回す角度である．ここでは γ = 3.0°，δ = 5.0° で，`rx = 3`，`ry = -5` と同じ大きさになる (符号は IPX-Ray3 の決まりに従う)．
""")
code(r"""
row = res.spots[(res.spots.h == 0) & (res.spots.k == 0) & (res.spots.l == 1)]
row[['h', 'k', 'l', 'u', 'v', 'alpha', 'beta', 'gamma', 'delta']].round(3)
""")

# ================================================================ 7
md(r"""
## 7. Drawing with the parts

| Function | Draws |
|---|---|
| `bl.plot_pattern(res, ax=None, scale='log', min_rel=1e-3, n_labels=15, size=60, flip_h=False, title=None)` | spots as dots |
| `bl.show_image(res, ax=None, gamma=0.3, pixel=0.1, spot_sigma=0.3)` | an image like the plate; `bl.render_image(res)` returns the array |
| `bl.plot_setup(crystal, orientation, detector, ax=ax, elev=25, azim=90, ...)` | the geometry on a 3D axes |

All take `ax`, so they can be placed in any figure of your own.
""", r"""
## 7. 部品を使って描く

| 関数 | 描くもの |
|---|---|
| `bl.plot_pattern(res, ax=None, scale='log', min_rel=1e-3, n_labels=15, size=60, flip_h=False, title=None)` | 斑点を点で |
| `bl.show_image(res, ax=None, gamma=0.3, pixel=0.1, spot_sigma=0.3)` | IP の画像のように．`bl.render_image(res)` は配列を返す |
| `bl.plot_setup(crystal, orientation, detector, ax=ax, elev=25, azim=90, ...)` | 配置を 3D の枠に |

どれも `ax` を受け取るので，自分の図の好きな場所に置ける．
""")
code(r"""
res = bl.simulate(cr, ori, bl.defaults.source, bl.defaults.detector)
fig, axs = plt.subplots(3, 1, figsize=(9, 9.5), layout='constrained')
bl.plot_pattern(res, ax=axs[0], title='(a) plot_pattern, default (log scale)')
bl.plot_pattern(res, ax=axs[1], scale='linear', n_labels=5, title="(b) plot_pattern, scale='linear'")
bl.show_image(res, ax=axs[2], gamma=0.3, pixel=0.2, spot_sigma=0.4)
axs[2].set_title('(c) show_image', loc='left')
plt.show()

img_array, extent = bl.render_image(res, pixel=0.2)
print(img_array.shape, extent)
""")
md(r"""
Comparing conditions: tube voltage and crystals. A higher voltage shortens λ_min and adds spots.
""", r"""
条件を比べる：管電圧と結晶．電圧を上げると λ_min が短くなり，斑点が増える．
""")
code(r"""
fig, axs = plt.subplots(2, 2, figsize=(12, 5), layout='constrained')
o001 = bl.Orientation(('hkl', (0, 0, 1)), ('uvw', (1, 0, 0)))
panels = [('(a) Ce5Si3, 20 kV', cr, bl.Source('W', 20)), ('(b) Ce5Si3, 40 kV', cr, bl.Source('W', 40)),
          ('(c) NaCl, 25 kV', bl.presets.NaCl(), bl.Source('W', 25)), ('(d) Fe, 25 kV', bl.presets.Fe(), bl.Source('W', 25))]
for ax, (title, c, s) in zip(axs.flat, panels):
    r = bl.simulate(c, o001, s, bl.defaults.detector)
    bl.plot_pattern(r, ax=ax, n_labels=4, title=f'{title}: {len(r.spots)} spots')
plt.show()
""")

# ================================================================ 8
md(r"""
## 8. Measured images

The bundled example `bl.example_image()` is a back-reflection Laue image of a Ce5Si3 single crystal, read at
120 × 80 mm / 200 μm and plane-converted by the reader software (1200 × 400 pixels, 16 bit). The (001) plane
faced the source with [100] roughly up.

### 8.1 Read: `bl.load_image`

```python
img = bl.load_image(path, pixel=0.2, center=None, flip_h=False, dark_spots=True)
```

- TIFF (8, 16, 32 bit), PNG, JPEG and BMP are read. `'~/...'` is expanded.
- The size in mm is *pixels × `pixel`*: only the pixel size is needed.
- `center` is the beam centre in pixels; it is found automatically when omitted and refined by the fit.
- `img.spots` are the spots found in the image (`img.find_spots(nsigma=4, ...)` to tune).
""", r"""
## 8. 実測の画像

同梱の例 `bl.example_image()` は，Ce5Si3 の単結晶の背面反射ラウエ像で，120 × 80 mm / 200 μm で読み取り，
読み取りソフトで平面展開したもの (1200 × 400 ピクセル，16 bit)．(001) を線源に向け，[100] をほぼ上にして撮った．

### 8.1 読む：`bl.load_image`

```python
img = bl.load_image(path, pixel=0.2, center=None, flip_h=False, dark_spots=True)
```

- TIFF (8，16，32 bit)，PNG，JPEG，BMP が読める．`'~/...'` はホームフォルダに読み替える．
- 大きさ (mm) は「ピクセル数 × `pixel`」で決まるので，入れるのは 1 ピクセルの大きさだけ．
- `center` はビームの中心 (ピクセル)．省くと自動で探し，あとで自動合わせが直す．
- `img.spots` は画像から拾った斑点 (`img.find_spots(nsigma=4, ...)` で調整できる)．
""")
code(r"""
img = bl.load_image(IMAGE, pixel=0.2)
print(img.describe())
print(len(img.spots), '{{spots found|個の斑点を拾った}}')
img.spots.head(5).round(2)
""")
md(r"""
### 8.2 Fit: `bl.fit_orientation`

```python
fit = bl.fit_orientation(img, crystal, orientation, source=None, distance=40, search=10, step=1,
                         rz_search=None, top=300, tol=1.0, fit_distance=True, fit_center=True, null_trials=0)
```

Starting from `orientation`, a range of ±`search` degrees is scanned, and the best candidates are refined together
with the distance and the beam centre. `fit.describe()` reports how many measured spots have a simulated spot within
`tol` mm. The lattice constants are not refined, so the fitted distance absorbs their errors.

The search picks the best of thousands of orientations, so a wrong crystal or a wrong starting orientation still
matches a fifth to a third of the spots. `fit.warnings` lists the reasons to doubt a fit (`fit.ok` is `False`
when there is any), and `null_trials=3` reports the number of matches of the same fit on random positions.
""", r"""
### 8.2 向きを合わせる：`bl.fit_orientation`

```python
fit = bl.fit_orientation(img, crystal, orientation, source=None, distance=40, search=10, step=1,
                         rz_search=None, top=300, tol=1.0, fit_distance=True, fit_center=True, null_trials=0)
```

`orientation` から出発して ±`search` 度の範囲を探し，よく合う候補を，距離とビーム中心も一緒に細かく詰める．
`fit.describe()` で，実測の斑点のうち `tol` mm 以内に計算の斑点があるものの数が出る．
格子定数は動かさないので，その誤差は合わせた距離に混じる．

自動合わせは多数の向きから最良を選ぶので，結晶や出発の向きが違っていても斑点の 2〜3 割は一致する．
`fit.warnings` に結果を疑う理由が入り (1 つでもあれば `fit.ok` が `False`)，`null_trials=3` を付けると，
同じ合わせをでたらめな位置にかけたときの一致数が出る．
""")
code(r"""
fit = bl.fit_orientation(img, cr, ori, bl.defaults.source)
print(fit.describe())

fig, ax = plt.subplots(figsize=(12, 4.4), layout='constrained')
bl.overlay(img, fit, ax=ax, show_found=True, title='Measured (grey) + simulated (circles); x = spots found in the image')
plt.show()
""")
md(r"""
### 8.3 One line: `bl.show_overlay`

```python
res = bl.show_overlay(image, crystal, orientation, fit=True, name=None, search=10, display=True, **overlay_options)
```

- `image`: a path or an image read with `bl.load_image`.
- `fit=True` fits the orientation and draws the geometry panel with the fitted orientation; the fit is in `res.fit`.
- `fit=False` overlays the given orientation as it is.
""", r"""
### 8.3 1 行で行う：`bl.show_overlay`

```python
res = bl.show_overlay(image, crystal, orientation, fit=True, name=None, search=10, display=True, **overlay_options)
```

- `image`：パスか，`bl.load_image` で読んだもの．
- `fit=True` で向きを合わせ，左の配置の図も合わせた向きで描く．結果は `res.fit` に入る．
- `fit=False` なら，指定した向きのまま重ねる．
""")
code(r"""
res = bl.show_overlay(IMAGE, cr, ori, fit=True, name='Ce5Si3_001_overlay')
""")
code(r"""
res = bl.show_overlay(IMAGE, cr, ori, fit=False)   # {{not fitted: the nominal orientation is off by about 2 degrees|合わせない場合．指定した向きは約 2 度ずれている}}
""")
md(r"""
**Notes on this example**

- The pattern of (001) with [100] up is mirror-symmetric, so this image cannot tell whether the image is
  mirrored left-right (`flip_h`). Check with a less symmetric orientation.
- [100] and [010] are equivalent in a tetragonal crystal.
- Two large blobs near the right edge are not reproduced by the simulation.
""", r"""
**この例についての注意**

- (001) を線源に向け [100] を上にしたパターンは左右対称なので，この画像からは左右が反転しているか (`flip_h`) を決められない．
  対称の低い向きで確かめること．
- 正方晶では [100] と [010] は等価．
- 右端近くの 2 つの大きな黒い塊は，計算では再現されない．
""")

# ================================================================ 9
md(r"""
## 9. Summary of functions

| Group | Function | Purpose |
|---|---|---|
| One line | `bl.show(cr, ori, name=...)` | pattern |
| | `bl.show_both(cr, ori, name=...)` | geometry + pattern |
| | `bl.show_overlay(image, cr, ori, fit=True, name=...)` | geometry + measured image with the simulation |
| Settings | `bl.defaults`, `bl.defaults.reset()` | values used when arguments are omitted |
| Crystal | `bl.presets.NaCl()`, `.Fe()`, `.Ce5Si3()` | presets |
| | `bl.Crystal.from_spacegroup(name, spacegroup, cell, asym)` | from a space group |
| | `bl.Crystal.from_cif(path)` | from a CIF |
| Source | `bl.Source(target, kV, mA, lam_max, include_lines)` | X-ray tube |
| Orientation | `bl.Orientation(toward_source, up, rx, ry, rz)` | sample orientation |
| Detector | `bl.FlatDetector(...)`, `bl.FlatDetector.converted(...)`, `bl.CylinderDetector(...)` | detectors |
| Simulation | `bl.simulate(cr, ori, source, detector)` → `LaueResult` | spot table |
| Drawing | `bl.plot_pattern`, `bl.show_image`, `bl.render_image` | pattern |
| | `bl.show_orientation`, `bl.plot_setup`, `bl.plot_cell`, `bl.describe_orientation` | real-space views |
| Measured | `bl.load_image`, `bl.fit_orientation`, `bl.overlay` | measured images |
| Other | `bl.interactive(cr, ori)` | sliders in JupyterLab (needs ipywidgets) |
| | `python -m pybacklaue --check` | check the installation |
""", r"""
## 9. 関数の一覧

| 区分 | 関数 | 用途 |
|---|---|---|
| 1 行で全部 | `bl.show(cr, ori, name=...)` | パターン |
| | `bl.show_both(cr, ori, name=...)` | 配置 + パターン |
| | `bl.show_overlay(image, cr, ori, fit=True, name=...)` | 配置 + 実測に計算を重ねた図 |
| 設定 | `bl.defaults`，`bl.defaults.reset()` | 引数を省いたときに使う値 |
| 結晶 | `bl.presets.NaCl()`，`.Fe()`，`.Ce5Si3()` | プリセット |
| | `bl.Crystal.from_spacegroup(name, spacegroup, cell, asym)` | 空間群から作る |
| | `bl.Crystal.from_cif(path)` | CIF から作る |
| 線源 | `bl.Source(target, kV, mA, lam_max, include_lines)` | X 線管 |
| 向き | `bl.Orientation(toward_source, up, rx, ry, rz)` | 試料の向き |
| 検出器 | `bl.FlatDetector(...)`，`bl.FlatDetector.converted(...)`，`bl.CylinderDetector(...)` | 検出器 |
| 計算 | `bl.simulate(cr, ori, source, detector)` → `LaueResult` | 斑点の表 |
| 描画 | `bl.plot_pattern`，`bl.show_image`，`bl.render_image` | パターン |
| | `bl.show_orientation`，`bl.plot_setup`，`bl.plot_cell`，`bl.describe_orientation` | 実空間の図 |
| 実測 | `bl.load_image`，`bl.fit_orientation`，`bl.overlay` | 実測の画像 |
| その他 | `bl.interactive(cr, ori)` | JupyterLab のスライダー (ipywidgets が要る) |
| | `python -m pybacklaue --check` | 入ったかどうかの確認 |
""")

if __name__ == "__main__":
    here = Path(__file__).parent
    for lang in ("en", "ja"):
        nbf.write(build(lang), here / f"demo_{lang}.ipynb")
        print("wrote", f"demo_{lang}.ipynb", len(CELLS), "cells")
