# pybacklaue

[English README](https://github.com/RKKY/pybacklaue/blob/main/README.md)

**pybacklaue** は，背面反射ラウエのパターン(斑点の位置と濃淡)を計算し，実測の画像に重ねて単結晶の向きを求める Python パッケージです．

円筒のイメージングプレートを使う実験室の背面反射ラウエカメラ(リガク IPX-LC)とタングステン管を想定して作りましたが，平板の検出器や他のターゲット(Cu，Mo，Ag)でも使えます．

![overlay](https://raw.githubusercontent.com/RKKY/pybacklaue/main/docs/fig/show_overlay_Ce5Si3_001.png)

*左：装置の中の結晶(合わせた向き)．右：Ce5Si3 (001) の実測の画像に，計算の斑点(丸)を重ねたもの．`bl.show_overlay(image, crystal, orientation)` の 1 行で描けます．*

## 入れ方

```bash
pip install pybacklaue
```

追加の機能：CIF を読むなら `pip install "pybacklaue[cif]"`(pymatgen)，スライダーを使うなら `"pybacklaue[jupyter]"`(ipywidgets)．

conda の環境では，依存パッケージを先に conda で入れ，pybacklaue だけを依存なしで入れます．
pip が conda の管理するパッケージを入れ替えないようにするためです．

```bash
conda install -c conda-forge numpy scipy pandas matplotlib pillow spglib xraylib
pip install --no-deps pybacklaue
```

開発版：`pip install git+https://github.com/RKKY/pybacklaue`

`python -m pybacklaue --check` で，入ったかどうかを確かめられます．

## 最初の例

```python
import pybacklaue as bl

cr = bl.presets.Ce5Si3()                                              # プリセット: NaCl, Fe, Ce5Si3
ori = bl.Orientation(("hkl", (0, 0, 1)), ("uvw", (1, 0, 0)))          # (001) を線源へ，[100] を上へ

res = bl.show(cr, ori)                                                # パターン
res = bl.show_both(cr, ori, name="Ce5Si3_001")                        # 配置の図 + パターン．fig/Ce5Si3_001.pdf と .png に保存
res = bl.show_overlay(bl.example_image(), cr, ori)                    # 実測に重ねる．向きは自動で合わせる
res.top(20)                                                           # 強い斑点の表
```

自分の結晶は，空間群と非対称単位の原子で入れるか，CIF から読みます．

```python
hematite = bl.Crystal.from_spacegroup(
    "Fe2O3", 167, (5.038, 5.038, 13.772, 90, 90, 120),                # 名前，空間群 (番号か記号)，a b c α β γ
    [("Fe", 0.0, 0.0, 0.3553), ("O", 0.3059, 0.0, 0.25)])             # (元素, x, y, z[, 占有率, B])
mine = bl.Crystal.from_cif("structure.cif")                           # pymatgen が必要
```

ノートブックで，すべての関数を順に試せます．[demo_ja.ipynb](https://github.com/RKKY/pybacklaue/blob/main/notebooks/demo_ja.ipynb) が日本語，[demo_en.ipynb](https://github.com/RKKY/pybacklaue/blob/main/notebooks/demo_en.ipynb) が英語です．

## 2 層の作り

| 層 | 関数 | 使いどころ |
|---|---|---|
| 1 行で全部 | `bl.show`，`bl.show_both`，`bl.show_overlay` | 軸立ての現場で，必要な情報を一度に見る |
| 部品 | `bl.simulate`，`bl.plot_pattern`，`bl.plot_setup`，`bl.plot_cell`，`bl.render_image`，`bl.load_image`，`bl.fit_orientation`，`bl.overlay` | 自分で図や解析を組む |

1 行の関数は `bl.simulate` と同じ `LaueResult` を返し，それに `res.fig`，`res.axes`(`'pattern'`，`'setup'`)，`res.fit`(自動合わせの結果)，`res.image`(実測の画像)が付きます．`display=False` で呼ぶと，図に手を加えてから自分で表示できます．

省いた引数には `bl.defaults` の値が使われます．優先順位は「呼ぶときの引数 > `bl.defaults` > 標準値」です．

```python
bl.defaults.source = bl.Source(target="W", kV=20, mA=15)              # 変えたいものだけ書く
bl.defaults.detector = bl.CylinderDetector()                          # 平面展開ではなく，円筒 IP を広げた座標にする
bl.defaults.pixel = 0.1                                               # 実測の画像の 1 ピクセル (mm)
bl.defaults.fig_dir = "~/laue/fig"                                    # 名前を付けた図の保存先
bl.defaults.lang = "ja"                                               # 画面に出る文を日本語にする (標準は "en")
print(bl.defaults)                                                    # 設定の一覧
bl.defaults.reset()
```

## 実測の画像

`bl.load_image` は TIFF(8，16，32 bit)，PNG，JPEG，BMP を読みます．大きさ(mm)は「ピクセル数 × 1 ピクセルの大きさ」で決まるので，入れるのは 1 ピクセルの大きさだけです．対象は，読み取りソフトが平面展開して書き出した画像(IPX-Ray3 なら「240 Converted」，240 × 80 mm，1 ピクセル 0.2 mm)で，平板への投影として扱います．円筒のまま(展開前)の画像には，まだ対応していません．

```python
img = bl.load_image(bl.example_image(), pixel=0.2)
fit = bl.fit_orientation(img, cr, ori)        # rx, ry, rz，距離，ビーム中心を合わせる
print(fit.describe())                         # 一致した斑点の数，ずれ，向き
bl.overlay(img, fit)
```

同梱の例の画像では，画像から拾った斑点 70 個のうち 52 個が 1 mm 以内で一致します．自動合わせは，標準で出発点の向きの ±10° を探します(`search=`)．格子定数は動かしません．

**合わせた結果をどこまで信じるか．** 自動合わせは多数の向きの中から最もよく合うものを選ぶので，何を入れても斑点の一部は一致します．同じ合わせをでたらめな位置にかけると 70 個中 約 13 個が一致し，この画像に違う結晶や違う出発の向きを与えた場合は 70 個中 11〜26 個が一致しました．正しく合っていれば，斑点の大半が一致します．`fit.warnings` に疑う理由(一致が半分未満，探索範囲の端にある，ビーム中心が大きく動いた)が入り，1 つでもあれば `fit.ok` が `False` になります．`null_trials=3` を付けると，自分の画像での偶然の水準を測れます．左右が反転した画像(`flip_h` の誤り)は，`ry` と `rz` の符号が逆の解で同じだけ合うので，画像が反転しているかどうかは一致数では分かりません．

## 決まり

- 実験室座標：z は X 線の進む向き(線源 → 試料)，y は上，x は試料から IP を見て右．
- `Orientation(toward_source, up, rx, ry, rz)`：はじめの 2 つで結晶の向きを決め，そのあと x，y，z のまわりの回転(度)をこの順にかけます．
- 円筒 IP の座標 (s, v)：IP の中央からの弧長と高さ(mm)．平板は (x, y)(mm)．
- 長さは結晶が Å，検出器が mm．逆格子は 2π を含めません(|G| = 1/d)．
- `res.spots` の列：`h k l`(既約)，`u v`(検出器の上の位置)，`two_theta`，`lam_long`(効いている反射のうち最も長い波長)，`n_list`(効いている高調波の次数)，`n_strong`，`I`，`I_rel`，`x_plane y_plane`(平面展開した画像での位置)，`alpha beta gamma delta`(IPX-Ray3 Laue Alignment と同じ定義の角度)．

## 濃淡に入れたもの，入れていないもの

入れたもの：構造因子(xraylib の f0，f′，f″，等方性の温度因子)，X 線管の連続スペクトル(Kramers)，λ⁴/(2 sin²θ)，非偏光の偏光因子，厚い結晶の吸収(標準では表面はビームに垂直)，高調波の和．特性線は `Source(include_lines=True)` で足せます(高さは目安)．

入れていないもの：Be 窓と空気の吸収，IP の感度の波長依存，IP への斜め入射，斑点の大きさと形，モザイク．このため，濃淡は目安であって定量的な予測ではありません．

## テスト

```bash
git clone https://github.com/RKKY/pybacklaue
cd pybacklaue
pip install ".[test]"
python -m pytest -q tests
```

## 著作者とライセンス

MIT ライセンス．Copyright (c) 2026 Riki Kobayashi(小林理気)，一般社団法人 多重自由度相関研究所(MFCL)．

Ce5Si3 のプリセットの原子座標は Materials Project(mp-570175)のもので，CC BY 4.0 で提供されています．空間群の操作に [spglib](https://spglib.readthedocs.io)，散乱因子と吸収係数に [xraylib](https://github.com/tschoonj/xraylib) を使っています．
