"""Crystal structure: build all atoms of the unit cell from a space group and the asymmetric unit,
and compute structure factors.

Lengths are in Å; the reciprocal lattice does not include 2π (|G| = 1/d).

結晶構造：空間群＋非対称単位から単位胞の全原子を作り，構造因子を計算する．
長さは Å，逆格子は 2π を含めない (|G| = 1/d)．
"""
from __future__ import annotations

import warnings
from dataclasses import dataclass, field
from functools import lru_cache

import numpy as np
import spglib
import xraylib

from ._lang import tr

HC_KEV_ANGSTROM = 12.398419843320026  # hc (keV Å)


def _field(obj, key):
    """Read a field of a spglib result, which is an object in new versions and a dict in old ones."""
    try:
        return getattr(obj, key)
    except AttributeError:
        return obj[key]


@lru_cache(maxsize=None)
def _sg_type(hall: int):
    """(number, choice, short symbol, full symbol) of a Hall number."""
    t = spglib.get_spacegroup_type(hall)
    return (int(_field(t, "number")), str(_field(t, "choice")), str(_field(t, "international_short")),
            str(_field(t, "international_full")))


def _norm_symbol(s: str) -> str:
    """'P 6_3/m m c' and 'P63/mmc' compare equal. / 空白と下線を除いて比べる．"""
    return s.replace(" ", "").replace("_", "")


@lru_cache(maxsize=1)
def _default_hall_table() -> dict[int, int]:
    """Space-group number → default Hall number.

    Groups with two origin choices use origin choice 2 (centre of symmetry at the origin); rhombohedral
    groups use hexagonal axes. This follows the standard settings of the International Tables.

    空間群番号 → 既定の Hall 番号．
    原点選択が 2 つある群は origin choice 2 (対称心が原点)，菱面体の群は六方軸を選ぶ．
    International Tables の標準設定に合わせるため．
    """
    table: dict[int, int] = {}
    for hall in range(1, 531):
        num, choice, _, _ = _sg_type(hall)
        if num not in table:
            table[num] = hall
            continue
        if choice in ("2", "H"):
            table[num] = hall
    return table


def hall_number_for(spacegroup: int | str, hall: int | None = None) -> int:
    """Hall number for a space-group number or Hermann–Mauguin symbol.

    A number, or a symbol shared by several settings (e.g. "Fd-3m", "R-3c", "P2_1/c"), gives the standard
    setting (origin choice 2, hexagonal axes, unique axis b). A symbol that belongs only to a non-standard
    setting (e.g. "Pbnm", "P 1 1 2/m") gives that setting. Spaces and underscores are ignored ("P63/mmc").

    空間群の番号か H-M 記号から Hall 番号を返す．番号，または複数の設定に共通の記号は標準設定
    (origin choice 2，六方軸，b 軸ユニーク) になる．標準でない設定だけの記号 ("Pbnm" など) はその設定になる．
    """
    if hall is not None:
        return int(hall)
    table = _default_hall_table()
    if isinstance(spacegroup, str) and not spacegroup.strip().isdigit():
        key = _norm_symbol(spacegroup)
        found = [h for h in range(1, 531) if key in (_norm_symbol(_sg_type(h)[2]), _norm_symbol(_sg_type(h)[3]))]
        if not found:
            raise ValueError(tr(f"space-group symbol not found: {spacegroup}. Use the symbols of spglib (e.g. 'P2_1/c', "
                                "'Cmce', or the full symbol 'P 1 2_1/n 1'), the number, or hall=",
                                f"空間群記号が見つからない: {spacegroup}．spglib の記号 ('P2_1/c'，'Cmce'，完全な記号 "
                                "'P 1 2_1/n 1' など) か番号か hall= で指定する"))
        for h in found:  # the symbol is shared with the standard setting → use the standard setting
            if table[_sg_type(h)[0]] == h:
                return h
        for h in found:  # non-standard axes with two origin choices → origin choice 2
            if _sg_type(h)[1].startswith("2"):
                return h
        return found[0]
    num = int(spacegroup)
    if num not in table:
        raise ValueError(tr(f"space-group number must be 1 to 230: {spacegroup}", f"空間群番号は 1 から 230: {spacegroup}"))
    return table[num]


@dataclass
class Atom:
    """An atom: element symbol, fractional coordinates, occupancy, isotropic displacement parameter B (Å²).
    原子．元素記号，分率座標，占有率，等方性温度因子 B (Å²)．"""

    element: str
    xyz: tuple[float, float, float]
    occ: float = 1.0
    B: float = 0.5

    @property
    def Z(self) -> int:
        return xraylib.SymbolToAtomicNumber(self.element)


@dataclass
class Crystal:
    """A crystal. `atoms` holds all atoms of the unit cell (after applying the symmetry operations);
    `cell` is (a, b, c in Å, α, β, γ in degrees).

    結晶．`atoms` は単位胞の全原子 (展開後)．`cell` は (a, b, c (Å), α, β, γ (度))．
    """

    name: str
    cell: tuple[float, float, float, float, float, float]  # a b c (Å) α β γ (deg)
    atoms: list[Atom]
    spacegroup: str = ""
    note: str = ""
    asym: list[Atom] = field(default_factory=list)

    # ---- constructors ----
    @classmethod
    def from_spacegroup(cls, name, spacegroup, cell, asym, hall=None, note="", tol=0.05):
        """Build from a space group (number or Hermann–Mauguin symbol) and the atoms of the asymmetric unit.

        asym: [(element, x, y, z), ...] or [(element, x, y, z, occ, B), ...] or a list of Atom
        hall: Hall number, to choose a non-standard setting (origin choice etc.). Default: the standard setting.
        tol: images of an atom closer than this (Å) are one atom, placed at their mean. This restores special
             positions given with few decimals, e.g. (0.333, 0.667, 0.25). A warning is given when a partly
             occupied atom (occ <= 0.5, possibly a split site) is moved by more than 0.005 Å, and when images
             of an atom with occ > 0.5 remain closer than 0.5 Å (a special position given too coarsely: give
             more decimals or raise tol).

        空間群 (番号か H-M 記号) と非対称単位の原子から作る．
        asym: [(元素, x, y, z), ...] か [(元素, x, y, z, occ, B), ...] か Atom のリスト
        hall: 設定 (原点選択など) を変えたいときの Hall 番号．既定は標準設定．
        tol: 対称操作で移した位置がこの距離 (Å) より近ければ同じ原子とみなし，平均の位置に置く．
             (0.333, 0.667, 0.25) のように桁の少ない特殊位置を正しく扱うため．占有率が 0.5 以下の原子 (分裂サイトかも
             しれない) を 0.005 Å より大きく動かしたとき，および占有率が 0.5 を超える原子の像が 0.5 Å より
             近いまま残ったとき (特殊位置の桁が足りない) は警告を出す．
        """
        hall_no = hall_number_for(spacegroup, hall)
        sym = spglib.get_symmetry_from_database(hall_no)
        rots, trans = np.asarray(_field(sym, "rotations")), np.asarray(_field(sym, "translations"))
        asym_atoms = [a if isinstance(a, Atom) else Atom(a[0], tuple(a[1:4]), *a[4:]) for a in asym]
        if not asym_atoms:
            raise ValueError(tr("no atoms were given", "原子が 1 つも無い"))
        num, _, short, _ = _sg_type(hall_no)
        self = cls(name, tuple(float(v) for v in cell), [], f"{short} (No. {num}, Hall {hall_no})", note, asym_atoms)
        A = self.A  # also checks the cell
        def merge(pos, tol_):
            groups: list[list[np.ndarray]] = []  # each group: images of one atom, as displacements from the first
            firsts: list[np.ndarray] = []
            for p in pos:
                for q, g in zip(firsts, groups):
                    dfrac = ((p - q) + 0.5) % 1.0 - 0.5
                    if np.linalg.norm(A @ dfrac) <= tol_:
                        g.append(dfrac)
                        break
                else:
                    firsts.append(p)
                    groups.append([np.zeros(3)])
            return firsts, groups

        full: list[Atom] = []
        for at in asym_atoms:
            pos = (np.einsum("nij,j->ni", rots, np.asarray(at.xyz, float)) + trans) % 1.0
            firsts, groups = merge(pos, tol)
            if len({len(g) for g in groups}) > 1:
                # unequal groups: the atom is about tol away from a symmetry element, so the merge is ambiguous
                firsts, groups = merge(pos, 1e-3)
            means = [np.mean(g, axis=0) for g in groups]
            shift = max(float(np.linalg.norm(A @ (d - m))) for g, m in zip(groups, means) for d in g)
            where = f"{at.element} ({at.xyz[0]:g}, {at.xyz[1]:g}, {at.xyz[2]:g})"
            if shift > 0.005 and at.occ <= 0.5:
                warnings.warn(tr(f"{where}: treated as a special position; the atoms were moved by {shift:.3f} Å onto it. "
                                 "If it is a general position close to a symmetry element, pass a smaller tol",
                                 f"{where}: 特殊位置とみなし，原子を {shift:.3f} Å 動かして特殊位置に置いた．"
                                 "対称要素に近い一般位置なら，小さい tol を渡す"), stacklevel=2)
            new = [(q + m) % 1.0 for q, m in zip(firsts, means)]
            if len(new) > 1 and at.occ > 0.5:
                P = np.array(new)
                dd = ((P[:, None, :] - P[None, :, :]) + 0.5) % 1.0 - 0.5
                dist = np.linalg.norm(dd @ A.T, axis=2) + 10 * np.eye(len(P))
                if dist.min() < 0.5:
                    warnings.warn(tr(f"{where}: its symmetry images are only {dist.min():.3f} Å apart. If this is a special "
                                     "position, give the coordinates with more decimals or pass a larger tol; "
                                     "otherwise the cell contains too many atoms",
                                     f"{where}: 対称操作で移した原子どうしが {dist.min():.3f} Å しか離れていない．特殊位置なら"
                                     "座標の桁を増やすか大きい tol を渡す．このままでは単位胞の原子が多すぎる"), stacklevel=2)
            full += [Atom(at.element, tuple(float(v) for v in p), at.occ, at.B) for p in new]
        self.atoms = full
        return self

    @classmethod
    def from_cif(cls, path, name=None, B=0.5):
        """Build from a CIF file (uses pymatgen; the cell is taken as written in the CIF).
        CIF から作る (pymatgen を使う．単位胞の取り方は CIF のまま)．"""
        from pymatgen.io.cif import CifParser

        s = CifParser(str(path)).parse_structures(primitive=False)[0]
        L = s.lattice
        atoms = []
        for site in s:
            for el, occ in site.species.items():
                atoms.append(Atom(el.symbol, tuple(site.frac_coords % 1.0), float(occ), B))
        return cls(name or s.composition.reduced_formula, (L.a, L.b, L.c, L.alpha, L.beta, L.gamma), atoms,
                   note=f"CIF: {path}")

    # ---- lattice ----
    @property
    def A(self) -> np.ndarray:
        """Matrix whose columns are the direct-lattice vectors (crystal Cartesian axes: a ∥ x, b in the xy plane).
        実格子ベクトルを列に持つ行列 (結晶直交座標系．a ∥ x，b は xy 面内)．"""
        a, b, c, al, be, ga = self.cell
        al, be, ga = np.radians([al, be, ga])
        ax = np.array([a, 0, 0])
        bx = np.array([b * np.cos(ga), b * np.sin(ga), 0])
        if min(a, b, c) <= 0 or not (0 < min(al, be, ga) and max(al, be, ga) < np.pi):
            raise ValueError(tr(f"impossible cell: {self.cell}", f"成り立たない格子: {self.cell}"))
        cx = c * np.cos(be)
        cy = c * (np.cos(al) - np.cos(be) * np.cos(ga)) / np.sin(ga)
        cz2 = c**2 - cx**2 - cy**2
        if cz2 <= 1e-12 * c**2:
            raise ValueError(tr(f"impossible cell angles: {self.cell}", f"成り立たない格子角: {self.cell}"))
        cz = np.sqrt(cz2)
        return np.column_stack([ax, bx, np.array([cx, cy, cz])])

    @property
    def B(self) -> np.ndarray:
        """Matrix whose columns are the reciprocal-lattice vectors (without 2π). G = B @ hkl.
        逆格子ベクトルを列に持つ行列 (2π なし)．G = B @ hkl．"""
        return np.linalg.inv(self.A).T

    @property
    def volume(self) -> float:
        return float(abs(np.linalg.det(self.A)))

    @property
    def formula(self) -> str:
        from collections import Counter

        cnt = Counter()
        for at in self.atoms:
            cnt[at.element] += at.occ
        return "".join(f"{el}{n:g}" for el, n in cnt.items() if n > 0)

    @property
    def density(self) -> float:
        """Density (g/cm³). / 密度 (g/cm³)．"""
        mass = sum(xraylib.AtomicWeight(at.Z) * at.occ for at in self.atoms)  # g/mol
        return mass / 6.02214076e23 / (self.volume * 1e-24)

    def mu_linear(self, lam: np.ndarray) -> np.ndarray:
        """Linear absorption coefficient (1/cm): total cross sections of xraylib (cm²/g) weighted by mass, × density.
        線吸収係数 (1/cm)．xraylib の全断面積 (cm²/g) の質量加重和 × 密度．"""
        from collections import Counter

        lam = np.atleast_1d(lam)
        E = HC_KEV_ANGSTROM / lam
        mass = Counter()  # g/mol per unit cell, by element
        for at in self.atoms:
            mass[at.Z] += xraylib.AtomicWeight(at.Z) * at.occ
        total = sum(mass.values())
        if total <= 0:
            raise ValueError(tr("the crystal has no atoms", "結晶に原子が無い"))
        mu_rho = sum(m / total * np.array([xraylib.CS_Total(Z, float(e)) for e in E]) for Z, m in mass.items() if m > 0)
        return mu_rho * self.density

    # ---- structure factor ----
    def structure_factor(self, hkl: np.ndarray, lam: np.ndarray, anomalous: bool = True) -> np.ndarray:
        """F(hkl, λ). hkl: (N,3), lam: (N,) Å. f = f0(s) + f'(E) + i f''(E), with the factor exp(-B s²).
        F(hkl, λ)．hkl: (N,3)，lam: (N,) Å．f = f0(s) + f'(E) + i f''(E)，温度因子 exp(-B s²)．"""
        hkl = np.atleast_2d(hkl).astype(float)
        lam = np.broadcast_to(np.asarray(lam, float), (len(hkl),))
        G = hkl @ self.B.T
        s = np.linalg.norm(G, axis=1) / 2.0  # sinθ/λ
        E = HC_KEV_ANGSTROM / lam
        F = np.zeros(len(hkl), complex)
        cache: dict[int, np.ndarray] = {}
        for at in self.atoms:
            Z = at.Z
            if Z not in cache:
                f0 = np.array([xraylib.FF_Rayl(Z, float(q)) for q in s])
                if anomalous:
                    # xraylib returns a negative Fii (f = f0 + f' - i·Fii gives f'' > 0)
                    fp = np.array([xraylib.Fi(Z, float(e)) for e in E])
                    fpp = np.array([xraylib.Fii(Z, float(e)) for e in E])
                    cache[Z] = f0 + fp - 1j * fpp
                else:
                    cache[Z] = f0.astype(complex)
            phase = np.exp(2j * np.pi * hkl @ np.asarray(at.xyz))
            F += at.occ * cache[Z] * np.exp(-at.B * s**2) * phase
        return F

    def summary(self) -> str:
        """Text summary: lattice, volume, density, atoms in the cell. / 格子，体積，密度，単位胞の原子の要約．"""
        a, b, c, al, be, ga = self.cell
        lines = [f"{self.name}  {self.spacegroup}",
                 f"  a={a:.4f} b={b:.4f} c={c:.4f} Å  α={al:g} β={be:g} γ={ga:g}°  V={self.volume:.2f} Å³  ρ={self.density:.3f} g/cm³",
                 tr(f"  {len(self.atoms)} atoms in the unit cell ({self.formula})",
                    f"  単位胞の原子 {len(self.atoms)} 個 ({self.formula})")]
        if self.note:
            lines.append(tr(f"  source: {self.note}", f"  出典: {self.note}"))
        return "\n".join(lines)
