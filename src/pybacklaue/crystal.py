"""Crystal structure: build all atoms of the unit cell from a space group and the asymmetric unit,
and compute structure factors.

Lengths are in Å; the reciprocal lattice does not include 2π (|G| = 1/d).

結晶構造：空間群＋非対称単位から単位胞の全原子を作り，構造因子を計算する．
長さは Å，逆格子は 2π を含めない (|G| = 1/d)．
"""
from __future__ import annotations

from dataclasses import dataclass, field
from functools import lru_cache

import numpy as np
import spglib
import xraylib

from ._lang import tr

HC_KEV_ANGSTROM = 12.398419843320026  # hc (keV Å)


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
        t = spglib.get_spacegroup_type(hall)
        num, choice = t.number, t.choice
        if num not in table:
            table[num] = hall
            continue
        if choice in ("2", "H"):
            table[num] = hall
    return table


def hall_number_for(spacegroup: int | str, hall: int | None = None) -> int:
    if hall is not None:
        return hall
    if isinstance(spacegroup, str):
        key = spacegroup.replace(" ", "")
        for h in range(1, 531):
            t = spglib.get_spacegroup_type(h)
            if t.international_short.replace(" ", "") == key or t.international_full.replace(" ", "") == key:
                return _default_hall_table()[t.number]
        raise ValueError(tr(f"space-group symbol not found: {spacegroup}", f"空間群記号が見つからない: {spacegroup}"))
    return _default_hall_table()[int(spacegroup)]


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
    def from_spacegroup(cls, name, spacegroup, cell, asym, hall=None, note="", tol=1e-3):
        """Build from a space group (number or Hermann–Mauguin symbol) and the atoms of the asymmetric unit.

        asym: [(element, x, y, z), ...] or [(element, x, y, z, occ, B), ...] or a list of Atom
        hall: Hall number, to choose a non-standard setting (origin choice etc.). Default: the standard setting.

        空間群 (番号か H-M 記号) と非対称単位の原子から作る．
        asym: [(元素, x, y, z), ...] か [(元素, x, y, z, occ, B), ...] か Atom のリスト
        hall: 設定 (原点選択など) を変えたいときの Hall 番号．既定は標準設定．
        """
        hall_no = hall_number_for(spacegroup, hall)
        sym = spglib.get_symmetry_from_database(hall_no)
        rots, trans = sym["rotations"], sym["translations"]
        asym_atoms = [a if isinstance(a, Atom) else Atom(a[0], tuple(a[1:4]), *a[4:]) for a in asym]
        full: list[Atom] = []
        for at in asym_atoms:
            pos = (np.einsum("nij,j->ni", rots, np.asarray(at.xyz, float)) + trans) % 1.0
            uniq: list[np.ndarray] = []
            for p in pos:
                if not any(np.all(np.abs(((p - q) + 0.5) % 1.0 - 0.5) < tol) for q in uniq):
                    uniq.append(p)
            full += [Atom(at.element, tuple(p), at.occ, at.B) for p in uniq]
        t = spglib.get_spacegroup_type(hall_no)
        sg = f"{t.international_short} (No. {t.number}, Hall {hall_no})"
        return cls(name, tuple(cell), full, sg, note, asym_atoms)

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
        cx = c * np.cos(be)
        cy = c * (np.cos(al) - np.cos(be) * np.cos(ga)) / np.sin(ga)
        cz = np.sqrt(c**2 - cx**2 - cy**2)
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
        return "".join(f"{el}{n:g}" for el, n in cnt.items())

    @property
    def density(self) -> float:
        """Density (g/cm³). / 密度 (g/cm³)．"""
        mass = sum(xraylib.AtomicWeight(at.Z) * at.occ for at in self.atoms)  # g/mol
        return mass / 6.02214076e23 / (self.volume * 1e-24)

    def mu_linear(self, lam: np.ndarray) -> np.ndarray:
        """Linear absorption coefficient (1/cm): total cross section of xraylib (cm²/g) × density.
        線吸収係数 (1/cm)．xraylib の全断面積 (cm²/g) × 密度．"""
        lam = np.atleast_1d(lam)
        E = HC_KEV_ANGSTROM / lam
        rho = self.density
        return np.array([xraylib.CS_Total_CP(self.formula, float(e)) * rho for e in E])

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
