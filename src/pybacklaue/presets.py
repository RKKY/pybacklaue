"""Ready-made crystals. The source of each value is given in ``note``.

よく使う結晶．値の出所は note に書く．
"""
from __future__ import annotations

from .crystal import Crystal


def NaCl() -> Crystal:
    """Rock salt, Fm-3m (No. 225). Na at 4a (0, 0, 0), Cl at 4b (1/2, 1/2, 1/2).

    岩塩．Fm-3m (No. 225)．Na は 4a (0, 0, 0)，Cl は 4b (1/2, 1/2, 1/2)．
    """
    return Crystal.from_spacegroup(
        "NaCl", 225, (5.6402, 5.6402, 5.6402, 90, 90, 90),
        [("Na", 0.0, 0.0, 0.0, 1.0, 0.5),
         ("Cl", 0.5, 0.5, 0.5, 1.0, 0.5)],
        note="a = 5.6402 A (room temperature, standard value). B = 0.5 A^2 is a placeholder")


def Fe() -> Crystal:
    """alpha-Fe (bcc), Im-3m (No. 229). Fe at 2a (0, 0, 0).

    α-Fe (体心立方)．Im-3m (No. 229)．Fe は 2a (0, 0, 0)．
    """
    return Crystal.from_spacegroup(
        "Fe", 229, (2.8665, 2.8665, 2.8665, 90, 90, 90),
        [("Fe", 0.0, 0.0, 0.0, 1.0, 0.5)],
        note="a = 2.8665 A (room temperature, standard value). B = 0.5 A^2 is a placeholder")


def Ce5Si3() -> Crystal:
    """Ce5Si3, Cr5B3 type, I4/mcm (No. 140).

    Lattice: a = 7.89, c = 13.77 A (experimental values).
    Coordinates: Materials Project mp-570175 (DFT-relaxed, converted to the standard setting), CC BY 4.0.
    The DFT lattice (7.85, 13.01 A) is not used because its c is too short.

    Cr5B3 型 I4/mcm (No. 140)．
    格子: a = 7.89, c = 13.77 Å (実験値)．
    座標: Materials Project mp-570175 (DFT 緩和．標準設定に直したもの)，CC BY 4.0．
    DFT の格子 (7.85, 13.01 Å) は c が短いので使わない．
    """
    return Crystal.from_spacegroup(
        "Ce5Si3", 140, (7.89, 7.89, 13.77, 90, 90, 90),
        [("Ce", 0.8180, 0.6820, 0.3472, 1.0, 0.5),  # Ce 16l
         ("Ce", 0.5, 0.5, 0.5, 1.0, 0.5),            # Ce 4c
         ("Si", 0.1118, 0.3882, 0.0, 1.0, 0.5),      # Si 8h
         ("Si", 0.5, 0.5, 0.25, 1.0, 0.5)],          # Si 4a
        note="lattice: experimental (7.89, 13.77 A); coordinates: Materials Project mp-570175 (CC BY 4.0). "
             "B = 0.5 A^2 is a placeholder")


PRESETS = {"NaCl": NaCl, "Fe": Fe, "Ce5Si3": Ce5Si3}
