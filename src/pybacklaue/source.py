"""Spectrum of an X-ray tube (white X-rays).

Continuous part: Kramers' law per unit wavelength, i(λ) ∝ Z (λ/λ_min − 1)/λ².
Characteristic lines are added as Gaussians of width `line_width` (Å) only when the tube voltage exceeds
the excitation energy. Their height relative to the continuum, `line_weight`, is a rough guide that
should be calibrated against measurements (not verified).

X 線管のスペクトル (白色 X 線)．
連続部分は Kramers 則 (単位波長あたり) i(λ) ∝ Z (λ/λ_min − 1)/λ²．
特性線は管電圧が励起エネルギーを超えたときだけ，幅 `line_width` (Å) のガウスで足す．
特性線の連続部分に対する強さ `line_weight` は目安で，実測で決める値 (未検証)．
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ._lang import tr
from .crystal import HC_KEV_ANGSTROM

# Characteristic lines (wavelength Å, relative intensity, excitation energy keV).
# Wavelengths are standard values; relative intensities are rough guides.
LINES = {
    "Cu": {"Z": 29, "lines": [("Kα1", 1.54056, 1.0, 8.979), ("Kα2", 1.54439, 0.5, 8.979), ("Kβ", 1.39222, 0.2, 8.979)]},
    "Mo": {"Z": 42, "lines": [("Kα1", 0.70930, 1.0, 20.000), ("Kα2", 0.71359, 0.5, 20.000), ("Kβ", 0.63229, 0.2, 20.000)]},
    "Ag": {"Z": 47, "lines": [("Kα1", 0.55941, 1.0, 25.514), ("Kα2", 0.56380, 0.5, 25.514), ("Kβ", 0.49707, 0.2, 25.514)]},
    "W": {"Z": 74, "lines": [("Lα1", 1.47642, 1.0, 10.207), ("Lβ1", 1.28181, 0.6, 11.544), ("Lβ2", 1.24460, 0.2, 10.207),
                             ("Lγ1", 1.09855, 0.1, 11.544), ("Kα1", 0.20901, 1.0, 69.525)]},
}


@dataclass
class Source:
    """X-ray tube.

    target: anode element, one of "Cu", "Mo", "Ag", "W"
    kV: tube voltage (kV). It fixes the short-wavelength limit λ_min = 12.398/kV (Å)
    lam_max: long-wavelength cut-off (Å)
    include_lines: add the characteristic lines to the continuum
    line_weight: height of the lines relative to the maximum of the continuum (rough guide)
    line_width: width of the lines (Å, standard deviation)
    mA: tube current. It only scales all intensities; ratios between spots do not change

    X 線管．target: ターゲットの元素．kV: 管電圧 (短波長端 λ_min = 12.398/kV を決める)．
    lam_max: 長波長側の打ち切り (Å)．include_lines: 特性線を足すか．line_weight: 特性線の高さ (連続部分の最大値に対する比，目安)．
    line_width: 特性線の幅 (Å，標準偏差)．mA: 管電流 (強度全体に比例でかかるだけ)．
    """

    target: str = "W"
    kV: float = 25.0
    lam_max: float = 2.5
    include_lines: bool = False
    line_weight: float = 5.0
    line_width: float = 0.002
    mA: float = 15.0

    def __post_init__(self):
        if self.target not in LINES:
            raise ValueError(tr(f"target must be one of {list(LINES)}", f"ターゲットは {list(LINES)} から選ぶ"))
        if not self.kV > 0:
            raise ValueError(tr(f"kV must be positive: {self.kV}", f"kV は正の値: {self.kV}"))

    @property
    def Z(self) -> int:
        return LINES[self.target]["Z"]

    @property
    def lam_min(self) -> float:
        """Short-wavelength limit of Duane and Hunt (Å). / Duane–Hunt の短波長端 (Å)．"""
        return HC_KEV_ANGSTROM / self.kV

    def intensity(self, lam) -> np.ndarray:
        """Relative intensity per unit wavelength (arbitrary units). / 単位波長あたりの相対強度 (任意単位)．"""
        lam = np.asarray(lam, float)
        lm = self.lam_min
        cont = np.where((lam > lm) & (lam <= self.lam_max), self.Z * (lam / lm - 1.0) / lam**2, 0.0)
        if self.include_lines:
            peak = self.Z * 0.25 / lm**2  # use the Kramers maximum (at λ = 2λ_min) as the yardstick
            for _, l0, w, Eexc in LINES[self.target]["lines"]:
                if self.kV > Eexc:
                    cont = cont + self.line_weight * peak * w * np.exp(-0.5 * ((lam - l0) / self.line_width) ** 2)
        return cont * self.mA

    def __str__(self):
        s = (f"{self.target} {tr('tube', '管')} {self.kV:g} kV {self.mA:g} mA "
             f"(λ_min = {self.lam_min:.3f} Å, λ_max = {self.lam_max:g} Å)")
        if self.include_lines:
            exc = [n for n, _, _, E in LINES[self.target]["lines"] if self.kV > E]
            s += tr(f", lines {', '.join(exc) or 'none'}", f"，特性線 {', '.join(exc) or 'なし'}")
        return s
