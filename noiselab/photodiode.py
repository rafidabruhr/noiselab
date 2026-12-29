"""Configurable PIN photodiode parameter definitions with validation.

This module defines ``PhotodiodeParameters``, a validated data structure that
holds all model inputs required for baseline noise and sensitivity
calculations. Values are expressed in SI units internally. Datasheet
operating conditions are recorded separately as metadata so that parameter
sets measured under different bias voltages or temperatures are not
presented as a matched experimental operating point.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

from .constants import Q, K_B, H, C


@dataclass(frozen=True)
class PhotodiodeParameters:
    """Physical and operating parameters for a PIN photodiode model.

    Attributes
    ----------
    responsivity : float
        Spectral responsivity in A/W. Mutually exclusive with
        quantum_efficiency; exactly one must be provided.
    quantum_efficiency : float | None
        Dimensionless quantum efficiency in [0, 1]. Mutually exclusive
        with responsivity; exactly one must be provided.
    wavelength_m : float | None
        Operating wavelength in metres. Required when
        ``quantum_efficiency`` is provided.
    dark_current_A : float
        Dark current in amperes (>= 0).
    shunt_resistance_Ohm : float
        Effective shunt resistance in ohms (> 0).
    temperature_K : float
        Absolute temperature in kelvin (> 0).
    detector_area_m2 : float
        Active detector area in square metres (> 0).
    equivalent_noise_bandwidth_Hz : float
        Equivalent noise bandwidth in hertz (> 0).
    bias_voltage_V : float | None
        Reverse-bias voltage at which dark current / shunt resistance were
        specified (metadata only).
    source : str | None
        Parameter provenance (e.g. manufacturer datasheet, simulation).
    """

    responsivity: Optional[float] = None
    quantum_efficiency: Optional[float] = None
    wavelength_m: Optional[float] = None
    dark_current_A: float = 0.0
    shunt_resistance_Ohm: float = float("inf")
    temperature_K: float = 300.0
    detector_area_m2: float = 1e-6
    equivalent_noise_bandwidth_Hz: float = 1.0
    bias_voltage_V: Optional[float] = None
    source: Optional[str] = None

    def __post_init__(self) -> None:
        if self.responsivity is not None and self.quantum_efficiency is not None:
            raise ValueError(
                "Provide either responsivity OR quantum_efficiency, not both."
            )
        if self.responsivity is None and self.quantum_efficiency is None:
            raise ValueError(
                "Must provide either responsivity or quantum_efficiency."
            )
        if self.responsivity is not None:
            self._validate_responsivity(self.responsivity)
        if self.quantum_efficiency is not None:
            self._validate_qe(self.quantum_efficiency)
        if self.quantum_efficiency is not None and self.wavelength_m is None:
            raise ValueError(
                "wavelength_m is required when quantum_efficiency is provided."
            )
        if self.dark_current_A < 0:
            raise ValueError("dark_current_A must be >= 0.")
        if self.shunt_resistance_Ohm <= 0:
            raise ValueError("shunt_resistance_Ohm must be > 0.")
        if self.temperature_K <= 0:
            raise ValueError("temperature_K must be > 0.")
        if self.detector_area_m2 <= 0:
            raise ValueError("detector_area_m2 must be > 0.")
        if self.equivalent_noise_bandwidth_Hz <= 0:
            raise ValueError("equivalent_noise_bandwidth_Hz must be > 0.")
        if self.wavelength_m is not None and self.wavelength_m <= 0:
            raise ValueError("wavelength_m must be > 0.")
        if self.bias_voltage_V is not None and not (
            isinstance(self.bias_voltage_V, (int, float))
        ):
            raise ValueError("bias_voltage_V must be numeric or None.")

    @staticmethod
    def _validate_responsivity(value: float) -> None:
        if value <= 0:
            raise ValueError("responsivity must be > 0.")

    @staticmethod
    def _validate_qe(value: float) -> None:
        if not 0 <= value <= 1:
            raise ValueError("quantum_efficiency must be in [0, 1].")

    @property
    def responsivity_A_per_W(self) -> float:
        """Return spectral responsivity in A/W.

        Computed from quantum efficiency and wavelength if only those were
        provided:
            R = eta * q * lambda / (h * c)
        """
        if self.responsivity is not None:
            return self.responsivity
        if self.wavelength_m is None:
            raise ValueError(
                "Cannot compute responsivity: wavelength_m is missing."
            )
        return (
            self.quantum_efficiency
            * Q
            * self.wavelength_m
            / (H * C)
        )

    def area_cm2(self) -> float:
        """Return active detector area converted from m² to cm²."""
        return self.detector_area_m2 * 1e4

    @staticmethod
    def hamamatsu_g12180_010a_reference() -> "PhotodiodeParameters":
        """Return an illustrative Hamamatsu G12180-010A parameter set.

        Returned values are configurable reference inputs only. Dark current is
        specified at V_R = 5 V, while shunt resistance is specified at V_R =
        10 mV; these are NOT matched-condition operating points. Use for
        illustrative comparison only, not as an experimental baseline.
        """
        return PhotodiodeParameters(
            responsivity=1.1,  # A/W typical photosensitivity
            dark_current_A=4e-9,  # 4 nA max at V_R = 5 V
            shunt_resistance_Ohm=125e6,  # 125 MΩ at V_R = 10 mV
            temperature_K=300.0,
            detector_area_m2=(1e-3 / 2) ** 2 * 3.141592653589793,  # 1.0 mm diameter
            equivalent_noise_bandwidth_Hz=1.0,
            bias_voltage_V=None,  # mixed conditions: see docstring
            source="Hamamatsu G12180-010A datasheet (illustrative values)",
        )
