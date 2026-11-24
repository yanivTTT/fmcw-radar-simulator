"""FMCW radar simulator: radar model, targets with micro-Doppler, processing chain and GUI."""
from .config import RadarParams
from .simulator import RadarSimulator
from .targets import Target, default_scenario, make_preset

__all__ = ["RadarParams", "RadarSimulator", "Target", "default_scenario", "make_preset"]
