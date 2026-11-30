"""chaoskit: nonlinear dynamics and chaos-detection toolkit.

Modules: maps, flows, fixedpoints, sections, embed, invariants, predict,
denoise, control, surrogates, analyze (top-level ``analyze`` function);
phaseplane, continuation, delay, heteroclinic, driven (equation-level dynamics tools,
from the SFI course "A Visual Approach to Nonlinear Dynamics");
series, complexity, predictability, feigenbaum, chance (v0.3 "chance or chaos" tools,
from Feldman's SFI course "Dynamical Systems and Chaos").
"""
from . import maps, flows, fixedpoints, sections, embed, invariants, predict, denoise, control, surrogates  # noqa: F401
from . import symbolic, phaseplane, continuation, delay, heteroclinic, driven  # noqa: F401
from . import series, complexity, predictability, feigenbaum, chance  # noqa: F401
from .analyze import analyze, to_jsonable  # noqa: F401
from .chance import chance_or_chaos  # noqa: F401

__version__ = "0.3.0"
__all__ = ["analyze", "to_jsonable", "maps", "flows", "fixedpoints", "sections", "embed",
           "invariants", "predict", "denoise", "control", "surrogates",
           "symbolic", "phaseplane", "continuation", "delay", "heteroclinic", "driven",
           "series", "complexity", "predictability", "feigenbaum", "chance", "chance_or_chaos"]
