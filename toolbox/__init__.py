# ABOUTME: Package init. The numpy backend is always importable; the full
# ABOUTME: torch/ili-backed API is optional (install the `sbi` extra).

# Lightweight, dependency-free backend (numpy/scipy only). Always available.
from .numpy_backend import (
    TailedUniform as TailedUniformNP,
    IndependentTailedUniform as IndependentTailedUniformNP,
    sobol_unit_cube,
)

# Full torch/ili-backed API. Requires the optional `sbi` extra
# (pip install "tailed-uniform-sbi[sbi]" plus the git-installed ltu-ili /
# symbolic_pofk per the README). Imported lazily so that the numpy backend can
# be used on its own without torch installed.
try:
    from .distributions import TailedUniform, IndependentTailedUniform
    from .evaluators import (
        SBIEvaluator,
        GridEvaluator,
        CircleEvaluator,
        RectGridEvaluator,
        DistanceEvaluator,
    )
    from .priors import get_param_ranges, get_priors
    from .utils import load_posterior
    from .simulators import *  # noqa: F401,F403
    _HAS_SBI = True
except ImportError:
    # torch / ili / sbibm / symbolic_pofk not installed: numpy backend only.
    _HAS_SBI = False
