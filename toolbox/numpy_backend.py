# ABOUTME: Pure numpy/scipy backend for tailed-uniform sampling (no torch/ili).
# ABOUTME: Mirrors toolbox.distributions.TailedUniform so lightweight scripts can
# ABOUTME: draw tailed-uniform / Sobol samples without the full SBI dependency stack.

import math

import numpy as np
from scipy.special import erf, erfinv
from scipy.stats import qmc

__all__ = [
    "TailedUniform",
    "IndependentTailedUniform",
    "sobol_unit_cube",
]

SQRT2 = math.sqrt(2.0)
SQRT2PI = math.sqrt(2.0 * math.pi)


def sobol_unit_cube(n_samples, dim, *, seed=None, scramble=True):
    """Draw ``n_samples`` points from a ``dim``-D Sobol sequence in ``[0, 1]^dim``.

    Uses ``random_base2`` when ``n_samples`` is a power of two (Sobol's balance
    property holds exactly there), otherwise falls back to ``random``.
    """
    engine = qmc.Sobol(d=dim, scramble=scramble, seed=seed)
    log2_n = math.log2(n_samples) if n_samples > 0 else -1.0
    if n_samples > 0 and log2_n == int(log2_n):
        return engine.random_base2(m=int(log2_n))
    return engine.random(n=n_samples)


class TailedUniform:
    """Uniform on ``[a, b]`` with half-normal tails of width ``sigma`` outside.

    This is a dependency-free (numpy/scipy) re-implementation of
    :class:`toolbox.distributions.TailedUniform`, which is built on
    ``torch.distributions``. The maths is identical: a piecewise density that is
    flat on ``[a, b]`` and decays as a half-normal beyond either bound, with the
    total mass normalised by ``Z = sqrt(2*pi)*sigma + (b - a)``.

    ``a``, ``b`` and ``sigma`` are broadcast to a common 1-D shape ``(d,)`` (the
    parameter dimension). All methods are vectorised: pass ``u``/``x`` arrays
    whose trailing axis has length ``d`` (e.g. shape ``(n, d)``).
    """

    def __init__(self, a, b, sigma):
        a = np.atleast_1d(np.asarray(a, dtype=float))
        b = np.atleast_1d(np.asarray(b, dtype=float))
        sigma = np.atleast_1d(np.asarray(sigma, dtype=float))
        self.a, self.b, self.sigma = np.broadcast_arrays(a, b, sigma)

        if np.any(self.a >= self.b):
            raise ValueError("`a` must be less than `b`.")
        if np.any(self.sigma <= 0):
            raise ValueError("`sigma` must be positive.")

        # Z normalises uniform core + both half-normal tails to unit mass.
        self.Z = SQRT2PI * self.sigma + (self.b - self.a)
        self.A = SQRT2PI * self.sigma / self.Z  # combined mass in the two tails
        self.B = (self.b - self.a) / self.Z      # mass in the uniform core

    @property
    def dim(self):
        return self.a.shape[-1]

    def cdf(self, x):
        x = np.asarray(x, dtype=float)
        a, b, sigma, A, B = self.a, self.b, self.sigma, self.A, self.B

        def Phi(z):  # standard normal CDF
            return 0.5 * (1.0 + erf(z / SQRT2))

        left = A * Phi((x - a) / sigma)
        center = 0.5 * A + B * (x - a) / (b - a)
        right = B + A * Phi((x - b) / sigma)
        return np.where(x <= a, left, np.where(x >= b, right, center))

    def icdf(self, u):
        """Inverse CDF: map uniforms ``u in [0, 1]^d`` to tailed-uniform draws.

        This is the transform used to turn a low-discrepancy (Sobol/LHS) unit
        cube into tailed-uniform samples.
        """
        u = np.asarray(u, dtype=float)
        a, b, sigma, A, B = self.a, self.b, self.sigma, self.A, self.B

        def inv_Phi(p):  # inverse standard normal CDF, clamped off the edges
            p = np.clip(p, 1e-9, 1.0 - 1e-9)
            return SQRT2 * erfinv(2.0 * p - 1.0)

        thresh_left = 0.5 * A
        thresh_right = 1.0 - 0.5 * A

        left_tail = a + sigma * inv_Phi(u / A)
        right_tail = b + sigma * inv_Phi((u - B) / A)
        middle = a + ((u - thresh_left) / B) * (b - a)
        return np.where(u < thresh_left, left_tail,
                        np.where(u > thresh_right, right_tail, middle))

    def log_prob(self, x):
        """Per-dimension log density, returned with the same shape as ``x``."""
        x = np.asarray(x, dtype=float)
        a, b, sigma, A, B = self.a, self.b, self.sigma, self.A, self.B

        log_uniform = np.log(B) - np.log(b - a)

        def halfnormal_logprob(z):  # log density of HalfNormal(sigma) at z >= 0
            return 0.5 * math.log(2.0 / math.pi) - np.log(sigma) - 0.5 * (z / sigma) ** 2

        log_tail_left = halfnormal_logprob(np.abs(a - x)) + np.log(A) - math.log(2.0)
        log_tail_right = halfnormal_logprob(np.abs(x - b)) + np.log(A) - math.log(2.0)
        return np.where(x <= a, log_tail_left,
                        np.where(x >= b, log_tail_right,
                                 np.broadcast_to(log_uniform, np.shape(x))))

    def mean(self):
        return 0.5 * (self.a + self.b)

    def sample(self, n_samples, rng=None):
        """Draw ``n_samples`` i.i.d. tailed-uniform samples, shape ``(n_samples, d)``."""
        rng = np.random.default_rng(rng)
        u = rng.random((n_samples, self.dim))
        return self.icdf(u)

    def sample_lhs(self, n_samples, seed=42):
        """Draw via Latin Hypercube sampling pushed through :meth:`icdf`."""
        sampler = qmc.LatinHypercube(d=self.dim, seed=seed)
        return self.icdf(sampler.random(n_samples))

    def sample_sobol(self, n_samples, *, seed=None, scramble=True):
        """Draw via a Sobol low-discrepancy sequence pushed through :meth:`icdf`."""
        u = sobol_unit_cube(n_samples, self.dim, seed=seed, scramble=scramble)
        return self.icdf(u)


class IndependentTailedUniform(TailedUniform):
    """Independent product of per-dimension :class:`TailedUniform` distributions.

    Numpy analogue of :class:`toolbox.distributions.IndependentTailedUniform`
    (which wraps ltu-ili's ``CustomIndependent``). The only behavioural change
    versus the base class is that :meth:`log_prob` sums over the parameter
    dimension to give a single joint log density per sample.
    """

    def log_prob(self, x):
        return super().log_prob(x).sum(axis=-1)
