from __future__ import annotations

import numpy as np
import scipy.stats as ss
from numpy.random import Generator
from tjax import NumpyIntegralArray, NumpyRealArray, Shape

from .base import ScipyDiscreteDistribution


class ScipyCategorical(ScipyDiscreteDistribution):
    """A categorical distribution with one-hot observations.

    It is a multinomial distribution with a single trial, so that scipy rather than this module
    computes the mass function, samples, and entropy.
    """

    def __init__(self, probabilities: NumpyRealArray) -> None:
        super().__init__()
        self.shape = probabilities.shape[:-1]
        self.distribution = ss.multinomial(1, probabilities)

    def pmf(self, x: NumpyIntegralArray) -> NumpyRealArray:
        return np.asarray(self.distribution.pmf(x))

    def sample(self, shape: Shape = (), *, rng: Generator | None = None) -> NumpyIntegralArray:
        # rvs takes a NumPy-style size, which includes the batch shape.
        return self.distribution.rvs(size=shape + self.shape, random_state=rng)

    def entropy(self) -> NumpyRealArray:
        return np.asarray(self.distribution.entropy())
