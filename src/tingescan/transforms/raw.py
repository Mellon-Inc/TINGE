from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

from tingescan.base import Transform


class Raw(Transform):
    """The input series, unchanged.

    The baseline to compare other transforms against, and a way to keep the
    raw values next to transformed ones in the same pipeline.
    """

    def _transform(self, X: NDArray[np.float64]) -> NDArray[np.float64]:
        return X
