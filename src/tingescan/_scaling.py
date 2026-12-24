"""Location and spread estimates shared by the pipeline and the baseline detector."""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

from tingescan._windows import FLAT_RTOL, ROUNDING_RTOL

MAD_TO_STD = 1.4826  # MAD times this matches the standard deviation for Gaussian data
# ROUNDING_RTOL: spread, relative to the largest value, of a column constant up to rounding
ROUNDING_REACH = 4  # how far, in those levels, a value of such a column may stray
FAR_SHARE = 0.01  # values that far above this share are real variation, not outliers


def location_scale(
    X: NDArray[np.float64], robust: bool = True
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Per-column centre and spread of ``X`` (shape ``(n_rows, n_columns)``).

    With ``robust=True`` the centre is the median and the spread is the scaled
    MAD. Columns with no spread get a spread of 1, so dividing by it is always
    safe.

    A column counts as having no spread when it is constant up to rounding:
    its spread is at most ``ROUNDING_RTOL`` (1e-12, about 4500 times the
    float64 resolution) of the column's largest finite magnitude, and no value
    is further than ``ROUNDING_REACH`` (four) times that from the centre.
    Without this, a column that is constant up to its last bits, such as the
    window statistics of a series with few distinct values, would be divided
    by rounding residue, which turns that residue into deviations of full
    size. The bound on single values keeps a column that is constant except
    for a few real excursions in training measured against its spread: its
    standard deviation shrinks with the number of rows, the excursions do not.
    The level is kept far below realistic noise, because a real spread counted
    as rounding would hide later changes: the window mean of a signal at 1e6
    with noise of 0.01 varies by less than a billionth of its value and is
    still measured against that variation.

    The scaled MAD falls back to the standard deviation of the finite values
    when it is 0, and when more than ``FAR_SHARE`` (1%) of the finite values
    lie more than a billion times it (``1 / FLAT_RTOL``, the level at which
    skew, kurtosis and correlation call a window flat) from the median. Such a
    MAD measures only a bulk a billion times narrower than the column's moves,
    typically rounding residue of a feature that is constant up to rounding
    except where the data move, and the far values are its real variation.
    Fewer far values are taken for outliers (a fill value, a dropout, a
    glitch), and the MAD stays, so that they do not set the spread whatever
    else the column holds. The decision depends only on deviations from the
    median relative to the MAD, so it is the same for the centred and scaled
    output: a second standardisation (the ZScore detector after the pipeline)
    keeps the spread at 1 instead of undoing the choice. Where the standard
    deviation overflows to infinity or underflows to 0, it is taken again
    relative to the largest finite deviation, so that it does only where the
    values do; squares that underflow only in part still leave it inexact.

    The rounding level is relative to the column, while rounding residue grows
    with the input a feature is computed from, so some cases are not caught. A
    feature much smaller than its input whose residue varies, such as the slope
    of a ramp at a large offset, is still divided by that residue, as before,
    and so is any column whose residue exceeds the rounding level. Residue
    whose real moves stay within a billion times it, such as the slope of a
    ramp with small steps, keeps its residue MAD too. Real variation within the
    rounding bounds, such as noise of 0.001 on a value of 1e10, counts as
    rounding. Outliers more than a billion MADs away on more than 1% of the
    rows count as real variation: noise of 1e-6 with 2% of a fill value of
    -9999 falls back to the standard deviation, which the fill values dominate,
    and so does a window statistic over a single such fill value when the
    window spreads it over more than 1% of the rows (training data shorter than
    about 100 windows). Conversely, real variation on at most 1% of the rows
    counts as outliers, and a column whose bulk is rounding residue is then
    divided by that residue, as it was before these levels existed. Slope,
    BandPower and the std, skew and kurtosis of WindowStats avoid this on
    stretches whose values are equal up to rounding, such as a slow sensor read
    at a fixed resolution between rare steps: they give exactly 0 for such a
    window, so the MAD of a feature that is mostly such windows is 0 and the
    standard deviation is used however rare the steps are. A transform that
    leaves residue on these stretches does not, and neither do the std, slope
    and band power of residue that a chain passes on, such as the slope of a
    ramp, whose values spread wider than rounding. Nor does a value recorded
    at float32 precision whose last bit flickers (about 1e-7 of the level,
    real variation in float64): the band power of the flicker, for one, can be
    more than a billion times below that of the real moves, and with those on
    at most 1% of the rows the column is divided by the flicker's MAD.
    """
    centre, spread, _ = location_scale_tolerance(X, robust)
    return centre, spread


def location_scale_tolerance(
    X: NDArray[np.float64], robust: bool = True
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
    """:func:`location_scale` and, per column, the deviation that is only rounding.

    For a column that is constant up to rounding, the tolerance is the larger
    of its rounding level and its largest finite deviation from the centre; for
    every other column it is 0. A deviation within it is rounding residue, and
    a caller standardising new data can set it to 0 so that it does not depend
    on the last bits. Because it covers every finite value of ``X``, a second
    standardisation (the ZScore detector after the pipeline) sees an exactly
    constant column.
    """
    magnitude = np.max(np.abs(X), axis=0, initial=0.0, where=np.isfinite(X))
    if robust:
        centre = np.median(X, axis=0)
        deviation = np.abs(X - centre)
        mad = np.median(deviation, axis=0)
        spread = MAD_TO_STD * mad
        finite = np.isfinite(deviation)
        # a MAD a billion times below how far more than 1% of the values lie measures
        # only a narrow bulk, such as rounding residue between real moves; the limit
        # comes from the unscaled MAD, as a subnormal spread is rounded to its grid
        with np.errstate(over="ignore"):  # an infinite limit: no finite value is that far
            limit = mad * (MAD_TO_STD / FLAT_RTOL)
        farthest = np.max(deviation, axis=0, initial=0.0, where=finite)
        tiny = np.flatnonzero(farthest > limit)  # else no value is that far
        if tiny.size:
            counted = finite[:, tiny]
            far = (counted & (deviation[:, tiny] > limit[tiny])).sum(axis=0)
            fall = tiny[(mad[tiny] <= 0) | (far > FAR_SHARE * counted.sum(axis=0))]
            values = X[:, fall]
            with np.errstate(over="ignore"):  # handled below
                std = values.std(axis=0, where=np.isfinite(values))
            # where the squares overflow or underflow, take it relative to the farthest
            # deviation, so that it does only where the values themselves would
            redo = np.flatnonzero(~(np.isfinite(std) & (std > 0)))
            if redo.size:
                scale = farthest[fall[redo]]  # above the limit, so above 0
                values = (X[:, fall[redo]] - centre[fall[redo]]) / scale
                std[redo] = scale * values.std(axis=0, where=np.isfinite(values))
            spread[fall] = std
    else:
        centre = X.mean(axis=0)
        spread = X.std(axis=0)
    level = ROUNDING_RTOL * magnitude  # NaN and infinities leave the level as it was
    # an overflowed standard deviation (robust=False, a constant near 1e300) may still
    # be rounding; a NaN one (an infinity or NaN in the column) is not, and becomes 1
    small = np.flatnonzero((spread <= level) | np.isposinf(spread))
    constant = np.zeros(spread.shape, dtype=bool)
    tolerance = np.zeros(spread.shape)
    if small.size:
        # the largest deviation decides too, as the range does for flat windows:
        # a standard deviation diluted by many constant rows is not enough
        part = X[:, small]
        reach = np.max(np.abs(part - centre[small]), axis=0, initial=0.0, where=np.isfinite(part))
        ok = reach <= ROUNDING_REACH * level[small]  # a NaN reach is never rounding
        constant[small[ok]] = True
        tolerance[small[ok]] = np.maximum(level[small], reach)[ok]
    return centre, np.where(~constant & (spread > 0), spread, 1.0), tolerance
