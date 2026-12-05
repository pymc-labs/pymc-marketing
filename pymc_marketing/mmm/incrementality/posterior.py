#   Copyright 2022 - 2026 The PyMC Labs Developers
#
#   Licensed under the Apache License, Version 2.0 (the "License");
#   you may not use this file except in compliance with the License.
#   You may obtain a copy of the License at
#
#       http://www.apache.org/licenses/LICENSE-2.0
#
#   Unless required by applicable law or agreed to in writing, software
#   distributed under the License is distributed on an "AS IS" BASIS,
#   WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
#   See the License for the specific language governing permissions and
#   limitations under the License.
"""Draws and label order: subsample, reorder, restrict to a transformation."""

from __future__ import annotations

import logging
import warnings
from collections.abc import Iterator
from contextlib import contextmanager
from typing import TYPE_CHECKING

import numpy as np
import xarray as xr

from pymc_marketing.mmm.incrementality.fitted import FittedState
from pymc_marketing.names.mmm import Dim, Var
from pymc_marketing.pytensor_utils import (
    reorder_to_model_coords,
    transpose_to_model_dims,
)

if TYPE_CHECKING:
    from numpy.random import Generator, RandomState

    from pymc_marketing.mmm.components.adstock import AdstockTransformation
    from pymc_marketing.mmm.components.saturation import SaturationTransformation


class _DropSamplingLine(logging.Filter):
    """Drop pymc's ``Sampling: [...]`` record and keep every other one."""

    def filter(self, record: logging.LogRecord) -> bool:
        return not record.getMessage().startswith("Sampling:")


@contextmanager
def _quiet_posterior_predictive_log() -> Iterator[None]:
    """Hold back pymc's ``Sampling: [...]`` line around an internal call.

    :meth:`~pymc_marketing.mmm.components.base.Transformation.sample_curve`
    goes through ``pm.sample_posterior_predictive``, which logs the variables it
    samples at ``INFO``.  Inside a method that never asked to sample, the line
    reads as if it had.  Only that record is dropped, and the logger's level is
    left alone, so any other message still gets through.

    Yields
    ------
    None
    """
    logger = logging.getLogger("pymc.sampling.forward")
    dropper = _DropSamplingLine()
    logger.addFilter(dropper)
    try:
        yield
    finally:
        logger.removeFilter(dropper)


def _transformation_parameters(
    posterior: xr.Dataset,
    transformation: AdstockTransformation | SaturationTransformation,
) -> xr.Dataset:
    """Keep a posterior's draws, and only the variables a transformation reads.

    ``sample_curve`` and a graph evaluation turn every variable they are given
    into per-draw dictionaries, and a kernel is ``l_max`` long, so handing them
    ``channel_contribution``, ``mu`` and the rest is memory spent for nothing.
    The variables of the transformation's own priors are kept, the
    hyperparameters of a hierarchical one among them.  A transformation with
    fixed parameters has no variable in the posterior, so it keeps the smallest
    one there is, which is where its draws come from.

    Parameters
    ----------
    posterior : xr.Dataset
        The draws the transformation is evaluated at.
    transformation : AdstockTransformation or SaturationTransformation
        The transformation whose variables to keep.

    Returns
    -------
    xr.Dataset
        *posterior* without the variables the transformation does not read.
    """
    roots = tuple(transformation.variable_mapping.values())
    # A prior with parameters that are priors names them ``<name>_<parameter>``.
    needed = {
        name
        for name in posterior.data_vars
        if any(name == root or str(name).startswith(f"{root}_") for root in roots)
    }
    if not needed:
        # pymc takes the number of draws from a variable, so a transformation
        # with fixed parameters keeps the smallest one the posterior has.
        needed = {min(posterior.data_vars, key=lambda name: posterior[name].size)}
    return posterior.drop_vars(
        [name for name in posterior.data_vars if name not in needed]
    )


# Differs from subsample_draws, which the MMM curve methods still use; moving
# them to this scheme would leave one subsampler (#3305).
def subsample_draws_per_chain(
    dataset: xr.Dataset,
    *,
    num_samples: int | None,
    random_state: RandomState | Generator | None = None,
) -> xr.Dataset:
    """Subsample draws from a Dataset with chain and draw dimensions.

    Keeps the same randomly chosen draw positions in every chain, so the
    subsample is a block of *dataset* under its own ``chain`` and ``draw``
    labels: a result computed from it lines up with *dataset* by label.

    The :class:`Incrementality` methods subsample the posterior with it.
    Called on the model's posterior with the ``num_samples`` and integer
    ``random_state`` passed to one of those methods, it returns the draws that
    method computes from, so other readouts computed on it pair with that
    method's result by ``chain`` and ``draw``.  A ``Generator`` advances each
    time it draws, so pass the same integer seed to both calls rather than one
    shared generator.

    Parameters
    ----------
    dataset : xr.Dataset
        Dataset with ``chain`` and ``draw`` dimensions, such as
        ``mmm.idata.posterior.dataset``.
    num_samples : int or None
        Total number of draws to keep, rounded up to a multiple of the number
        of chains.  If ``None``, or if that leaves no draw out, returns
        *dataset* unchanged.
    random_state : RandomState, Generator, or None, optional
        Seed or random state for reproducibility.

    Returns
    -------
    xr.Dataset
        *dataset* unchanged when nothing is subsampled (see *num_samples*).
        Otherwise *dataset* at ``ceil(num_samples / n_chains)`` draws per
        chain, in their original order, with every chain kept.  A ``chain``
        or ``draw`` dimension without coordinates gets its positions as
        labels, so each kept draw is labeled with its position in *dataset*.

    Raises
    ------
    ValueError
        If *num_samples* is less than 1, or if the ``chain`` or ``draw``
        labels repeat, so a draw cannot be found by label, as when two runs
        are concatenated along ``draw``.

    See Also
    --------
    pymc_marketing.data.idata.utils.subsample_draws :
        Returns the draws it picks as one chain without ``chain`` or ``draw``
        labels, so its result cannot be matched to the posterior by label.
        With more than one chain it also picks other draws for the same seed.

    Examples
    --------
    .. code-block:: python

        from pymc_marketing.mmm.incrementality import subsample_draws_per_chain

        increments = mmm.incrementality.compute_incremental_contribution(
            frequency="all_time", num_samples=500, random_state=42
        )
        # The draws `increments` was computed from.
        posterior = subsample_draws_per_chain(
            mmm.idata.posterior.dataset, num_samples=500, random_state=42
        )
    """
    # Checked on the whole posterior: a subsample rarely keeps a repeat.
    for dim in ("chain", "draw"):
        if dim in dataset.indexes and not dataset.indexes[dim].is_unique:
            raise ValueError(
                f"The posterior's {dim!r} labels are not unique, so its draws "
                "cannot be matched by label. Relabel them first, e.g. "
                f"posterior.assign_coords({dim}=np.arange(posterior.sizes[{dim!r}]))."
            )
    if num_samples is None:
        return dataset
    if num_samples < 1:
        raise ValueError(f"num_samples must be at least 1, got {num_samples}.")

    n_chains, n_draws = dataset.sizes["chain"], dataset.sizes["draw"]
    # Same draws in every chain: stratified by chain, so each keeps its weight.
    per_chain = -(-num_samples // n_chains)

    if per_chain >= n_draws:
        return dataset

    rng = np.random.default_rng(random_state)
    positions = np.sort(rng.choice(n_draws, size=per_chain, replace=False))
    # A dimension without an index would read back as 0..k-1 after isel.
    dataset = dataset.assign_coords(
        {
            dim: np.arange(dataset.sizes[dim])
            for dim in ("chain", "draw")
            if dim not in dataset.indexes
        }
    )
    return dataset.isel(draw=positions)


def _subsample_draws_per_chain(
    dataset: xr.Dataset,
    *,
    num_samples: int | None,
    random_state: RandomState | Generator | None = None,
) -> xr.Dataset:
    """Warn that this name is deprecated, then call :func:`subsample_draws_per_chain`."""
    # Both names are re-exported from the package, which is the path a
    # caller imports them from; this module is where they happen to live.
    public = "pymc_marketing.mmm.incrementality"
    warnings.warn(
        f"{public}._subsample_draws_per_chain is deprecated and will be removed "
        f"in a future release; use {public}.subsample_draws_per_chain.",
        FutureWarning,
        stacklevel=2,
    )
    return subsample_draws_per_chain(
        dataset, num_samples=num_samples, random_state=random_state
    )


def _missing_variables(
    transformation: AdstockTransformation | SaturationTransformation,
    posterior: xr.Dataset,
) -> list[str]:
    """List the random parameters of a transformation that the posterior lacks.

    Fixed parameters never appear in a posterior and are skipped.

    Parameters
    ----------
    transformation : AdstockTransformation or SaturationTransformation
        The transformation to check.
    posterior : xr.Dataset
        The posterior it is evaluated at.

    Returns
    -------
    list of str
        The names of the variables that are missing.
    """
    return [
        name
        for parameter, name in transformation.variable_mapping.items()
        if hasattr(transformation.function_priors[parameter], "create_variable")
        and name not in posterior
    ]


def _channel_data_in_model_order(fitted: FittedState) -> xr.DataArray:
    """Return the channel data with each labeled dim in the model's coord order.

    The draws are read in the model's order, and a reloaded model's coords
    can be sorted while ``constant_data`` keeps the order of the ``xr.Dataset``
    it was built from.  The baseline is evaluated on this array, so its
    positions pair with the draws'.
    """
    channel_data = fitted.data.get_channel_data()
    name = channel_data.name or Var.CHANNEL_DATA
    ordered = reorder_to_model_coords(
        channel_data.to_dataset(name=name), fitted.model.model.coords
    )
    return ordered[name]


def _posterior_in_data_order(fitted: FittedState, posterior: xr.Dataset) -> xr.Dataset:
    """Return ``posterior`` laid out as PyMC reads it next to ``constant_data``.

    The closed form and the allocation shares evaluate the saturation and
    the adstock kernel through PyMC, which pairs the draws with the channel
    data by position, so the two must share one label order.  PyMC also
    reads each parameter's values in storage order against the dims the
    transformation's priors declare, which are the dims the model was built
    with, so each variable is put in the model's dim order too.  A
    posterior stored otherwise, such as a reordered, transposed or reloaded
    ``idata``, is laid out here.  The evaluator binds its own copy by dim
    name in the model's order, and the reducer pairs by label.
    """
    channel_data = fitted.data.get_channel_data()
    in_data_order = reorder_to_model_coords(
        posterior,
        {
            str(dim): channel_data.coords[dim].values
            for dim in channel_data.dims
            if dim != Dim.DATE and dim in channel_data.coords
        },
    )
    return transpose_to_model_dims(in_data_order, fitted.model.model.named_vars_to_dims)
