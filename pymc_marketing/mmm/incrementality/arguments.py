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
"""Checks of the public methods' arguments."""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from typing import get_args

import numpy as np

from pymc_marketing.data.idata.schema import Frequency
from pymc_marketing.mmm.counterfactual import Estimand
from pymc_marketing.mmm.estimand_label import PathEffect


def validate_horizon(horizon: int | None, frequency: Frequency) -> int:
    """Check a requested ``horizon`` and turn it into a number of lags.

    Parameters
    ----------
    horizon : int or None
        As passed to
        :meth:`~pymc_marketing.mmm.incrementality.Incrementality.split_incremental_contribution_current_future`.
    frequency : Frequency
        Reporting period of the split.

    Returns
    -------
    int
        Lags after each spend date that count as current, ``0`` for
        ``None``.

    Raises
    ------
    TypeError
        If ``horizon`` is not an integer; a ``bool`` is refused too.
    ValueError
        If ``horizon`` is negative, or positive at an aggregated frequency.
    """
    if horizon is None:
        return 0

    if isinstance(horizon, bool) or not isinstance(horizon, int | np.integer):
        raise TypeError(f"horizon must be an integer, got {horizon!r}")

    if horizon < 0:
        raise ValueError(f"horizon must be >= 0, got {horizon}")

    if horizon > 0 and frequency != "original":
        raise ValueError(
            "A positive horizon needs frequency='original', where it "
            "counts lags 0..horizon after each spend date; got "
            f"frequency={frequency!r}.  At an aggregated frequency, "
            "current is the spend's own reporting period."
        )

    return int(horizon)


def validate_paths(paths: object) -> None:
    """Refuse a value of ``paths`` that names no path.

    Raises
    ------
    ValueError
        If *paths* is not one of ``"total"``, ``"direct"``, ``"mediated"``.
    """
    if paths not in get_args(PathEffect):
        raise ValueError(f"paths must be one of {get_args(PathEffect)}, got {paths!r}")


def validate_scope(scope: object) -> None:
    """Refuse a value of ``scope`` that names no scope.

    Raises
    ------
    ValueError
        If *scope* is not ``"per_channel"`` or ``"joint"``.
    """
    if scope not in get_args(Estimand):
        raise ValueError(f"scope must be one of {get_args(Estimand)}, got {scope!r}")


def validated_names(names: object, argument: str) -> tuple[str, ...]:
    """Return the mediator names a caller passed, as a tuple.

    Parameters
    ----------
    names : object
        What the caller passed.
    argument : str
        The name of the argument, for the message.

    Returns
    -------
    tuple of str
        The names, in the order given.

    Raises
    ------
    ValueError
        If *names* is a bare string, is not a sequence of strings, is
        empty, or repeats a name.
    """
    if isinstance(names, str) or not isinstance(names, Iterable):
        hint = f"; write [{names!r}]" if isinstance(names, str) else ""
        raise ValueError(f"{argument} takes a sequence of names, got {names!r}{hint}.")
    listed = tuple(names)
    if not all(isinstance(name, str) for name in listed):
        raise ValueError(f"{argument} takes a sequence of names, got {names!r}.")
    if not listed:
        raise ValueError(f"{argument} needs at least one name.")
    repeated = sorted({name for name in listed if listed.count(name) > 1})
    if repeated:
        raise ValueError(f"{argument} names {repeated} more than once.")
    return listed


def induced_names(
    induced_spend: Sequence[str] | None, paths: PathEffect
) -> tuple[str, ...]:
    """Return the names of an ``induced_spend`` argument, checked against ``paths``.

    Raises
    ------
    ValueError
        If *paths* names no path, the argument is not a sequence of
        distinct names, or it is given for a path other than the total.
    """
    validate_paths(paths)
    if induced_spend is None:
        return ()
    names = validated_names(induced_spend, "induced_spend")
    if paths != "total":
        raise ValueError(
            "induced_spend goes with paths='total': the induced movement "
            "is the mediators' movement under the total counterfactual, "
            "where they follow spend.  With the mediators held there is "
            "none."
        )
    return names
