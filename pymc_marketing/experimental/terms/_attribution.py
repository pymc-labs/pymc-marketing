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
"""Explicit response contrasts on one evaluator's joint posterior draws."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from itertools import batched, product
from math import comb

import numpy as np
import xarray as xr

from pymc_marketing.experimental.terms._batch import positive_integer
from pymc_marketing.experimental.terms._evaluation import Evaluator
from pymc_marketing.experimental.terms._scenario import _names
from pymc_marketing.terms._data import _align_labels

type _Players = Sequence[str] | Mapping[str, Sequence[str] | xr.Dataset]


def _difference(
    left: np.ndarray, right: np.ndarray, *, out: np.ndarray | None = None
) -> np.ndarray:
    """Subtract matched responses before rounding large integer levels to float."""
    if left.dtype.kind in "iu" and left.dtype.itemsize == 8:
        # The magnitude always fits in uint64, even across the full signed range.
        # Subtract modulo 2**64, then undo the wrap for negative differences.
        negative = left < right
        magnitude = np.asarray(
            np.subtract(left, right, dtype=np.uint64, casting="unsafe")
        )
        np.negative(magnitude, out=magnitude, where=negative)
        if out is None:
            out = magnitude.astype(float)
        else:
            out[...] = magnitude
        np.negative(out, out=out, where=negative)
        return out
    return np.subtract(left, right, dtype=np.result_type(left.dtype, float), out=out)


def _partition(
    players: _Players, templates: Mapping[str, xr.DataArray]
) -> tuple[tuple[str, ...], dict[str, np.ndarray]]:
    """Encode each owned cell once. A scalar owner covers an entire input."""
    if not isinstance(players, Mapping):
        players = {name: (name,) for name in _names(players, "players")}
    names = _names(tuple(players), "players")
    if not names:
        raise ValueError("Specify at least one player.")
    owners: dict[str, np.ndarray] = {}
    for index, (player, group) in enumerate(players.items()):
        masks = group if isinstance(group, xr.Dataset) else None
        inputs = tuple(masks.data_vars) if masks is not None else _names(group, player)
        assigned = False
        for name in inputs:
            if name not in templates:
                raise ValueError(
                    f"Unknown player input {name!r}. Choose from {sorted(templates)}."
                )
            if masks is None:
                if name in owners:
                    raise ValueError(
                        f"Player {player!r} overlaps another player on input {name!r}."
                    )
                owners[name] = np.asarray(index)
            else:
                mask = masks[name]
                template = templates[name]
                if mask.dtype.kind != "b" or set(mask.dims) != set(template.dims):
                    raise ValueError(
                        f"Mask for {name!r} must be boolean with dimensions {template.dims}."
                    )
                cells = _align_labels(mask, template).transpose(*template.dims).values
                if not cells.any():
                    continue
                if name not in owners:
                    owners[name] = np.full(template.shape, -1, dtype=np.intp)
                owner = owners[name]
                if owner.ndim != cells.ndim or (owner[cells] >= 0).any():
                    raise ValueError(
                        f"Player {player!r} overlaps another player on input {name!r}."
                    )
                owner[cells] = index
            assigned = True
        if not assigned:
            raise ValueError(f"Player {player!r} must select at least one input cell.")
    return names, owners


class Attribution:
    """Compare explicit input plans without inferring components or causal effects.

    Parameters
    ----------
    evaluator : Evaluator
        Bound deterministic evaluator. Fixed controls and any surrounding windows stay fixed.
    response : str
        Name of the selected output. Use ``"term"`` for a single unnamed expression.
    reference, alternative : xarray.Dataset
        Two complete plans of the evaluator's varying inputs, in original units.
    players : sequence of str or mapping
        A list of input names treats each entire input as one player.
        A mapping assigns each named player a sequence of input names or a Dataset of
        boolean masks, one per affected input, with that input's dimensions and labels.
        Players must be disjoint and cover every changed cell.
    player_dim : str, default "player"
        Name of the axis added by :meth:`removal` and :meth:`shapley`.

    Notes
    -----
    All differences pair the same posterior draws before any aggregation.
    These are contrasts of the selected expression, not automatically identified causal effects.
    """

    def __init__(
        self,
        evaluator: Evaluator,
        response: str,
        reference: xr.Dataset,
        alternative: xr.Dataset,
        players: _Players,
        *,
        player_dim: str = "player",
    ) -> None:
        if not isinstance(evaluator, Evaluator):
            raise TypeError("Attribution requires a compiled Evaluator.")
        bound = evaluator._bound
        if response not in bound.outputs:
            raise ValueError(
                f"Unknown response {response!r}. Choose from {sorted(bound.outputs)}."
            )
        if not isinstance(player_dim, str) or not player_dim:
            raise ValueError("player_dim must be a nonempty string.")
        if player_dim in {*bound.outputs[response].dims, "sample", "chain", "draw"}:
            raise ValueError(
                f"Conflicting response coordinate {player_dim!r}. Choose another player_dim."
            )
        if not isinstance(reference, xr.Dataset) or not isinstance(
            alternative, xr.Dataset
        ):
            raise TypeError(
                "Reference and alternative must be labeled xarray Datasets."
            )
        self._evaluator = evaluator
        self._response = response
        self._player_dim = player_dim
        self._players, self._owners = _partition(players, bound.templates)
        self._reference = {
            name: values.copy()
            for name, values in bound.validate_plan(reference).items()
        }
        self._alternative: dict[str, np.ndarray] = {}
        for name, value in bound.validate_plan(alternative).items():
            owner = self._owners.get(name)
            changed = value != self._reference[name]
            if not changed.any():
                continue
            if owner is None or (owner.ndim and (changed & (owner < 0)).any()):
                raise ValueError(
                    f"Players must cover every changed cell of input {name!r}."
                )
            self._alternative[name] = value.copy()
        dim = "coalition"
        while dim in bound.coords or dim in bound.templates or dim in bound.outputs:
            dim = "_" + dim
        self._dim = dim

    def _scores(self, members: np.ndarray) -> xr.DataArray:
        """Switch only the selected cells, keeping unchanging arrays shared across plans."""
        size = len(members)
        arrays = {}
        for name, template in self._evaluator._bound.templates.items():
            value = self._reference[name]
            dims = template.dims
            if name in self._alternative:
                owner = self._owners[name]
                # Unassigned cells are identical in both plans, so their choice is immaterial.
                use = members[:, owner]
                if not owner.ndim:
                    use = use.reshape((size,) + (1,) * value.ndim)
                value = np.where(use, self._alternative[name], value)
                dims = (self._dim, *dims)
            arrays[name] = xr.DataArray(value, dims=dims, coords=template.coords)
        plans = xr.Dataset(arrays, coords={self._dim: np.arange(size)})
        scores = self._evaluator.evaluate_many(plans, dim=self._dim, batch_size=size)
        return scores[self._response]

    def contrast(self, players: Sequence[str]) -> xr.DataArray:
        """Evaluate one coalition relative to the reference plan.

        Parameters
        ----------
        players : sequence of str
            Players whose cells take their alternative values. All others stay at reference.

        Returns
        -------
        xarray.DataArray
            Coalition response minus reference, preserving all response dimensions.
        """
        selected = set(_names(players, "players"))
        if unknown := selected.difference(self._players):
            raise ValueError(f"Unknown players: {sorted(unknown)}.")
        members = np.zeros((2, len(self._players)), dtype=bool)
        members[1] = [name in selected for name in self._players]
        scores = self._scores(members)
        baseline = scores.isel({self._dim: 0}, drop=True)
        return baseline.copy(data=_difference(scores.values[1], scores.values[0]))

    def joint(self) -> xr.DataArray:
        """Return the alternative response minus the reference response."""
        return self.contrast(self._players)

    def _result(self, baseline: xr.DataArray, effects: np.ndarray) -> xr.DataArray:
        return baseline.expand_dims({self._player_dim: list(self._players)}).copy(
            data=effects
        )

    def removal(self, *, batch_size: int = 32) -> xr.DataArray:
        """Remove one player at a time from the full alternative plan.

        Parameters
        ----------
        batch_size : int, default 32
            Maximum number of removals scored together.

        Returns
        -------
        xarray.DataArray
            Full response minus each reduced response. Interactions can be counted more than once.
        """
        batch_size = positive_integer(batch_size, "batch_size")
        count = len(self._players)
        full = self._scores(np.ones((1, count), dtype=bool)).isel(
            {self._dim: 0}, drop=True
        )
        effects = np.empty(
            (count, *full.shape), dtype=np.result_type(full.dtype, float)
        )
        for start in range(0, count, batch_size):
            stop = min(start + batch_size, count)
            members = np.ones((stop - start, count), dtype=bool)
            np.fill_diagonal(members[:, start:stop], False)
            _difference(
                full.values, self._scores(members).values, out=effects[start:stop]
            )
        return self._result(full, effects)

    def shapley(
        self, *, max_coalitions: int = 4096, batch_size: int = 32
    ) -> xr.DataArray:
        """Allocate the joint difference by exact Shapley values, without sampling permutations.

        Parameters
        ----------
        max_coalitions : int, default 4096
            Refuse the calculation before evaluating any plan if ``2**n_players`` exceeds this limit.
        batch_size : int, default 32
            Maximum number of coalitions scored together.

        Returns
        -------
        xarray.DataArray
            Per-player allocations with every response axis intact. Their sum is the joint contrast.
        """
        limit = positive_integer(max_coalitions, "max_coalitions")
        batch_size = positive_integer(batch_size, "batch_size")
        count = len(self._players)
        if 2**count > limit:
            raise ValueError(
                f"Exact Shapley requires 2**{count} coalitions, exceeding max_coalitions={limit}."
            )
        # A coalition of size k contributes +w[k-1] to its members, -w[k] to the others.
        # This collects marginal differences while scoring each coalition only once.
        weights = np.array(
            [1 / (count * comb(count - 1, k)) for k in range(count)] + [0.0]
        )
        coalitions = product((False, True), repeat=count)
        for i, block in enumerate(batched(coalitions, min(batch_size, 2**count))):
            members = np.asarray(block)
            scores = self._scores(members)
            if i == 0:
                reference = scores.isel({self._dim: 0}, drop=True).copy(deep=True)
                effects = np.zeros(
                    (count, *reference.shape),
                    dtype=np.result_type(reference.dtype, float),
                )
            sizes = members.sum(axis=1, keepdims=True)
            factors = np.where(members, weights[sizes - 1], -weights[sizes])
            effects += np.einsum(
                "cp,c...->p...", factors, _difference(scores.values, reference.values)
            )
        return self._result(reference, effects)
