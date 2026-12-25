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
"""Lift an already conditioned numeric graph over one independent axis of plans."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytensor
import pytensor.tensor as pt
import xarray as xr
from pytensor.graph.replace import vectorize_graph
from pytensor.graph.traversal import ancestors

from pymc_marketing.experimental.terms._binding import _BoundTerms, _coordinates


def positive_integer(value: int, name: str) -> int:
    """Validate a batch or coalition limit without accepting boolean flags."""
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)) or value < 1:
        raise ValueError(f"{name} must be a positive integer.")
    return int(value)


def _batch_index(bound: _BoundTerms, plans: xr.Dataset, dim: str) -> pd.Index:
    if not isinstance(dim, str) or not dim:
        raise ValueError("The scenario dimension must be a nonempty string.")
    if dim not in plans.coords or plans.coords[dim].dims != (dim,):
        raise ValueError(
            f"Scenario dimension {dim!r} requires explicit coordinate labels."
        )
    labels = plans.get_index(dim)
    reserved = set(bound.outputs) | set(bound.templates) | {"sample", "chain", "draw"}
    for value in (*bound.templates.values(), *bound.outputs.values()):
        reserved.update(value.dims)
    if overlap := reserved.intersection({dim, *labels.names}):
        raise ValueError(
            f"Scenario labels conflict with model names: {sorted(overlap)}."
        )
    missing = (
        any((codes < 0).any() for codes in labels.codes)
        if isinstance(labels, pd.MultiIndex)
        else labels.hasnans
    )
    if not len(labels) or not labels.is_unique or missing:
        raise ValueError(
            f"Scenario dimension {dim!r} needs nonempty, unique, nonmissing labels."
        )
    return labels


class _CompiledBatch:
    """One dynamic leading size for all chunks, including a short final chunk."""

    def __init__(self, bound: _BoundTerms, varying: set[str]) -> None:
        self.varying = varying
        inputs, outputs = bound.numeric_graph()
        shared = {name: value for name, value in inputs.items() if name not in varying}
        batched = {
            name: pt.tensor(
                name=name, dtype=value.dtype, shape=(None, *value.type.shape)
            )
            for name, value in inputs.items()
            if name in varying
        }
        replace = {inputs[name]: value for name, value in batched.items()}
        fixed: dict[str, pt.TensorVariable] = {}
        changing: dict[str, pt.TensorVariable] = {}
        for name, value in outputs.items():
            group = fixed if replace.keys().isdisjoint(ancestors([value])) else changing
            group[name] = value
        self.shared_names = tuple(shared)
        self.batch_names = tuple(batched)
        self.fixed_names = tuple(fixed)
        self.changing_names = tuple(changing)
        self.fixed = (
            pytensor.function(
                list(shared.values()), list(fixed.values()), on_unused_input="ignore"
            )
            if fixed
            else None
        )
        self.changing = (
            pytensor.function(
                [*shared.values(), *batched.values()],
                vectorize_graph(list(changing.values()), replace=replace),
                on_unused_input="ignore",
            )
            if changing
            else None
        )


class BatchEvaluator:
    """Keep only the most recent partition into shared and scenario-specific inputs."""

    def __init__(self, bound: _BoundTerms) -> None:
        self.bound = bound
        self._compiled: _CompiledBatch | None = None

    def __call__(self, plans: xr.Dataset, dim: str, batch_size: int) -> xr.Dataset:
        if not isinstance(plans, xr.Dataset):
            raise TypeError("Batched plans must be an xarray.Dataset.")
        batch_size = positive_integer(batch_size, "batch_size")
        bound = self.bound
        labels = _batch_index(bound, plans, dim)
        bound.check_inputs(plans)
        varying = {name for name in bound.templates if dim in plans[name].dims}
        if not varying:
            # Giving expand_dims a bare MultiIndex omits the selectable level coordinates.
            result = bound.evaluate(plans).expand_dims({dim: len(labels)})
            return result.assign_coords(_coordinates({dim: labels}))

        if self._compiled is None or self._compiled.varying != varying:
            self._compiled = _CompiledBatch(bound, varying)
        graph = self._compiled
        shared = [bound.plan_array(name, plans[name]) for name in graph.shared_names]
        count = len(labels)
        results = {}
        if graph.fixed is not None:
            for name, value in zip(
                graph.fixed_names, graph.fixed(*shared), strict=True
            ):
                results[name] = np.broadcast_to(value, (count, *value.shape))

        # Slice before alignment and numeric conversion: a label permutation can copy the data.
        for start in range(0, count, batch_size):
            rows = slice(start, min(start + batch_size, count))
            arrays = [
                bound.plan_array(name, plans[name].isel({dim: rows}), dim)
                for name in graph.batch_names
            ]
            if graph.changing is None:
                continue
            chunk = graph.changing(*shared, *arrays)
            for name, value in zip(graph.changing_names, chunk, strict=True):
                if start == 0:
                    shape = tuple(
                        len(bound.output_coords[d]) for d in bound.outputs[name].dims
                    )
                    if value.shape == (count, *shape):
                        results[name] = value
                        continue
                    results[name] = np.empty((count, *shape), dtype=value.dtype)
                results[name][rows] = value
        return bound.dataset(results, batch=(dim, labels))
