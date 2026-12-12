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
"""Path deltas and the accounting checks on the evaluated rows."""

import warnings
from typing import Literal

import numpy as np
import pandas as pd
import pymc.dims as pmd
import pytest
import xarray as xr

from pymc_marketing.mmm.additive_effect import IncrementalitySpec
from pymc_marketing.mmm.counterfactual import EvaluationWindows
from pymc_marketing.mmm.estimand_label import EstimandLabel
from pymc_marketing.mmm.incrementality.reduction import (
    _path_deltas,
    _terms_off_on_window,
)
from tests.mmm.conftest import (
    FunnelEffect,
    _build_funnel_mmm,
    _funnel_effect,
    _media_transformation,
)
from tests.mmm.incrementality.conftest import (
    FUNNEL_NODES,
    CentredControlEffect,
    assert_matches,
    no_probe_data,
    oracle,
)
from tests.mmm.test_counterfactual import eval_mask


class MemoryFunnelEffect(FunnelEffect):
    """A funnel effect whose term also adds a long-memory transform of another series.

    The term is accounted, and on a window shorter than that memory it takes
    another value than on the full axis with spend unchanged.
    """

    evaluation_mode: Literal["auto", "full"] = "auto"

    def incrementality_spec(self) -> IncrementalitySpec:
        """The funnel's declaration, with the effect's evaluation mode."""
        return (
            super()
            .incrementality_spec()
            .model_copy(update={"evaluation_mode": self.evaluation_mode})
        )

    def create_effect(self, mmm):
        """Add the funnel's term plus a twelve-date adstock of ``lf_budget``."""
        funnel = super().create_effect(mmm)
        memory = _media_transformation("memory", (), 12)
        return pmd.Deterministic(
            f"{self.prefix}_total_contribution",
            funnel + memory(mmm.model["lf_budget"], dim="date"),
        )

    @property
    def contribution_var_name(self) -> str:
        """The sum of both parts is what enters the linear predictor."""
        return f"{self.prefix}_total_contribution"


class TestAccountingOnRows:
    """A path request checks, on its own rows, that its terms carry the whole move."""

    def test_a_term_that_does_not_read_spend_may_differ_on_a_window(
        self, funnel_mmm_data
    ):
        """The predictor is compared with itself on the same window.

        A control centred on its date mean takes another value on a window.
        It cancels between a perturbed row and the factual row of the same
        window, which the full-axis baseline could not make it do.
        """
        mmm = _build_funnel_mmm(
            funnel_mmm_data,
            link="log",
            effects=[_funnel_effect(), CentredControlEffect(prefix="centred")],
        )

        direct = mmm.incrementality.compute_incremental_contribution(
            frequency="monthly", paths="direct"
        )

        expected = oracle(mmm, frequency="monthly", held=FUNNEL_NODES)
        assert_matches(direct, expected["direct"])

    def test_an_accounted_term_that_differs_on_a_window_is_named(self, funnel_mmm_data):
        """On a window the term moves without spend moving, and the refusal names it.

        The fix it names works: declared as needing the full axis, the same
        effect is answered, and matches the intervention.
        """
        windowed = _build_funnel_mmm(
            funnel_mmm_data, link="log", effects=[_funnel_effect(MemoryFunnelEffect)]
        )
        full = _build_funnel_mmm(
            funnel_mmm_data,
            link="log",
            effects=[
                _funnel_effect(MemoryFunnelEffect).model_copy(
                    update={"evaluation_mode": "full"}
                )
            ],
        )

        with pytest.raises(
            ValueError, match=r"(?s)'funnel_total_contribution'.*evaluation_mode='full'"
        ):
            windowed.incrementality.compute_incremental_contribution(
                frequency="monthly", paths="direct"
            )
        direct = full.incrementality.compute_incremental_contribution(
            frequency="monthly", paths="direct"
        )

        expected = oracle(full, frequency="monthly", held=FUNNEL_NODES)
        assert_matches(direct, expected["direct"])

    def test_a_model_the_probe_cannot_place_is_still_checked(self, no_probe_funnel_mmm):
        """The rows need no probe, so a path is verified where a total is not.

        Both are warned that the reach could not be measured.  Only the total
        is told that its accounting goes unverified.
        """
        incr = no_probe_funnel_mmm.incrementality

        with pytest.warns(UserWarning, match="goes unverified"):
            total = incr.compute_incremental_contribution(frequency="monthly")
        with pytest.warns(UserWarning, match="could not be measured") as caught:
            direct = incr.compute_incremental_contribution(
                frequency="monthly", paths="direct"
            )

        assert not any("unverified" in str(warning.message) for warning in caught)
        assert EstimandLabel.read(total).accounting_verified is False
        assert EstimandLabel.read(direct).accounting_verified is True

    def test_a_path_the_terms_do_not_carry_is_refused_on_the_rows(
        self, funnel_mmm_data
    ):
        """Without a probe a total answers with a warning; a path request raises.

        The effect adds its term to the predictor twice and reports it once, so
        half of the mediated move is in no accounted term.
        """

        class HalfReportedFunnelEffect(FunnelEffect):
            def create_effect(self, mmm):
                reported = super().create_effect(mmm)
                return 2.0 * reported

        mmm = _build_funnel_mmm(
            no_probe_data(funnel_mmm_data),
            link="log",
            effects=[_funnel_effect(HalfReportedFunnelEffect)],
        )

        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            with pytest.raises(NotImplementedError, match="Some path from spend"):
                mmm.incrementality.compute_incremental_contribution(
                    frequency="monthly", paths="direct"
                )

    def test_a_frozen_predictor_leaves_nothing_to_check_against(
        self, funnel_mmm_data, monkeypatch
    ):
        """A path is never returned unverified, so the request is refused."""
        mmm = _build_funnel_mmm(funnel_mmm_data, link="log")
        monkeypatch.setattr(type(mmm), "frozen_deterministics", ["mu"])

        with pytest.raises(NotImplementedError, match="linear predictor"):
            mmm.incrementality.compute_incremental_contribution(
                frequency="all_time", paths="direct"
            )

    @pytest.mark.parametrize(
        "offsets, named",
        [
            pytest.param(
                {"channel_contribution": 0.0, "f": 1.0},
                ["f"],
                id="the term off by more than the tolerance",
            ),
            pytest.param(
                {"channel_contribution": 0.9, "f": 1.0},
                ["channel_contribution", "f"],
                id="every such term, in order",
            ),
            pytest.param(
                {"channel_contribution": 0.2, "f": 0.4},
                ["f"],
                id="none on its own: the one off most",
            ),
        ],
    )
    def test_the_terms_off_on_a_window_are_named(self, offsets, named):
        """The refusal names the terms to declare ``evaluation_mode='full'`` for."""
        baseline = {name: np.zeros((2, 3)) for name in offsets}
        factual = {name: np.full((2, 3), offset) for name, offset in offsets.items()}

        found = _terms_off_on_window(
            factual, baseline, accounted=list(offsets), atol=0.5
        )

        assert found == named


class TestPathDeltas:
    """The change in the linear predictor, one node and one column at a time.

    Synthetic arrays, no model.  The change is read through the window's
    slices; the reference differences every node over the evaluation masks in
    full, then keeps a ``channel_contribution`` column or sums the channels.
    """

    DATES = pd.date_range("2023-01-01", periods=6, freq="W-SUN")
    N_SAMPLES = 3
    GEOS = ["g0", "g1"]
    CHANNELS = ["c0", "c1", "c2"]
    # The channel axis is not the first non-date axis, so reading a column has
    # to find it.
    NON_DATE_DIMS = {
        "channel_contribution": ("geo", "channel"),
        "effect_contribution": ("geo",),
        "mu": ("geo",),
    }

    @pytest.fixture
    def windows(self):
        return EvaluationWindows.build(
            periods=[(self.DATES[0], self.DATES[1]), (self.DATES[3], self.DATES[4])],
            dates=self.DATES,
            l_max=2,
            freq_offset=pd.tseries.frequencies.to_offset("W-SUN"),
        )

    @pytest.fixture
    def arrays(self, windows):
        rng = np.random.default_rng(0)
        sizes = {"geo": len(self.GEOS), "channel": len(self.CHANNELS)}
        counterfactual, baseline = {}, {}
        for name, dims in self.NON_DATE_DIMS.items():
            shape = tuple(sizes[dim] for dim in dims)
            counterfactual[name] = rng.normal(
                size=(2 * len(windows), self.N_SAMPLES, windows.max_window, *shape)
            )
            baseline[name] = rng.normal(size=(self.N_SAMPLES, len(self.DATES), *shape))
        return counterfactual, baseline

    def _reference(
        self, counterfactual, baseline, row, window, mask, channel, effects, held
    ):
        def delta(name):
            dims = self.NON_DATE_DIMS[name]
            return xr.DataArray(
                counterfactual[name][row][:, mask] - baseline[name][:, window.in_eval],
                dims=("sample", "date", *dims),
                coords={
                    "date": window.eval_dates,
                    "geo": self.GEOS,
                    **({"channel": self.CHANNELS} if "channel" in dims else {}),
                },
            )

        contribution = delta("channel_contribution")
        kept = (
            contribution.sum(dim="channel")
            if channel is None
            else contribution.isel(channel=channel, drop=True)
        )
        released = None
        for name in effects:
            if name in held:
                released = delta(name) if released is None else released + delta(name)
            else:
                kept = kept + delta(name)
        return kept, released

    @pytest.mark.parametrize(
        "effects, held",
        [
            ((), ()),
            (("effect_contribution",), ()),
            (("effect_contribution",), ("effect_contribution",)),
        ],
        ids=["no-effect", "effect", "held-effect"],
    )
    @pytest.mark.parametrize("channel", [None, 0, 2])
    def test_matches_differencing_every_node_in_full(
        self, windows, arrays, channel, effects, held
    ):
        """Bitwise the same change, column read or channels summed, held or kept."""
        counterfactual, baseline = arrays

        for period_idx, window in enumerate(windows.windows):
            row = 2 * period_idx + 1
            mask = eval_mask(window, windows.max_window)
            got = _path_deltas(
                row=row,
                cf_slice=window.window_eval_slice,
                window_dates=window.eval_dates,
                baseline={
                    name: values[:, window.eval_slice]
                    for name, values in baseline.items()
                },
                counterfactual=counterfactual,
                non_date_dims=self.NON_DATE_DIMS,
                coords={"geo": np.array(self.GEOS), "channel": np.array(self.CHANNELS)},
                effect_names=effects,
                channel=channel,
                held_terms=held,
            )
            kept, released = self._reference(
                counterfactual, baseline, row, window, mask, channel, effects, held
            )

            xr.testing.assert_identical(got.kept, kept)
            if released is None:
                assert got.released is None
            else:
                xr.testing.assert_identical(got.released, released)
