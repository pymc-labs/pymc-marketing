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
"""Sample blocks, the evaluator cache and the guards around them."""

import copy
import sys
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
import pymc as pm
import pytest
import xarray as xr

from pymc_marketing.mmm import MMM, GeometricAdstock, NoAdstock, NoSaturation
from pymc_marketing.mmm import incrementality as incrementality_module
from pymc_marketing.mmm.counterfactual import CounterfactualEvaluator
from pymc_marketing.mmm.incrementality import Incrementality
from pymc_marketing.mmm.incrementality import preparation as preparation_module
from pymc_marketing.pytensor_utils import ConditionedModel
from tests.mmm.conftest import mock_fit
from tests.mmm.incrementality.conftest import (
    _fit_custom_mmm,
    _two_relabeled_chains,
    compute_ground_truth_incremental_by_period,
    mediated_identity_oracle,
)
from tests.mmm.test_spend_reach import effective_l_max


class TestPostFitMutationGuard:
    """A same-length in-place mutation of an auxiliary input after fitting is refused.

    ``MMM.sample_posterior_predictive(..., clone_model=False)`` and any direct
    ``pm.set_data`` call mutate a fitted model's shared variables in place.
    ``lf_budget`` -- the funnel mediator's exogenous input -- is exactly such
    a variable: it never reaches ``fit_data``, so
    :class:`~pymc_marketing.mmm.counterfactual.CounterfactualEvaluator` reads
    it off the live model rather than off a frame it could re-check the shape
    of.  A mutation that keeps its length unchanged used to pass through
    unnoticed and silently mix the fitted spend and posterior with the
    mutated budget; it is now compared against ``idata.constant_data`` and
    refused.
    """

    @pytest.fixture
    def mutated_lf_budget(self, funnel_identity_fitted_mmm):
        """Mutate ``lf_budget`` in place on the fixture, then restore it.

        ``funnel_identity_fitted_mmm`` is module-scoped and reused by many
        other tests in this file, so the mutation must not outlive this one
        test regardless of whether it passes or fails.
        """
        model = funnel_identity_fitted_mmm.model
        original = model["lf_budget"].get_value(borrow=False).copy()
        with model:
            pm.set_data({"lf_budget": original + 5.0})
        try:
            yield funnel_identity_fitted_mmm
        finally:
            with model:
                pm.set_data({"lf_budget": original})

    def test_a_mutated_mediator_input_is_refused(self, mutated_lf_budget):
        """The mutation is caught and named, not silently evaluated.

        On the code this guards against, the call below succeeds and returns
        an increment computed from the mutated budget instead of the fitted
        one, with nothing to say so.
        """
        with pytest.raises(ValueError, match=r"'lf_budget'.*changed since"):
            mutated_lf_budget.incrementality.compute_incremental_contribution(
                frequency="all_time"
            )

    def test_an_unmutated_model_still_constructs_and_computes(
        self, funnel_identity_fitted_mmm
    ):
        """The same fixture, left alone, computes exactly as it did before the guard."""
        mmm = funnel_identity_fitted_mmm

        result = mmm.incrementality.compute_incremental_contribution(
            frequency="all_time"
        )
        expected = mediated_identity_oracle(
            mmm, "funnel_effect_contribution", l_max=effective_l_max(mmm)
        )

        xr.testing.assert_allclose(result, expected, rtol=1e-6)


def _three_draws_per_block(monkeypatch):
    """From here on, evaluate the counterfactual at most three draws of a chain at a time.

    The budget is set from a draw's own size, so every chain is split whatever
    the model; the number of blocks each call made is recorded.
    """
    blocks_per_call = []
    sample_blocks = CounterfactualEvaluator._sample_blocks

    def three_draws(self, *, n_scenarios, max_window, max_elements):
        per_draw = self._elements_per_date * max_window * n_scenarios
        blocks = sample_blocks(
            self,
            n_scenarios=n_scenarios,
            max_window=max_window,
            max_elements=3 * per_draw,
        )
        blocks_per_call.append(len(blocks))
        return blocks

    monkeypatch.setattr(CounterfactualEvaluator, "_sample_blocks", three_draws)
    return blocks_per_call


class TestSampleBlocks:
    """Reducing the counterfactual one block of draws at a time changes no result.

    Draws are independent and no block splits the date axis, so a blocked call
    computes the same numbers as an unblocked one, up to rounding, and joins
    them back under the posterior's labels.  Up to rounding because the
    compiled graph may round differently for a different number of draws:
    whether a case comes out bit for bit equal depends on the posterior and the
    backend, so the values are compared with a tolerance and the labels
    exactly.
    """

    @pytest.mark.parametrize(
        ("method", "kwargs"),
        [
            ("compute_incremental_contribution", {"frequency": "all_time"}),
            ("compute_incremental_contribution", {"frequency": "monthly"}),
            ("compute_joint_incremental_contribution", {"frequency": "monthly"}),
            ("split_incremental_contribution_over_time", {"frequency": "monthly"}),
            # Pairs the joined result with each date's shares by label.
            (
                "split_incremental_contribution_over_time",
                {"frequency": "monthly", "estimand": "allocation"},
            ),
            # Scattered draw labels, which each block has to keep.
            (
                "compute_incremental_contribution",
                {"frequency": "monthly", "num_samples": 7, "random_state": 0},
            ),
            (
                "split_incremental_contribution_current_future",
                {"frequency": "monthly"},
            ),
        ],
    )
    def test_blocks_join_back_under_the_posterior_labels(
        self, simple_mmm_data, monkeypatch, method, kwargs
    ):
        """Two relabeled chains, split into blocks of up to three draws, give the same result."""
        mmm = _two_relabeled_chains(
            _fit_custom_mmm(
                simple_mmm_data, adstock=GeometricAdstock(l_max=4), adstock_first=False
            )
        )
        call = getattr(mmm.incrementality, method)
        whole = call(**kwargs)
        blocks_per_call = _three_draws_per_block(monkeypatch)
        blocked = call(**kwargs)

        assert blocks_per_call and min(blocks_per_call) > 2
        np.testing.assert_array_equal(blocked["chain"], [7, 9])
        for dim in ("chain", "draw"):
            np.testing.assert_array_equal(blocked[dim], whole[dim])
        xr.testing.assert_allclose(blocked, whole, rtol=1e-12)

    @pytest.mark.parametrize(
        ("frequency", "central_tendency"),
        [("monthly", "median"), ("all_time", "median"), ("monthly", "mean")],
    )
    def test_blocks_with_a_mediated_effect(
        self, funnel_log_link_fitted_mmm, monkeypatch, frequency, central_tendency
    ):
        """A dedicated row per channel, a log link and a mean correction are blocked too.

        The log link's baseline response, and the mean correction, carry a value
        per sample, so each block has to read its own.  Equal to rounding rather
        than exactly: on the Numba backend the compiled graph can round the
        mediated effect differently for a different number of draws, by one
        ulp, and a few entries then differ by up to 3e-15 relative.  The C
        backend gives identical results.
        """
        incrementality = funnel_log_link_fitted_mmm.incrementality
        kwargs = {"frequency": frequency, "central_tendency": central_tendency}
        whole = incrementality.compute_incremental_contribution(**kwargs)
        blocks_per_call = _three_draws_per_block(monkeypatch)
        blocked = incrementality.compute_incremental_contribution(**kwargs)

        assert blocks_per_call and min(blocks_per_call) > 2
        xr.testing.assert_allclose(blocked, whole, rtol=1e-12, atol=0)


class TestEvaluatorCache:
    """The MMM-level cache that lets Incrementality reuse compiled evaluators.

    One compiled ``CounterfactualEvaluator`` is cached per graph shape and dataset.
    Every ``Incrementality`` object a fitted MMM creates leases those evaluators.
    That covers direct calls and the summary factory.
    """

    @pytest.fixture
    def constructed(self, monkeypatch):
        """Patch the evaluator global so each construction's arguments are recorded."""
        calls = []
        real = preparation_module.CounterfactualEvaluator

        class CountingEvaluator(real):
            def __init__(self, *args, **kwargs):
                calls.append(kwargs)
                super().__init__(*args, **kwargs)

        monkeypatch.setattr(
            preparation_module, "CounterfactualEvaluator", CountingEvaluator
        )
        return calls

    @staticmethod
    def _idata_with_offset(mmm, offset):
        """A copy of the model's idata whose channel_data is shifted by ``offset``."""
        original = mmm.idata.constant_data["channel_data"].values.copy()
        idata = mmm.idata.copy()
        node = idata["constant_data"]
        node.dataset = node.dataset.assign(
            channel_data=node.dataset["channel_data"] + offset
        )
        # The copy must not alias the original: shifting it leaves the source channel_data unchanged.
        np.testing.assert_array_equal(
            mmm.idata.constant_data["channel_data"].values, original
        )
        return idata

    @staticmethod
    def _idata_without_constant_data(mmm, name):
        """A copy of the model's idata whose ``constant_data`` lacks ``name``.

        A pre-``constant_data`` idata looks like this, and the name is then only
        available from the model's live shared variable.
        """
        idata = mmm.idata.copy()
        node = idata["constant_data"]
        node.dataset = node.dataset.drop_vars(name)
        return idata

    @staticmethod
    def _idata_with_reordered_dim(mmm, dim, order):
        """A copy of the model's idata whose posterior stores ``dim`` in ``order``."""
        idata = mmm.idata.copy()
        posterior = idata["posterior"].to_dataset().isel({dim: order})
        idata["posterior"] = xr.DataTree(posterior)
        return idata

    def test_same_shape_reuses_and_compiles_once(self, simple_fitted_mmm, monkeypatch):
        """A miss compiles once, and a second same-shape call never recompiles."""
        builds = []
        real_build = CounterfactualEvaluator._build

        def counting_build(self):
            builds.append(1)
            return real_build(self)

        monkeypatch.setattr(CounterfactualEvaluator, "_build", counting_build)

        incr = simple_fitted_mmm.incrementality
        incr.compute_incremental_contribution(
            frequency="all_time", num_samples=50, random_state=np.random.default_rng(7)
        )
        assert len(builds) == 1

        incr.compute_incremental_contribution(
            frequency="all_time", num_samples=20, random_state=np.random.default_rng(8)
        )
        incr.compute_incremental_contribution(frequency="all_time")

        assert len(builds) == 1

    def test_a_rebind_does_not_count_as_a_source_change(
        self, simple_fitted_mmm, constructed
    ):
        """Only new draws arrive on a rebind, so the cache entry stays a hit."""
        mmm = simple_fitted_mmm
        incr = mmm.incrementality
        incr.compute_incremental_contribution(
            frequency="all_time", num_samples=50, random_state=np.random.default_rng(7)
        )

        # The second call is a hit and rebinds the cached evaluator to its draws.
        incr.compute_incremental_contribution(
            frequency="all_time", num_samples=20, random_state=np.random.default_rng(8)
        )
        incr.compute_incremental_contribution(
            frequency="all_time", num_samples=20, random_state=np.random.default_rng(8)
        )

        assert len(constructed) == 1

    @pytest.mark.parametrize(
        ("variable", "fixture_name", "replacement", "drop_from_constant_data"),
        [
            (
                "channel_scale",
                "simple_fitted_mmm",
                lambda values: values * 2.0,
                False,
            ),
            (
                "lf_budget",
                "funnel_identity_fitted_mmm",
                lambda values: values + 5.0,
                True,
            ),
        ],
    )
    def test_a_replaced_source_input_matches_a_cold_cache(
        self,
        variable,
        fixture_name,
        replacement,
        drop_from_constant_data,
        request,
        constructed,
    ):
        """A warm cache re-reads a replaced input instead of returning fit-time numbers.

        ``channel_scale`` is in ``constant_data`` but is not date-indexed, so the
        evaluate-time check does not cover it.  ``lf_budget`` is date-indexed but
        dropped from the copy's ``constant_data``, so it is not covered either.
        Both are otherwise read from the clone made at the first build.
        """
        mmm = request.getfixturevalue(fixture_name)
        model = mmm.model
        original = model[variable].get_value(borrow=False).copy()
        assert variable in mmm.idata.constant_data.data_vars
        idata = (
            self._idata_without_constant_data(mmm, variable)
            if drop_from_constant_data
            else mmm.idata
        )
        kwargs = {"frequency": "all_time"}

        held = Incrementality(model=mmm, idata=idata)
        fit_time = held.compute_incremental_contribution(**kwargs)
        try:
            with model:
                pm.set_data({variable: replacement(original)})

            # A second instance finds the entry stale and rebuilds it once...
            shared = Incrementality(
                model=mmm, idata=idata
            ).compute_incremental_contribution(**kwargs)
            # ...and the held instance then hits the rebuilt entry.
            warm = held.compute_incremental_contribution(**kwargs)
            rebuilds = len(constructed)
            mmm._clear_incrementality_evaluator_cache()
            cold = Incrementality(
                model=mmm, idata=idata
            ).compute_incremental_contribution(**kwargs)
        finally:
            with model:
                pm.set_data({variable: original})
            mmm._clear_incrementality_evaluator_cache()

        xr.testing.assert_allclose(warm, cold)
        xr.testing.assert_allclose(shared, cold)
        assert not np.allclose(warm, fit_time)
        assert rebuilds == 2

    def test_the_constant_data_fingerprint_is_computed_once_per_instance(
        self, simple_fitted_mmm, monkeypatch
    ):
        """``idata`` is fixed for the instance, so two requests hash it once."""
        calls = []
        real = incrementality_module.constant_data_fingerprint

        def counting(idata):
            calls.append(1)
            return real(idata)

        monkeypatch.setattr(
            incrementality_module, "constant_data_fingerprint", counting
        )

        incr = simple_fitted_mmm.incrementality
        incr.compute_incremental_contribution(frequency="all_time")
        incr.compute_incremental_contribution(frequency="all_time")

        assert len(calls) == 1

    def test_a_miss_does_not_rebind_the_posterior_it_was_built_on(
        self, simple_fitted_mmm, monkeypatch
    ):
        """Only a cache hit rebinds the draws; a miss is already conditioned on them."""
        rebinds = []
        real = ConditionedModel.set_posterior

        def counting(self, idata):
            rebinds.append(1)
            return real(self, idata)

        # The model the evaluator wraps, which sees the block loop's rebinds too.
        monkeypatch.setattr(ConditionedModel, "set_posterior", counting)

        incr = simple_fitted_mmm.incrementality
        incr.compute_incremental_contribution(frequency="all_time")
        assert rebinds == []

        incr.compute_incremental_contribution(frequency="all_time")
        assert len(rebinds) == 1

    @pytest.mark.parametrize("entry_point", ["incremental", "marginal"])
    def test_reused_result_matches_a_fresh_build(
        self, simple_fitted_mmm, constructed, entry_point
    ):
        """A reused evaluator matches a cleared-cache build for the call's own seed and draws."""
        mmm = simple_fitted_mmm
        incr = mmm.incrementality

        def call(num_samples, seed):
            kwargs = {
                "frequency": "all_time",
                "num_samples": num_samples,
                "random_state": np.random.default_rng(seed),
            }
            if entry_point == "marginal":
                return incr.marginal_contribution_over_spend(**kwargs)
            return incr.compute_incremental_contribution(**kwargs)

        call(num_samples=50, seed=7)
        assert len(constructed) == 1

        reused = call(num_samples=20, seed=8)
        assert len(constructed) == 1
        assert reused.sizes["draw"] == 20

        mmm._clear_incrementality_evaluator_cache()
        fresh = call(num_samples=20, seed=8)

        xr.testing.assert_allclose(reused, fresh)

    def test_summary_factory_shares_the_cache(self, simple_fitted_mmm, constructed):
        """The summary factory reuses the evaluator mmm.incrementality built."""
        mmm = simple_fitted_mmm
        mmm.incrementality.compute_incremental_contribution(frequency="original")
        assert len(constructed) == 1

        mmm.summary.roas(method="incremental", frequency="original", num_samples=10)

        assert len(constructed) == 1

    def test_a_reordered_posterior_does_not_poison_the_evaluator_cache(
        self, simple_fitted_mmm
    ):
        """A first call from a reordered posterior reads draws in the model's order.

        The evaluator cache key does not include the posterior, so the first
        call's label order used to be the reference for every later call: the
        second call and ``summary.roas`` were wrong without an error.
        """
        mmm = simple_fitted_mmm
        mmm._clear_incrementality_evaluator_cache()
        clean = mmm.incrementality.compute_incremental_contribution(
            frequency="all_time"
        )
        clean_roas = mmm.summary.roas(method="incremental", frequency="all_time")

        mmm._clear_incrementality_evaluator_cache()
        reordered = self._idata_with_reordered_dim(mmm, "channel", [2, 0, 1])
        first = Incrementality(
            model=mmm, idata=reordered
        ).compute_incremental_contribution(frequency="all_time")
        # The second call hits the evaluator the first one built.
        second = mmm.incrementality.compute_incremental_contribution(
            frequency="all_time"
        )
        roas = mmm.summary.roas(method="incremental", frequency="all_time")
        mmm._clear_incrementality_evaluator_cache()

        xr.testing.assert_allclose(first, clean)
        xr.testing.assert_allclose(second, clean)
        pd.testing.assert_frame_equal(roas, clean_roas)

    @pytest.mark.parametrize("dim", ["country", "channel"])
    def test_a_reordered_panel_axis_does_not_poison_the_evaluator_cache(
        self, panel_fitted_mmm, dim
    ):
        """Reversing a panel axis in the first posterior leaves later calls correct."""
        mmm = panel_fitted_mmm
        mmm._clear_incrementality_evaluator_cache()
        clean = mmm.incrementality.compute_incremental_contribution(
            frequency="all_time"
        )

        mmm._clear_incrementality_evaluator_cache()
        labels = mmm.idata["posterior"].to_dataset().indexes[dim]
        reordered = self._idata_with_reordered_dim(
            mmm, dim, list(reversed(range(len(labels))))
        )
        first = Incrementality(
            model=mmm, idata=reordered
        ).compute_incremental_contribution(frequency="all_time")
        second = mmm.incrementality.compute_incremental_contribution(
            frequency="all_time"
        )
        mmm._clear_incrementality_evaluator_cache()

        xr.testing.assert_allclose(first, clean)
        xr.testing.assert_allclose(second, clean)

    def test_closed_form_and_pipeline_share_one_evaluator(
        self, simple_mmm_data, constructed
    ):
        """The closed-form path builds its evaluator through the same cache as the pipeline."""
        mmm = _fit_custom_mmm(
            simple_mmm_data, adstock=GeometricAdstock(l_max=4), adstock_first=False
        )
        kwargs = {"frequency": "monthly"}

        closed = mmm.incrementality.split_incremental_contribution_over_time(
            method="closed_form", **kwargs
        )
        pipeline = mmm.incrementality.split_incremental_contribution_over_time(**kwargs)

        assert len(constructed) == 1
        mmm._clear_incrementality_evaluator_cache()
        fresh = mmm.incrementality.split_incremental_contribution_over_time(**kwargs)
        xr.testing.assert_allclose(pipeline, fresh)
        xr.testing.assert_allclose(closed, pipeline)

    def test_rebuild_clears_the_cache(
        self, simple_fitted_mmm, simple_mmm_data, constructed
    ):
        """build_model drops the compiled evaluators, so the next call compiles again."""
        mmm = simple_fitted_mmm
        mmm.incrementality.compute_incremental_contribution(frequency="all_time")
        mmm.incrementality.compute_incremental_contribution(frequency="all_time")
        assert len(constructed) == 1

        mmm.build_model(simple_mmm_data["X"], simple_mmm_data["y"])
        mmm.incrementality.compute_incremental_contribution(frequency="all_time")

        assert len(constructed) == 2

    def test_deepcopy_drops_the_cache_and_still_computes(
        self, simple_fitted_mmm, constructed
    ):
        """A deep-copied MMM compiles its own evaluator and recomputes the same increments."""
        mmm = simple_fitted_mmm
        result = mmm.incrementality.compute_incremental_contribution(
            frequency="all_time", num_samples=50, random_state=np.random.default_rng(7)
        )
        assert len(constructed) == 1

        clone = copy.deepcopy(mmm)
        cloned = clone.incrementality.compute_incremental_contribution(
            frequency="all_time", num_samples=50, random_state=np.random.default_rng(7)
        )

        assert len(constructed) == 2
        xr.testing.assert_allclose(cloned, result)

    def test_different_data_build_two_evaluators(self, simple_fitted_mmm, constructed):
        """Two Incrementality objects over different data each build their own evaluator."""
        mmm = simple_fitted_mmm
        mmm.incrementality.compute_incremental_contribution(frequency="all_time")
        assert len(constructed) == 1

        other = Incrementality(model=mmm, idata=self._idata_with_offset(mmm, 1))
        other.compute_incremental_contribution(frequency="all_time")

        assert len(constructed) == 2

    def test_relabeled_data_builds_its_own_evaluator(
        self, panel_fitted_mmm, constructed
    ):
        """``constant_data`` with the same values under swapped labels is other data.

        Swapping the ``country`` labels leaves every value array byte for byte
        the same, so only the labels tell the two datasets apart, and the second
        wrapper must not lease the evaluator built for the first.
        """
        mmm = panel_fitted_mmm
        mmm._clear_incrementality_evaluator_cache()
        mmm.incrementality.compute_incremental_contribution(frequency="all_time")
        assert len(constructed) == 1

        relabeled = mmm.idata.copy()
        constant_data = relabeled["constant_data"].to_dataset()
        swapped = constant_data["country"].values[::-1]
        relabeled["constant_data"] = xr.DataTree(
            constant_data.assign_coords(country=swapped)
        )
        Incrementality(model=mmm, idata=relabeled).compute_incremental_contribution(
            frequency="all_time"
        )

        assert len(constructed) == 2

    def test_a_mutation_after_the_first_call_is_still_refused(
        self, funnel_identity_fitted_mmm
    ):
        """A pm.set_data mutation after a cached call makes the next call raise."""
        mmm = funnel_identity_fitted_mmm
        mmm.incrementality.compute_incremental_contribution(frequency="all_time")

        model = mmm.model
        original = model["lf_budget"].get_value(borrow=False).copy()
        try:
            with model:
                pm.set_data({"lf_budget": original + 5.0})
            with pytest.raises(ValueError, match=r"'lf_budget'.*changed since"):
                mmm.incrementality.compute_incremental_contribution(
                    frequency="all_time"
                )
        finally:
            with model:
                pm.set_data({"lf_budget": original})

    def test_the_cached_evaluator_holds_only_the_variables_its_graphs_read(
        self, simple_fitted_mmm, constructed, monkeypatch
    ):
        """A cached evaluator is handed the draws it reads, not the whole subsample.

        The evaluator lives in the MMM's cache for as long as the entry survives,
        so holding the subsample it was conditioned on would pin every large
        deterministic -- ``channel_contribution`` among them -- although the
        graphs are evaluated against it, not from it.  Both the posterior it is
        built on and the one a cache hit rebinds it to are checked.
        """
        mmm = simple_fitted_mmm
        rebound = []
        real = ConditionedModel.set_posterior

        def recording(self, idata):
            rebound.append(idata)
            return real(self, idata)

        monkeypatch.setattr(ConditionedModel, "set_posterior", recording)
        for seed in (3, 4):
            mmm.incrementality.compute_incremental_contribution(
                frequency="all_time",
                num_samples=50,
                random_state=np.random.default_rng(seed),
            )

        assert len(constructed) == 1
        assert len(rebound) == 1
        read = {rv.name for rv in mmm.model.free_RVs} | set(mmm.frozen_deterministics)
        assert "channel_contribution" in mmm.idata.posterior.data_vars
        for held in (constructed[0]["posterior"], rebound[0]):
            assert set(held.data_vars) <= read
            assert "channel_contribution" not in held.data_vars
            assert held.sizes["draw"] == 50

    @pytest.mark.parametrize(
        "adstock",
        [NoAdstock(l_max=1), GeometricAdstock(l_max=4, priors={"alpha": 0.5})],
        ids=["no-adstock", "fixed-alpha"],
    )
    def test_a_graph_that_reads_no_draws_matches_the_oracle(
        self, simple_mmm_data, adstock, constructed
    ):
        """Fixed channel parameters leave the evaluator no posterior variable to read.

        The sample axis then has to come from the posterior itself, both on the
        call that builds the evaluator and on a later call that rebinds it to a
        smaller subsample, and the cached evaluator still pins no draws.
        """

        mmm = MMM(
            channel_columns=["channel_1", "channel_2", "channel_3"],
            date_column="date",
            target_column="target",
            adstock=adstock,
            saturation=NoSaturation(priors={"beta": 2.0}),
        )
        mock_fit(mmm, simple_mmm_data["X"], simple_mmm_data["y"], random_seed=42)
        expected = compute_ground_truth_incremental_by_period(mmm, frequency="all_time")

        result = mmm.incrementality.compute_incremental_contribution(
            frequency="all_time"
        )
        xr.testing.assert_allclose(result, expected, rtol=1e-8)

        incr = mmm.incrementality
        rebound = incr.compute_incremental_contribution(
            frequency="all_time", num_samples=3, random_state=0
        )
        assert rebound.sizes["draw"] == 3
        # No draw enters the media response, so every draw has the same increment.
        np.testing.assert_allclose(
            rebound.values,
            np.broadcast_to(expected.isel(chain=0, draw=0).values, rebound.shape),
            rtol=1e-8,
        )
        assert len(constructed) == 1
        assert not constructed[0]["posterior"].data_vars

    @pytest.mark.parametrize(
        "failing_method",
        ["set_posterior", "evaluate_baseline", "iter_counterfactual"],
    )
    def test_a_failed_call_returns_the_evaluator_to_the_cache(
        self, simple_fitted_mmm, monkeypatch, failing_method, constructed
    ):
        """The lease ends in a ``finally``, so a raising call leaves a warm cache.

        The call after the failure is a hit: nothing is compiled again.
        """
        mmm = simple_fitted_mmm
        incr = mmm.incrementality
        # Warm the cache, so the failing call below is a hit that rebinds.
        expected = incr.compute_incremental_contribution(frequency="all_time")

        def failing(*args, **kwargs):
            raise RuntimeError("evaluation failed")

        with monkeypatch.context() as patch:
            patch.setattr(CounterfactualEvaluator, failing_method, failing)
            with pytest.raises(RuntimeError, match="evaluation failed"):
                incr.compute_incremental_contribution(frequency="all_time")

        result = incr.compute_incremental_contribution(frequency="all_time")

        assert len(constructed) == 1
        xr.testing.assert_allclose(result, expected)


@pytest.fixture
def quick_thread_switching():
    """Make the GIL change hands often, so calls issued together interleave.

    A call on a mock-fit model is short enough to finish inside a default 5 ms
    slice, which would let a concurrency test pass because of the scheduler
    rather than because the calls do not share an evaluator.  The interval is
    global to the process, so it is restored.
    """
    previous = sys.getswitchinterval()
    sys.setswitchinterval(1e-4)
    try:
        yield
    finally:
        sys.setswitchinterval(previous)


class TestConcurrentCalls:
    """Several threads calling incrementality on one fitted MMM at the same time."""

    @staticmethod
    def _increment(mmm, seed, num_samples):
        """One call's total incremental contribution, as a plain number."""
        return float(
            mmm.incrementality.compute_incremental_contribution(
                frequency="monthly", num_samples=num_samples, random_state=seed
            ).sum()
        )

    @pytest.mark.parametrize(
        "requests",
        [
            [(seed, 50) for seed in range(8)],
            [(seed, num_samples) for seed in range(6) for num_samples in (20, 50)],
        ],
        ids=["same-num-samples", "mixed-num-samples"],
    )
    def test_threaded_calls_return_their_own_numbers(
        self, simple_fitted_mmm, quick_thread_switching, requests
    ):
        """A call in a thread pool returns the value it returns when run alone."""
        mmm = simple_fitted_mmm
        expected = {request: self._increment(mmm, *request) for request in requests}

        with ThreadPoolExecutor(max_workers=4) as pool:
            futures = {
                request: pool.submit(self._increment, mmm, *request)
                for request in requests
            }
            results = {request: future.result() for request, future in futures.items()}

        for request, result in results.items():
            np.testing.assert_allclose(result, expected[request], rtol=1e-8)
