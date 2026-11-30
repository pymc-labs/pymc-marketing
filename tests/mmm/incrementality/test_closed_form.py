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
"""The ``method="closed_form"`` route."""

import json
import logging
import math

import numpy as np
import pandas as pd
import pymc as pm
import pytest
import xarray as xr
from pymc_extras.prior import Prior

from pymc_marketing.mmm import (
    MMM,
    BinomialAdstock,
    DelayedAdstock,
    GeometricAdstock,
    HillSaturation,
    HillSaturationSigmoid,
    InverseScaledLogisticSaturation,
    LogisticSaturation,
    LogSaturation,
    MichaelisMentenSaturation,
    NoAdstock,
    NoSaturation,
    RootSaturation,
    TanhSaturation,
    TanhSaturationBaselined,
    WeibullCDFAdstock,
    WeibullPDFAdstock,
)
from pymc_marketing.mmm.counterfactual import CounterfactualEvaluator
from pymc_marketing.mmm.incrementality import kernel as kernel_module
from pymc_marketing.mmm.incrementality.closed_form import _saturated_media
from pymc_marketing.mmm.incrementality.kernel import (
    _adstock_kernel,
    _adstock_parameters,
)
from tests.mmm.conftest import mock_fit
from tests.mmm.incrementality.conftest import (
    _fit_custom_mmm,
    _fit_with_saturation,
    _two_relabeled_chains,
    forbid_evaluation,
)


def _assert_same_matrix(closed, pipeline):
    """The closed form is the pipeline's matrix: entries, layout, labels, attributes."""
    assert closed.dims == pipeline.dims
    xr.testing.assert_allclose(closed, pipeline, rtol=1e-9, atol=1e-9)
    for name in (
        "spend_date",
        "realization_date",
        "period_start",
        "observed",
        "complete",
    ):
        assert (name in closed.coords) == (name in pipeline.coords)
        if name in closed.coords:
            np.testing.assert_array_equal(
                closed.coords[name].values, pipeline.coords[name].values
            )
    assert closed.attrs["method"] == "closed_form"
    assert pipeline.attrs["method"] == "pipeline"
    assert closed.attrs.get("effective_horizon") == pipeline.attrs.get(
        "effective_horizon"
    )
    for key in ("assumptions", "warnings"):
        assert json.loads(closed.attrs[key]) == json.loads(pipeline.attrs[key])
    # The closed form only covers models separable by cohort, never the share rule.
    rule = json.loads(closed.attrs["assumptions"]).get("allocation_rule")
    assert rule in (None, "separable_cohorts")


@pytest.fixture(scope="module")
def separable_fit():
    """Fit each saturation-first model once per module, for read-only parity tests.

    The parity tests parametrize over frequencies and estimands on the same few
    models, and only read from them, so refitting per case only costs time.
    The data are those of ``simple_mmm_data``.
    """
    from tests.mmm.conftest import SIMPLE_MMM_DATA_KWARGS, _make_mmm_data

    data = _make_mmm_data(**SIMPLE_MMM_DATA_KWARGS)
    fitted: dict[str, MMM] = {}

    def fit(adstock):
        key = repr(adstock)
        if key not in fitted:
            fitted[key] = _fit_custom_mmm(data, adstock=adstock, adstock_first=False)
        return fitted[key]

    return fit


@pytest.fixture
def panel_adstock_last_fitted_mmm(panel_mmm_data):
    """A panel model, hierarchical priors, with saturation before the adstock."""
    from pymc_marketing.special_priors import LogNormalPrior

    X = panel_mmm_data["X"].copy()
    for column in ("channel_1", "channel_2"):
        X[column] = X[column].astype(float)
    mmm = MMM(
        channel_columns=["channel_1", "channel_2"],
        date_column="date",
        target_column="target",
        dims=("country",),
        control_columns=None,
        adstock=GeometricAdstock(
            priors={
                "alpha": Prior("Beta", alpha=2, beta=5, dims=("country", "channel"))
            },
            l_max=5,
        ),
        saturation=LogisticSaturation(
            priors={
                "beta": LogNormalPrior(
                    mean=Prior("Gamma", mu=0.25, sigma=0.10, dims="channel"),
                    std=Prior("Exponential", scale=0.10, dims="channel"),
                    dims=("channel", "country"),
                    centered=False,
                ),
                "lam": Prior("Gamma", mu=0.5, sigma=0.25, dims="channel"),
            }
        ),
        adstock_first=False,
    )
    mock_fit(mmm, X, panel_mmm_data["y"], random_seed=1)
    return mmm


class TestClosedFormMatrix:
    """``method="closed_form"`` builds the pipeline's matrix without evaluating a period.

    With saturation first a cohort's entry on lag ``l`` is ``w_l * beta * g(x_s)``,
    so the pipeline's zero-out per period and the kernel times the saturated
    spend must agree entry for entry, in both estimands.
    """

    @staticmethod
    def _both(mmm, **kwargs):
        kwargs.setdefault("frequency", "original")
        pipeline = mmm.incrementality.split_incremental_contribution_over_time(**kwargs)
        closed = mmm.incrementality.split_incremental_contribution_over_time(
            method="closed_form", **kwargs
        )
        return closed, pipeline

    @pytest.mark.parametrize(
        "adstock, frequency, estimand",
        [
            pytest.param(
                adstock, frequency, estimand, id=f"{name}-{frequency}-{estimand}"
            )
            for name, adstock in (
                ("geometric", GeometricAdstock(l_max=4)),
                ("delayed", DelayedAdstock(l_max=5)),
                ("weibull-pdf", WeibullPDFAdstock(l_max=5)),
            )
            for frequency in ("original", "monthly", "all_time")
            for estimand in ("counterfactual", "allocation")
        ]
        + [
            # The unnormalized kernel follows the same paths as the normalized
            # one, so it is kept once per frequency and once per estimand.
            pytest.param(
                GeometricAdstock(l_max=6, normalize=False),
                frequency,
                estimand,
                id=f"geometric-unnormalized-{frequency}-{estimand}",
            )
            for frequency, estimand in (
                ("original", "counterfactual"),
                ("monthly", "allocation"),
                ("all_time", "counterfactual"),
            )
        ],
    )
    def test_it_is_the_pipeline_matrix(
        self, separable_fit, adstock, frequency, estimand
    ):
        mmm = separable_fit(adstock)

        closed, pipeline = self._both(mmm, frequency=frequency, estimand=estimand)

        _assert_same_matrix(closed, pipeline)

    @pytest.mark.parametrize(
        "frequency, kwargs",
        [
            ("original", {"start_date": "2023-02-05", "end_date": "2023-02-26"}),
            # A first period that starts inside its month, clamped to the start.
            ("monthly", {"start_date": "2023-01-15"}),
        ],
    )
    @pytest.mark.parametrize("estimand", ["counterfactual", "allocation"])
    def test_a_subset_of_rows_keeps_its_layout(
        self, simple_mmm_data, estimand, frequency, kwargs
    ):
        mmm = _fit_custom_mmm(
            simple_mmm_data, adstock=GeometricAdstock(l_max=4), adstock_first=False
        )

        closed, pipeline = self._both(
            mmm, estimand=estimand, frequency=frequency, **kwargs
        )

        _assert_same_matrix(closed, pipeline)

    @pytest.mark.parametrize("estimand", ["counterfactual", "allocation"])
    def test_weekly_rows_on_monthly_data(self, monthly_mmm_data, estimand):
        """Most periods hold no fitted date: their rows are zero, and complete."""
        mmm = _fit_custom_mmm(
            monthly_mmm_data, adstock=GeometricAdstock(l_max=4), adstock_first=False
        )

        closed, pipeline = self._both(mmm, frequency="weekly", estimand=estimand)

        _assert_same_matrix(closed, pipeline)

    @pytest.mark.parametrize("estimand", ["counterfactual", "allocation"])
    @pytest.mark.parametrize("frequency", ["original", "monthly"])
    def test_a_panel_with_hierarchical_priors(
        self, panel_adstock_last_fitted_mmm, frequency, estimand
    ):
        closed, pipeline = self._both(
            panel_adstock_last_fitted_mmm, frequency=frequency, estimand=estimand
        )

        _assert_same_matrix(closed, pipeline)
        assert "country" in closed.dims

    @pytest.mark.parametrize("estimand", ["counterfactual", "allocation"])
    def test_a_subsample_takes_the_same_draws(self, simple_mmm_data, estimand):
        """A fresh ``Generator`` at one seed per route gives each the same rows."""
        mmm = _fit_custom_mmm(
            simple_mmm_data, adstock=GeometricAdstock(l_max=4), adstock_first=False
        )

        pipeline = mmm.incrementality.split_incremental_contribution_over_time(
            frequency="monthly",
            estimand=estimand,
            num_samples=7,
            random_state=np.random.default_rng(3),
        )
        closed = mmm.incrementality.split_incremental_contribution_over_time(
            frequency="monthly",
            estimand=estimand,
            method="closed_form",
            num_samples=7,
            random_state=np.random.default_rng(3),
        )

        assert closed.sizes["draw"] == 7
        _assert_same_matrix(closed, pipeline)

    @pytest.mark.parametrize(
        ("split", "method", "estimand"),
        [
            ("over_time", "closed_form", "counterfactual"),
            ("over_time", "closed_form", "allocation"),
            ("over_time", "pipeline", "allocation"),
            ("current_future", "closed_form", None),
        ],
    )
    def test_a_subsample_lines_up_with_the_posterior_by_label(
        self, simple_mmm_data, split, method, estimand
    ):
        """The kernel and saturated spend are paired with the draws by label."""
        mmm = _two_relabeled_chains(
            _fit_custom_mmm(
                simple_mmm_data, adstock=GeometricAdstock(l_max=4), adstock_first=False
            )
        )

        incrementality = mmm.incrementality
        kwargs = {"frequency": "monthly", "method": method}
        if split == "over_time":
            call = incrementality.split_incremental_contribution_over_time
            kwargs["estimand"] = estimand
        else:
            call = incrementality.split_incremental_contribution_current_future
        full = call(**kwargs)
        subset = call(**kwargs, num_samples=11, random_state=3)

        np.testing.assert_array_equal(subset["chain"], [7, 9])
        assert subset.sizes["draw"] == math.ceil(11 / 2)
        xr.testing.assert_allclose(
            subset, full.sel(chain=subset.chain, draw=subset.draw), rtol=1e-9
        )

    @pytest.mark.parametrize("method", ["closed_form", "pipeline"])
    def test_a_subsample_of_a_posterior_without_labels_keeps_their_positions(
        self, simple_mmm_data, method
    ):
        """Without ``chain``/``draw`` coordinates, the positions are the labels."""
        mmm = _fit_custom_mmm(
            simple_mmm_data, adstock=GeometricAdstock(l_max=4), adstock_first=False
        )
        mmm.idata["posterior"] = mmm.idata.posterior.dataset.drop_vars(
            ["chain", "draw"]
        )

        call = mmm.incrementality.split_incremental_contribution_over_time
        full = call(frequency="monthly", method=method)
        subset = call(frequency="monthly", method=method, num_samples=4, random_state=0)

        xr.testing.assert_allclose(
            subset, full.sel(chain=subset.chain, draw=subset.draw), rtol=1e-9
        )

    @pytest.mark.parametrize("method", ["closed_form", "pipeline"])
    @pytest.mark.parametrize("num_samples", [None, 4])
    def test_refuses_repeated_draw_labels(self, simple_mmm_data, method, num_samples):
        """Two runs concatenated along ``draw`` cannot be matched by label."""
        mmm = _fit_custom_mmm(
            simple_mmm_data, adstock=GeometricAdstock(l_max=4), adstock_first=False
        )
        posterior = mmm.idata.posterior.dataset
        mmm.idata["posterior"] = xr.concat([posterior, posterior], dim="draw")

        with pytest.raises(ValueError, match="'draw' labels are not unique"):
            mmm.incrementality.split_incremental_contribution_over_time(
                frequency="monthly",
                method=method,
                num_samples=num_samples,
                random_state=0,
            )

    def test_no_period_is_evaluated(self, simple_mmm_data, monkeypatch):
        """The pipeline evaluates every period's scenario; the closed form none."""
        mmm = _fit_custom_mmm(
            simple_mmm_data, adstock=GeometricAdstock(l_max=4), adstock_first=False
        )
        calls = {"n": 0}
        original = CounterfactualEvaluator.iter_counterfactual

        def counted(self, *args, **kwargs):
            calls["n"] += 1
            return original(self, *args, **kwargs)

        monkeypatch.setattr(CounterfactualEvaluator, "iter_counterfactual", counted)

        mmm.incrementality.split_incremental_contribution_over_time(
            frequency="monthly", method="closed_form"
        )
        assert calls["n"] == 0

        mmm.incrementality.split_incremental_contribution_over_time(frequency="monthly")
        assert calls["n"] == 1

    def test_the_kernel_and_the_saturated_spend_rebuild_the_contribution(
        self, simple_mmm_data
    ):
        """``channel_contribution = sum_l w_l V_{t-l}``: what the closed form rests on."""
        mmm = _fit_custom_mmm(
            simple_mmm_data, adstock=GeometricAdstock(l_max=4), adstock_first=False
        )
        incrementality = mmm.incrementality
        posterior = mmm.idata.posterior.dataset

        saturated = _saturated_media(incrementality, posterior, 0.0)
        saturated = saturated * float(mmm.data.get_target_scale())
        weights = _adstock_kernel(incrementality, posterior, divides=False)
        rebuilt = sum(kernel_module._adstock_terms(weights, saturated))

        stored = posterior["channel_contribution_original_scale"]
        np.testing.assert_allclose(
            rebuilt.transpose(*stored.dims).values, stored.values, rtol=1e-9, atol=1e-9
        )


def _assert_same_split(closed, pipeline):
    """The closed form's current/future split is the pipeline's, ``NaN`` for ``NaN``."""
    assert closed.current.dims == pipeline.current.dims
    assert set(closed.data_vars) == set(pipeline.data_vars)
    for name in pipeline.data_vars:
        np.testing.assert_array_equal(
            closed[name].isnull().values, pipeline[name].isnull().values
        )
        xr.testing.assert_allclose(closed[name], pipeline[name], rtol=1e-9, atol=1e-9)
    for name in ("spend_date", "period_start", "complete"):
        assert (name in closed.coords) == (name in pipeline.coords)
        if name in closed.coords:
            np.testing.assert_array_equal(
                closed.coords[name].values, pipeline.coords[name].values
            )
    assert closed.attrs["method"] == "closed_form"
    assert pipeline.attrs["method"] == "pipeline"
    assert closed.attrs["horizon"] == pipeline.attrs["horizon"]
    assert closed.attrs.get("effective_horizon") == pipeline.attrs.get(
        "effective_horizon"
    )
    for key in ("assumptions", "warnings"):
        assert json.loads(closed.attrs[key]) == json.loads(pipeline.attrs[key])


class TestClosedFormCurrentFuture:
    """``split_incremental_contribution_current_future(method="closed_form")``.

    The split without a period-by-date matrix: each date puts ``V_s * W * C(m)``
    into current, where ``C`` is the share of the kernel within the ``m`` lags
    left in the period, and the rest into future.
    """

    @staticmethod
    def _both(mmm, **kwargs):
        pipeline = mmm.incrementality.split_incremental_contribution_current_future(
            **kwargs
        )
        closed = mmm.incrementality.split_incremental_contribution_current_future(
            method="closed_form", **kwargs
        )
        return closed, pipeline

    @pytest.mark.parametrize(
        "frequency, horizon",
        [
            ("original", None),
            ("original", 1),
            ("original", 3),
            ("monthly", None),
            ("quarterly", None),
            ("all_time", None),
        ],
    )
    @pytest.mark.parametrize(
        "adstock",
        [
            GeometricAdstock(l_max=4),
            GeometricAdstock(l_max=6, normalize=False),
            DelayedAdstock(l_max=5),
            WeibullPDFAdstock(l_max=5),
        ],
        ids=["geometric", "geometric-unnormalized", "delayed", "weibull-pdf"],
    )
    def test_it_is_the_pipeline_split(self, separable_fit, adstock, frequency, horizon):
        if horizon is not None and horizon > adstock.l_max - 1:
            pytest.skip("past this kernel")
        mmm = separable_fit(adstock)

        closed, pipeline = self._both(mmm, frequency=frequency, horizon=horizon)

        _assert_same_split(closed, pipeline)

    def test_the_last_periods_are_cut_by_the_data(self, simple_mmm_data):
        """``complete`` and the ``NaN`` of the cut periods are the pipeline's."""
        mmm = _fit_custom_mmm(
            simple_mmm_data, adstock=GeometricAdstock(l_max=4), adstock_first=False
        )

        closed, pipeline = self._both(mmm, frequency="original", horizon=2)

        assert not closed.complete.all()
        assert closed.future.isnull().any()
        assert closed.current.isnull().any()
        _assert_same_split(closed, pipeline)

    @pytest.mark.parametrize(
        "frequency, kwargs",
        [
            ("original", {"end_date": "2023-02-19"}),
            ("original", {"start_date": "2023-02-05", "end_date": "2023-02-26"}),
            ("monthly", {"end_date": "2023-02-28"}),
            # A first period that starts inside its month, clamped to the start.
            ("monthly", {"start_date": "2023-01-15"}),
        ],
    )
    def test_a_subset_of_rows(self, simple_mmm_data, frequency, kwargs):
        mmm = _fit_custom_mmm(
            simple_mmm_data, adstock=GeometricAdstock(l_max=4), adstock_first=False
        )

        closed, pipeline = self._both(mmm, frequency=frequency, **kwargs)

        _assert_same_split(closed, pipeline)

    def test_an_unnormalized_kernel_splits_the_whole_increment(self, simple_mmm_data):
        """With ``normalize=False``, current plus future is still the period's value.

        The share is divided by the kernel's own total, which is what makes it a
        share; were it not, current plus future would miss
        ``compute_incremental_contribution`` by that total.
        """
        mmm = _fit_custom_mmm(
            simple_mmm_data,
            adstock=GeometricAdstock(l_max=6, normalize=False),
            adstock_first=False,
        )
        incrementality = mmm.incrementality

        split = incrementality.split_incremental_contribution_current_future(
            frequency="monthly", method="closed_form"
        )
        totals = incrementality.compute_incremental_contribution(frequency="monthly")

        complete = split.sel(spend_date=split.complete)
        expected = totals.rename(date="spend_date").sel(spend_date=complete.spend_date)
        np.testing.assert_allclose(
            (complete.current + complete.future).transpose(*expected.dims).values,
            expected.values,
            rtol=1e-9,
        )

    @pytest.mark.parametrize("frequency", ["original", "weekly", "quarterly"])
    def test_monthly_data_at_finer_and_coarser_frequencies(
        self, monthly_mmm_data, frequency
    ):
        """Most weekly periods hold no fitted date: zero, and complete."""
        mmm = _fit_custom_mmm(
            monthly_mmm_data, adstock=GeometricAdstock(l_max=4), adstock_first=False
        )

        closed, pipeline = self._both(mmm, frequency=frequency)

        _assert_same_split(closed, pipeline)

    def test_a_period_without_fitted_dates_is_zero_whatever_the_rounding(
        self, monthly_mmm_data, monkeypatch
    ):
        """A weekly period between two monthly dates scales no spend: its current and
        future are exactly zero and its future share NaN, as in the closed form.

        The pipeline subtracts a baseline evaluated on the full date axis from one
        evaluated on the period's window.  The two agree to rounding, not always to
        the bit, which a baseline one ulp off stands in for.  Current is zero either
        way, since such a period's window holds no date of its own; it is future
        that would be a residue, and its share 1.0.
        """
        evaluate = CounterfactualEvaluator.evaluate_baseline
        nudged = []

        def one_ulp_up(self, *args, **kwargs):
            nudged.append(True)
            return {
                name: np.nextafter(values, np.inf)
                for name, values in evaluate(self, *args, **kwargs).items()
            }

        monkeypatch.setattr(CounterfactualEvaluator, "evaluate_baseline", one_ulp_up)
        mmm = _fit_custom_mmm(
            monthly_mmm_data, adstock=GeometricAdstock(l_max=4), adstock_first=False
        )

        closed, pipeline = self._both(mmm, frequency="weekly")

        assert nudged

        fitted = pd.DatetimeIndex(monthly_mmm_data["X"]["date"])
        empty = np.array(
            [
                not ((fitted >= start) & (fitted <= end)).any()
                for start, end in zip(
                    pipeline.period_start.values,
                    pipeline.spend_date.values,
                    strict=True,
                )
            ]
        )
        assert empty.sum() > empty.size / 2
        quiet = pipeline.isel(spend_date=empty)
        assert (quiet.current == 0.0).all()
        assert (quiet.future == 0.0).all()
        assert quiet.future_share.isnull().all()
        _assert_same_split(closed, pipeline)

    @pytest.mark.parametrize("frequency", ["original", "monthly"])
    def test_a_panel_with_hierarchical_priors(
        self, panel_adstock_last_fitted_mmm, frequency
    ):
        closed, pipeline = self._both(
            panel_adstock_last_fitted_mmm, frequency=frequency
        )

        _assert_same_split(closed, pipeline)
        assert "country" in closed.current.dims

    def test_a_subsample_takes_the_same_draws(self, simple_mmm_data):
        mmm = _fit_custom_mmm(
            simple_mmm_data, adstock=GeometricAdstock(l_max=4), adstock_first=False
        )
        incrementality = mmm.incrementality

        pipeline = incrementality.split_incremental_contribution_current_future(
            frequency="monthly", num_samples=7, random_state=np.random.default_rng(3)
        )
        closed = incrementality.split_incremental_contribution_current_future(
            frequency="monthly",
            method="closed_form",
            num_samples=7,
            random_state=np.random.default_rng(3),
        )

        assert closed.sizes["draw"] == 7
        _assert_same_split(closed, pipeline)

    @pytest.mark.parametrize("horizon", [0, 1, 2])
    def test_a_fixed_window_is_the_cumulative_weight_of_the_row_total(
        self, simple_mmm_data, horizon
    ):
        """``current = C(horizon) * (current + future)`` on a complete row.

        Shortcut B: at the original frequency the share that lands within the
        window is one constant per draw and channel, the adstock's
        ``cumulative_weights``, whatever the spend.
        """
        mmm = _fit_custom_mmm(
            simple_mmm_data, adstock=GeometricAdstock(l_max=6), adstock_first=False
        )

        closed = mmm.incrementality.split_incremental_contribution_current_future(
            frequency="original", horizon=horizon, method="closed_form"
        )
        complete = closed.sel(spend_date=closed.complete)
        share = mmm.adstock.cumulative_weights(
            _adstock_parameters(mmm.incrementality, mmm.idata.posterior.dataset),
            horizon,
            progressbar=False,
        )

        assert complete.sizes["spend_date"] > 0
        np.testing.assert_allclose(
            complete.current.values,
            (share * (complete.current + complete.future))
            .transpose(*complete.current.dims)
            .values,
            rtol=1e-9,
        )

    def test_the_product_is_formed_draw_by_draw(self, simple_mmm_data):
        """``E[C] E[total] != E[C * total]``, and the split follows the second.

        The share and the row total are both functions of the same draws, so
        multiplying their summaries would give a different, wrong number.
        """
        adstock = GeometricAdstock(
            l_max=8, priors={"alpha": Prior("Beta", alpha=1, beta=1, dims="channel")}
        )
        mmm = _fit_custom_mmm(simple_mmm_data, adstock=adstock, adstock_first=False)

        closed = mmm.incrementality.split_incremental_contribution_current_future(
            frequency="original", method="closed_form"
        )
        row = closed.sel(spend_date=closed.complete).isel(spend_date=3, channel=0)
        share = adstock.cumulative_weights(
            mmm.idata.posterior.dataset, 0, progressbar=False
        ).isel(channel=0)
        total = row.current + row.future

        per_draw = float((share * total).mean())
        of_means = float(share.mean() * total.mean())

        np.testing.assert_allclose(float(row.current.mean()), per_draw, rtol=1e-9)
        assert abs(per_draw - of_means) > 1e-3 * abs(per_draw)

    @pytest.mark.parametrize(
        "method_name",
        [
            "split_incremental_contribution_over_time",
            "split_incremental_contribution_current_future",
        ],
    )
    def test_the_posterior_is_sampled_once_per_transformation(
        self, adstock_last_fitted_mmm, monkeypatch, method_name
    ):
        """One run for the saturation, one for the kernel, on either route."""
        calls = {"n": 0}
        original = pm.sample_posterior_predictive

        def counted(*args, **kwargs):
            calls["n"] += 1
            return original(*args, **kwargs)

        monkeypatch.setattr(pm, "sample_posterior_predictive", counted)

        getattr(adstock_last_fitted_mmm.incrementality, method_name)(
            frequency="monthly", method="closed_form"
        )

        assert calls["n"] == 2

    def test_sampling_the_kernel_logs_nothing(self, adstock_last_fitted_mmm, caplog):
        """No ``Sampling: []`` line from the kernel or the saturation."""
        with caplog.at_level(logging.INFO):
            adstock_last_fitted_mmm.incrementality.split_incremental_contribution_current_future(
                frequency="monthly", method="closed_form"
            )

        assert not any(r.getMessage().startswith("Sampling") for r in caplog.records)

    def test_no_period_is_evaluated(self, simple_mmm_data, monkeypatch):
        mmm = _fit_custom_mmm(
            simple_mmm_data, adstock=GeometricAdstock(l_max=4), adstock_first=False
        )
        forbid_evaluation(monkeypatch)

        split = mmm.incrementality.split_incremental_contribution_current_future(
            frequency="monthly", method="closed_form"
        )

        assert split.attrs["method"] == "closed_form"

    def test_an_unknown_method_raises(self, adstock_last_fitted_mmm):
        with pytest.raises(ValueError, match="method must be"):
            adstock_last_fitted_mmm.incrementality.split_incremental_contribution_current_future(
                frequency="monthly", method="exact"
            )

    @pytest.mark.parametrize(
        "kwargs, match",
        [
            ({"horizon": 4}, r"horizon must be in 0\.\.3"),
            ({"horizon": 1, "frequency": "monthly"}, "frequency='original'"),
        ],
    )
    def test_a_horizon_the_split_cannot_use_raises_before_evaluating(
        self, adstock_last_fitted_mmm, monkeypatch, kwargs, match
    ):
        forbid_evaluation(monkeypatch)

        with pytest.raises(ValueError, match=match):
            adstock_last_fitted_mmm.incrementality.split_incremental_contribution_current_future(
                **{"frequency": "original", **kwargs}, method="closed_form"
            )

    def test_adstock_first_is_refused(self, simple_fitted_mmm, monkeypatch):
        forbid_evaluation(monkeypatch)

        # The split has no estimand, so the message must not suggest one.
        with pytest.raises(
            NotImplementedError, match=r"adstock_first=False(?!.*estimand=)"
        ):
            simple_fitted_mmm.incrementality.split_incremental_contribution_current_future(
                frequency="monthly", method="closed_form"
            )

    def test_a_saturation_that_carries_spend_past_the_kernel_is_refused(
        self, simple_mmm_data, monkeypatch
    ):
        from tests.mmm.conftest import CarryoverSaturation

        mmm = _fit_with_saturation(
            simple_mmm_data,
            CarryoverSaturation(),
            adstock=GeometricAdstock(l_max=3),
            adstock_first=False,
        )
        forbid_evaluation(monkeypatch)

        with pytest.raises(
            NotImplementedError,
            match=r"^method='closed_form'.*moves the response up to",
        ):
            mmm.incrementality.split_incremental_contribution_current_future(
                frequency="monthly", method="closed_form"
            )


class TestClosedFormCoverage:
    """Built-in transforms and edge cases the parity classes above leave out."""

    @staticmethod
    def _assert_both_routes_agree(mmm, frequency, **kwargs):
        incrementality = mmm.incrementality
        _assert_same_matrix(
            incrementality.split_incremental_contribution_over_time(
                frequency=frequency, method="closed_form", **kwargs
            ),
            incrementality.split_incremental_contribution_over_time(
                frequency=frequency, **kwargs
            ),
        )
        _assert_same_split(
            incrementality.split_incremental_contribution_current_future(
                frequency=frequency, method="closed_form", **kwargs
            ),
            incrementality.split_incremental_contribution_current_future(
                frequency=frequency, **kwargs
            ),
        )

    @pytest.mark.parametrize("frequency", ["original", "monthly"])
    def test_a_saturation_with_a_value_at_zero_spend(self, simple_mmm_data, frequency):
        """The increment is ``g(x) - g(0)``, not ``g(x)``, as zeroing the spend gives."""
        from tests.mmm.conftest import OffsetSaturation

        mmm = _fit_with_saturation(
            simple_mmm_data,
            OffsetSaturation(),
            adstock=GeometricAdstock(l_max=4),
            adstock_first=False,
        )

        self._assert_both_routes_agree(mmm, frequency)

    @pytest.mark.parametrize("factor", [0.5, 1.5])
    @pytest.mark.parametrize("offset", [False, True], ids=["logistic", "offset"])
    def test_a_spend_factor_other_than_zero(self, simple_mmm_data, offset, factor):
        """``g(x) - g(f x)``, signed as the pipeline signs it on either side of 1."""
        from tests.mmm.conftest import OffsetSaturation

        mmm = _fit_with_saturation(
            simple_mmm_data,
            OffsetSaturation() if offset else LogisticSaturation(),
            adstock=GeometricAdstock(l_max=4),
            adstock_first=False,
        )

        self._assert_both_routes_agree(
            mmm, "monthly", counterfactual_spend_factor=factor
        )

    @pytest.mark.parametrize(
        "adstock, saturation",
        [
            (BinomialAdstock(l_max=4), LogisticSaturation()),
            (WeibullCDFAdstock(l_max=5), LogisticSaturation()),
            (GeometricAdstock(l_max=4), MichaelisMentenSaturation()),
            (GeometricAdstock(l_max=4), TanhSaturation()),
            (GeometricAdstock(l_max=4), HillSaturation()),
            (GeometricAdstock(l_max=4), HillSaturationSigmoid()),
            (GeometricAdstock(l_max=4), InverseScaledLogisticSaturation()),
            (GeometricAdstock(l_max=4), TanhSaturationBaselined()),
            # requires_unscaled_input: channel_scale is forced to 1, the scaling
            # the closed form mirrors from the model.
            (GeometricAdstock(l_max=4), LogSaturation()),
        ],
        ids=[
            "binomial",
            "weibull-cdf",
            "michaelis-menten",
            "tanh",
            "hill",
            "hill-sigmoid",
            "inverse-scaled-logistic",
            "tanh-baselined",
            "log",
        ],
    )
    def test_other_built_in_transforms(self, simple_mmm_data, adstock, saturation):
        mmm = _fit_with_saturation(
            simple_mmm_data, saturation, adstock=adstock, adstock_first=False
        )

        self._assert_both_routes_agree(mmm, "monthly")

    @pytest.mark.parametrize(
        "adstock",
        [GeometricAdstock(l_max=1), NoAdstock(l_max=1)],
        ids=["geometric-l_max-1", "no-adstock"],
    )
    def test_a_single_weight_kernel_is_all_current(self, simple_mmm_data, adstock):
        """No reach past the spend date: a diagonal matrix and no future."""
        mmm = _fit_with_saturation(
            simple_mmm_data, LogisticSaturation(), adstock=adstock, adstock_first=False
        )

        self._assert_both_routes_agree(mmm, "original")
        split = mmm.incrementality.split_incremental_contribution_current_future(
            frequency="original", method="closed_form"
        )
        assert float(abs(split.future).max()) == 0.0
        assert bool(split.complete.all())

    @pytest.mark.parametrize(
        "saturation",
        [NoSaturation(), RootSaturation(priors={"alpha": 1.0})],
        ids=["no-saturation", "root-alpha-1"],
    )
    def test_a_linear_response_makes_the_estimands_one(
        self, simple_mmm_data, saturation
    ):
        """Linear in spend, zeroing a cohort and splitting by shares agree."""
        mmm = _fit_with_saturation(
            simple_mmm_data,
            saturation,
            adstock=GeometricAdstock(l_max=4),
            adstock_first=False,
        )
        incrementality = mmm.incrementality

        self._assert_both_routes_agree(mmm, "original")
        allocation = incrementality.split_incremental_contribution_over_time(
            frequency="original", estimand="allocation", method="closed_form"
        )
        counterfactual = incrementality.split_incremental_contribution_over_time(
            frequency="original", method="closed_form"
        ).sel(realization_date=allocation.realization_date)
        np.testing.assert_allclose(
            counterfactual.values, allocation.values, rtol=1e-12, atol=1e-12
        )

    def test_a_channel_without_spend(self, simple_mmm_data):
        """A zero channel_scale gives a non-finite ratio, taken as no spend."""
        X = simple_mmm_data["X"].copy()
        X["channel_3"] = 0.0
        mmm = _fit_with_saturation(
            {"X": X, "y": simple_mmm_data["y"]},
            LogisticSaturation(),
            adstock=GeometricAdstock(l_max=4),
            adstock_first=False,
        )

        self._assert_both_routes_agree(mmm, "monthly")

    def test_a_target_scale_per_country(self, panel_mmm_data):
        """The original-scale factor is a DataArray over ``country``."""

        X = panel_mmm_data["X"].copy()
        for column in ("channel_1", "channel_2"):
            X[column] = X[column].astype(float)
        mmm = MMM(
            channel_columns=["channel_1", "channel_2"],
            date_column="date",
            target_column="target",
            dims=("country",),
            control_columns=None,
            adstock=GeometricAdstock(l_max=4),
            saturation=LogisticSaturation(),
            adstock_first=False,
            scaling={
                "target": {"method": "max", "dims": ()},
                "channel": {"method": "max", "dims": ()},
            },
        )
        mock_fit(mmm, X, panel_mmm_data["y"], random_seed=1)
        assert mmm.data.get_target_scale().sizes == {"country": 2}

        self._assert_both_routes_agree(mmm, "original")
