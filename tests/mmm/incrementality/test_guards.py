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
"""What the closed-form route refuses."""

import json

import pytest

from pymc_marketing.mmm import GeometricAdstock, LogisticSaturation
from tests.mmm.incrementality.conftest import (
    DoubledGeometric,
    _fit_custom_mmm,
    _fit_with_saturation,
    forbid_evaluation,
)


class TestClosedFormProbeGuards:
    """What only the spend probe can see is refused after it, before any period."""

    @staticmethod
    def _closed_form(mmm):
        return mmm.incrementality.split_incremental_contribution_over_time(
            frequency="monthly", method="closed_form"
        )

    @pytest.fixture(autouse=True)
    def _nothing_is_evaluated(self, monkeypatch):
        forbid_evaluation(monkeypatch)

    def test_a_saturation_that_carries_spend_past_the_kernel_is_refused(
        self, simple_mmm_data
    ):
        from tests.mmm.conftest import CarryoverSaturation

        mmm = _fit_with_saturation(
            simple_mmm_data,
            CarryoverSaturation(),
            adstock=GeometricAdstock(l_max=3),
            adstock_first=False,
        )

        with pytest.raises(
            NotImplementedError,
            match=r"^method='closed_form'.*moves the response up to",
        ):
            self._closed_form(mmm)

    def test_a_saturation_that_reduces_over_date_is_refused(self, simple_mmm_data):
        from tests.mmm.conftest import DateNormalizedSaturation

        mmm = _fit_with_saturation(
            simple_mmm_data,
            DateNormalizedSaturation(),
            adstock=GeometricAdstock(l_max=4),
            adstock_first=False,
        )

        with pytest.raises(
            NotImplementedError,
            match=r"^method='closed_form'.*dies out within the fitted",
        ):
            self._closed_form(mmm)

    def test_a_saturation_that_mixes_channels_is_refused(self, simple_mmm_data):
        from tests.mmm.conftest import SharedDenominatorSaturation

        mmm = _fit_with_saturation(
            simple_mmm_data,
            SharedDenominatorSaturation(),
            adstock=GeometricAdstock(l_max=4),
            adstock_first=False,
        )

        with pytest.raises(NotImplementedError, match=r"^method='closed_form'.*mixes"):
            self._closed_form(mmm)

    def test_carryover_longer_than_the_data_is_refused(
        self, simple_mmm_data, monkeypatch
    ):
        """The probe cannot bound a reach longer than the data, so nothing is read.

        The pipeline still evaluates this model, on the full date axis.
        """
        mmm = _fit_custom_mmm(
            simple_mmm_data, adstock=GeometricAdstock(l_max=20), adstock_first=False
        )
        assert mmm.incrementality.data.dates.size < 20

        with pytest.raises(
            NotImplementedError,
            match=r"^method='closed_form'.*dies out within the fitted",
        ):
            self._closed_form(mmm)

        monkeypatch.undo()
        pipeline = mmm.incrementality.split_incremental_contribution_over_time(
            frequency="monthly"
        )
        assert json.loads(pipeline.attrs["assumptions"])["evaluation"] == "full_axis"

    def test_a_pruned_saturation_posterior_is_refused(
        self, adstock_last_fitted_mmm, monkeypatch
    ):
        """A saturation parameter missing from the posterior would be drawn from its prior."""
        mmm = adstock_last_fitted_mmm
        pruned = mmm.idata.posterior.dataset.drop_vars("saturation_lam")
        monkeypatch.setattr(mmm.idata.posterior, "dataset", pruned, raising=False)

        with pytest.raises(ValueError, match=r"saturation_lam.*posterior"):
            self._closed_form(mmm)


class TestClosedFormGuards:
    """``method="closed_form"`` refuses what its closed form is not exact for.

    Each guard reads the model alone, so it fires before anything is evaluated.
    The fixtures are reused as they are; where one would trip an earlier guard
    first, ``adstock_first`` is set to ``False`` on it, which is all the guards
    read.
    """

    @staticmethod
    def _closed_form(mmm, **kwargs):
        return mmm.incrementality.split_incremental_contribution_over_time(
            frequency="monthly", method="closed_form", **kwargs
        )

    @pytest.fixture(autouse=True)
    def _nothing_is_evaluated(self, monkeypatch):
        forbid_evaluation(monkeypatch)

    @pytest.mark.parametrize("estimand", ["counterfactual", "allocation"])
    def test_adstock_first_is_refused(self, simple_fitted_mmm, estimand):
        with pytest.raises(NotImplementedError, match="adstock_first=False"):
            self._closed_form(simple_fitted_mmm, estimand=estimand)

    def test_a_log_link_is_refused(self, log_link_fitted_mmm, monkeypatch):
        monkeypatch.setattr(log_link_fitted_mmm, "adstock_first", False)

        with pytest.raises(NotImplementedError, match="link='identity'"):
            self._closed_form(log_link_fitted_mmm)

    def test_a_custom_adstock_is_refused(self, simple_mmm_data):
        mmm = _fit_with_saturation(
            simple_mmm_data,
            LogisticSaturation(),
            adstock=DoubledGeometric(l_max=4, normalize=False),
            adstock_first=False,
        )

        with pytest.raises(NotImplementedError, match="DoubledGeometric"):
            self._closed_form(mmm)

    def test_a_leading_kernel_is_refused(self, non_after_fitted_mmm, monkeypatch):
        monkeypatch.setattr(non_after_fitted_mmm, "adstock_first", False)

        with pytest.raises(NotImplementedError, match=r"ConvMode\.After"):
            self._closed_form(non_after_fitted_mmm)

    def test_a_mediated_effect_is_refused(
        self, funnel_identity_fitted_mmm, monkeypatch
    ):
        monkeypatch.setattr(funnel_identity_fitted_mmm, "adstock_first", False)

        with pytest.raises(NotImplementedError, match="mu_effect"):
            self._closed_form(funnel_identity_fitted_mmm)

    def test_time_varying_media_is_refused(
        self, time_varying_media_fitted_mmm, monkeypatch
    ):
        monkeypatch.setattr(time_varying_media_fitted_mmm, "adstock_first", False)

        with pytest.raises(NotImplementedError, match="time_varying_media"):
            self._closed_form(time_varying_media_fitted_mmm)

    def test_an_allocation_against_scaled_spend_is_refused(
        self, adstock_last_fitted_mmm
    ):
        """The allocation is defined against zero spend, whichever the method."""
        with pytest.raises(ValueError, match=r"^estimand='allocation'.*must be 0"):
            self._closed_form(
                adstock_last_fitted_mmm,
                estimand="allocation",
                counterfactual_spend_factor=1.01,
            )

    def test_a_pruned_posterior_is_refused(self, adstock_last_fitted_mmm, monkeypatch):
        """A kernel parameter missing from the posterior would be drawn from its prior."""
        mmm = adstock_last_fitted_mmm
        pruned = mmm.idata.posterior.dataset.drop_vars("adstock_alpha")
        monkeypatch.setattr(mmm.idata.posterior, "dataset", pruned, raising=False)

        with pytest.raises(ValueError, match=r"adstock_alpha.*posterior"):
            self._closed_form(mmm)
