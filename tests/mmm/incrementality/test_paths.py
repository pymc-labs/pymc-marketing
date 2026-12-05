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
"""The path estimands on the public methods."""

import numpy as np
import pymc.dims as pmd
import pytest
import xarray as xr

from pymc_marketing.mmm.additive_effect import IncrementalitySpec
from pymc_marketing.mmm.estimand_label import EstimandLabel
from pymc_marketing.mmm.incrementality.spend import _aggregate_spend
from tests.mmm.conftest import (
    NegativeEffect,
    _build_funnel_mmm,
    _build_simple_effect_mmm,
    _funnel_effect,
)
from tests.mmm.incrementality.conftest import (
    FUNNEL_NODES,
    CentredControlEffect,
    HubEffect,
    assert_matches,
    no_probe_data,
    oracle,
)

FUNNEL_TERM = "funnel_effect_contribution"


class DirectSynergyEffect(NegativeEffect):
    """A product of the channels' spend, declared as one more direct function of spend."""

    def incrementality_spec(self) -> IncrementalitySpec:
        """Claim the direct path."""
        return IncrementalitySpec(role="direct")


@pytest.fixture(scope="module")
def two_mediators_declared_mmm(funnel_mmm_data):
    """Log-link funnel MMM with a second mediator effect that has its own hub."""
    return _build_funnel_mmm(
        funnel_mmm_data,
        link="log",
        effects=[_funnel_effect(), HubEffect(prefix="halo")],
    )


@pytest.fixture(scope="module")
def direct_synergy_fitted_mmm(funnel_mmm_data):
    """Identity-link MMM whose one effect is declared as a direct function of spend."""
    return _build_simple_effect_mmm(
        funnel_mmm_data, DirectSynergyEffect(prefix="synergy"), link="identity"
    )


class TestDirectAndMediated:
    """The two parts of a total, against the intervention that defines them."""

    @pytest.mark.parametrize(
        "fixture_name, frequency, factor",
        [
            ("funnel_log_link_fitted_mmm", "monthly", 0.0),
            ("funnel_log_link_fitted_mmm", "all_time", 1.01),
            ("funnel_identity_fitted_mmm", "all_time", 0.5),
        ],
    )
    def test_the_decomposition_matches_holding_the_mediator(
        self, request, fixture_name, frequency, factor
    ):
        """``direct`` is the response with spend moved and demand where it was.

        Checked per draw, period and channel, under both links, when spend is
        removed, cut in half and raised.  The factor above one pins the sign:
        the result is then counterfactual minus actual.
        """
        mmm = request.getfixturevalue(fixture_name)

        parts = mmm.incrementality.decompose_incremental_contribution(
            frequency=frequency, counterfactual_spend_factor=factor
        )

        expected = oracle(mmm, frequency=frequency, factor=factor, held=FUNNEL_NODES)
        for name in ("total", "direct", "mediated"):
            assert_matches(parts[name], expected[name])
        xr.testing.assert_allclose(
            parts["direct"] + parts["mediated"], parts["total"], rtol=1e-9
        )
        assert float(np.abs(parts["mediated"]).max()) > 1e-3 * float(
            np.abs(parts["total"]).max()
        )

    def test_the_joint_scope_moves_every_channel_at_once(
        self, funnel_log_link_fitted_mmm
    ):
        """One number for every channel moved at once, with the same two parts."""
        mmm = funnel_log_link_fitted_mmm

        parts = mmm.incrementality.decompose_incremental_contribution(
            frequency="all_time", scope="joint"
        )

        expected = oracle(mmm, frequency="all_time", scope="joint", held=FUNNEL_NODES)
        assert "channel" not in parts["direct"].dims
        for name in ("total", "direct", "mediated"):
            assert_matches(parts[name], expected[name])

    def test_every_mediator_effect_is_held(self, two_mediators_declared_mmm):
        """``direct`` holds the nodes of both effects, and its label lists both terms."""
        mmm = two_mediators_declared_mmm

        parts = mmm.incrementality.decompose_incremental_contribution(
            frequency="all_time"
        )

        expected = oracle(mmm, frequency="all_time", held=(*FUNNEL_NODES, "halo_hub"))
        for name in ("total", "direct", "mediated"):
            assert_matches(parts[name], expected[name])
        assert EstimandLabel.read(parts["direct"]).held == (
            FUNNEL_TERM,
            "halo_effect_contribution",
        )

    def test_under_an_additive_link_direct_is_the_channel_contribution(
        self, funnel_identity_fitted_mmm
    ):
        """What the notebooks assemble by hand is right under the identity link.

        Removing a channel removes its contribution, and with the mediators
        held nothing else moves, so the response drops by exactly that.
        """
        mmm = funnel_identity_fitted_mmm

        direct = mmm.incrementality.compute_incremental_contribution(
            frequency="all_time", paths="direct"
        )

        stored = mmm.idata.posterior["channel_contribution_original_scale"]
        xr.testing.assert_allclose(
            direct, stored.sum("date").transpose(*direct.dims), rtol=1e-8
        )


class TestPathsOnThePublicMethods:
    """``paths=`` on the increments and the ratios, and what each result says of itself."""

    @pytest.mark.parametrize(
        "method, scope, paths",
        [
            ("compute_incremental_contribution", "per_channel", "direct"),
            ("compute_joint_incremental_contribution", "joint", "mediated"),
        ],
    )
    def test_an_increment_is_the_decomposition_s_variable(
        self, funnel_log_link_fitted_mmm, method, scope, paths
    ):
        """Asking for one part alone gives the number and the label the decomposition gives."""
        incr = funnel_log_link_fitted_mmm.incrementality

        alone = getattr(incr, method)(frequency="monthly", paths=paths)
        together = incr.decompose_incremental_contribution(
            frequency="monthly", scope=scope
        )

        xr.testing.assert_allclose(alone, together[paths], rtol=1e-12)
        label = EstimandLabel.read(alone)
        assert label == EstimandLabel.read(together[paths])
        assert (label.scope, label.held, label.held_at) == (
            scope,
            (FUNNEL_TERM,),
            "factual",
        )

    def test_each_ratio_divides_the_part_by_its_own_spend(
        self, funnel_log_link_fitted_mmm
    ):
        """The ratio methods keep their own denominators, the marginal one included."""
        incr = funnel_log_link_fitted_mmm.incrementality
        spend = _aggregate_spend(incr, "all_time")
        direct = incr.compute_incremental_contribution(
            frequency="all_time", paths="direct"
        )
        mediated = incr.compute_incremental_contribution(
            frequency="all_time", paths="mediated", counterfactual_spend_factor=1.05
        )

        roas = incr.contribution_over_spend(frequency="all_time", paths="direct")
        cac = incr.spend_over_contribution(frequency="all_time", paths="direct")
        marginal = incr.marginal_contribution_over_spend(
            frequency="all_time", spend_increase_pct=0.05, paths="mediated"
        )

        xr.testing.assert_allclose(roas, direct / spend, rtol=1e-12)
        xr.testing.assert_allclose(
            cac, (spend / direct).transpose(*cac.dims), rtol=1e-12
        )
        xr.testing.assert_allclose(marginal, mediated / (0.05 * spend), rtol=1e-12)
        assert EstimandLabel.read(roas).definition == (
            "[Y(x) - Y(x', M(x))] / [S(x) - S(x')]"
        )
        assert EstimandLabel.read(marginal).definition == (
            "[Y(x') - Y(x', M(x))] / [S(x') - S(x)]"
        )

    @pytest.mark.parametrize(
        "call, complaint",
        [
            pytest.param(
                lambda incr: incr.compute_incremental_contribution(
                    frequency="all_time", paths="indirect"
                ),
                "paths must be one of",
                id="an unknown path",
            ),
            pytest.param(
                lambda incr: incr.decompose_incremental_contribution(
                    frequency="all_time", scope="each"
                ),
                "scope must be one of",
                id="an unknown scope",
            ),
            pytest.param(
                lambda incr: incr.spend_over_contribution(
                    frequency="all_time", paths="mediated"
                ),
                "paths='mediated'",
                id="spend over a mediated share, which can be zero",
            ),
            pytest.param(
                lambda incr: incr.compute_incremental_contribution(
                    frequency="all_time", counterfactual_spend_factor=float("inf")
                ),
                "counterfactual_spend_factor",
                id="an infinite spend factor",
            ),
            pytest.param(
                lambda incr: incr.marginal_contribution_over_spend(
                    frequency="all_time", spend_increase_pct=1e-20
                ),
                "too small to change spend",
                id="an increase too small to change spend",
            ),
            pytest.param(
                lambda incr: incr.decompose_incremental_contribution(
                    frequency="monthly", start_date="2023-01-31", end_date="2023-01-31"
                ),
                "No fitted date",
                id="a range that holds no fitted date",
            ),
        ],
    )
    def test_a_request_that_makes_no_sense_is_refused(
        self, funnel_log_link_fitted_mmm, call, complaint
    ):
        """Each refusal names what is wrong with the request."""
        with pytest.raises(ValueError, match=complaint):
            call(funnel_log_link_fitted_mmm.incrementality)


class TestNothingToHold:
    """Models without a mediator answer every path, so one loop covers them all."""

    @pytest.mark.parametrize(
        "fixture_name", ["direct_synergy_fitted_mmm", "simple_fitted_mmm"]
    )
    def test_direct_is_the_total_and_mediated_is_zero(self, request, fixture_name):
        """A direct effect only, or no effect at all: nothing is on the mediated path."""
        incr = request.getfixturevalue(fixture_name).incrementality

        total = incr.compute_incremental_contribution(frequency="monthly")
        parts = incr.decompose_incremental_contribution(frequency="monthly")

        for path in ("total", "direct"):
            xr.testing.assert_allclose(parts[path], total, rtol=1e-12)
        assert not parts["mediated"].any()
        label = EstimandLabel.read(parts["mediated"])
        assert (label.held, label.held_at) == ((), "factual")
        assert label.accounting_verified is True

    def test_an_effect_with_no_role_is_refused_and_its_total_is_not(
        self, negative_effect_fitted_mmm
    ):
        """Opting in to totals does not say which path a term is on."""
        incr = negative_effect_fitted_mmm.incrementality

        with pytest.raises(NotImplementedError, match="NegativeEffect"):
            incr.compute_incremental_contribution(frequency="all_time", paths="direct")
        with pytest.raises(NotImplementedError, match="NegativeEffect"):
            incr.decompose_incremental_contribution(frequency="all_time")
        assert (
            incr.compute_incremental_contribution(frequency="all_time").notnull().all()
        )


class TestDefaultTotal:
    """A request that names no path returns the total, with a label on it."""

    def test_a_total_reads_no_role_and_no_node(self, funnel_mmm_data):
        """A spec that only a path request would read is never asked for.

        The effect does not read spend, so a total skips it without calling
        ``incrementality_spec``.  The requests that list mediator nodes do call
        it, and its error is theirs.
        """

        class Unreadable(CentredControlEffect):
            def create_effect(self, mmm):
                beta = pmd.Normal(f"{self.prefix}_beta", sigma=1.0)
                return pmd.Deterministic(
                    f"{self.prefix}_effect_contribution", beta * mmm.model["lf_budget"]
                )

            def incrementality_spec(self):
                raise RuntimeError("this spec was not meant to be read")

        mmm = _build_funnel_mmm(
            funnel_mmm_data,
            link="log",
            effects=[_funnel_effect(), Unreadable(prefix="plain")],
        )
        incr = mmm.incrementality

        assert (
            incr.compute_incremental_contribution(frequency="all_time").notnull().all()
        )
        with pytest.raises(RuntimeError, match="not meant to be read"):
            incr.compute_incremental_contribution(frequency="all_time", paths="direct")

    def test_a_total_the_probe_could_not_check_says_so(
        self, funnel_mmm_data, monkeypatch
    ):
        """``accounting_verified`` is false only under the warning that says why."""
        mmm = _build_funnel_mmm(funnel_mmm_data, link="log")
        monkeypatch.setattr(type(mmm), "frozen_deterministics", ["mu"])

        with pytest.warns(UserWarning, match="could not be recovered"):
            total = mmm.incrementality.compute_incremental_contribution(
                frequency="all_time"
            )

        assert EstimandLabel.read(total).accounting_verified is False

    def test_a_model_without_effects_has_no_accounting_left_open(self, funnel_mmm_data):
        """Spend reaches its mean through ``channel_contribution`` alone.

        Where no probe can be placed its total is warned that the reach was
        not measured, and neither the warning nor the label says the
        accounting is unverified.
        """
        data = no_probe_data(funnel_mmm_data)
        mmm = _build_funnel_mmm(data, link="log", effects=[])

        with pytest.warns(UserWarning, match="could not be measured") as caught:
            total = mmm.incrementality.compute_incremental_contribution(
                frequency="monthly"
            )

        assert not any("unverified" in str(warning.message) for warning in caught)
        assert EstimandLabel.read(total).accounting_verified is True


class TestTheDecomposition:
    """The three paths and the spend change, from one evaluation on one set of draws."""

    def test_every_variable_is_computed_on_the_same_draws(
        self, funnel_log_link_fitted_mmm
    ):
        """A ``Generator`` is consumed once, so the parts add up draw for draw."""
        parts = funnel_log_link_fitted_mmm.incrementality.decompose_incremental_contribution(
            frequency="monthly", num_samples=8, random_state=np.random.default_rng(3)
        )

        assert parts["total"].sizes["draw"] == 8
        xr.testing.assert_allclose(
            parts["direct"] + parts["mediated"], parts["total"], rtol=1e-9
        )
        assert parts.attrs == {}
        assert {
            name: EstimandLabel.read(parts[name]).quantity for name in parts.data_vars
        } == {
            "total": "incremental_contribution",
            "direct": "incremental_contribution",
            "mediated": "incremental_contribution",
            "spend_change": "spend_change",
        }

    @pytest.mark.parametrize(
        "scope, factor, share", [("per_channel", 1.01, 0.01), ("joint", 0.5, 0.5)]
    )
    def test_spend_change_is_the_spend_the_counterfactual_moves(
        self, funnel_log_link_fitted_mmm, factor, share, scope
    ):
        """The denominator of any ratio of the parts, on the same periods."""
        incr = funnel_log_link_fitted_mmm.incrementality
        spend = _aggregate_spend(incr, "monthly")

        parts = incr.decompose_incremental_contribution(
            frequency="monthly", counterfactual_spend_factor=factor, scope=scope
        )

        expected = share * (spend if scope == "per_channel" else spend.sum("channel"))
        xr.testing.assert_allclose(parts["spend_change"], expected, rtol=1e-9)
        assert "chain" not in parts["spend_change"].dims
        label = EstimandLabel.read(parts["spend_change"])
        assert label.definition == ("S(x') - S(x)" if factor > 1 else "S(x) - S(x')")

    def test_a_ratio_of_the_parts_is_the_ratio_method(self, funnel_log_link_fitted_mmm):
        """Arithmetic on one result reproduces a ratio, to rounding."""
        incr = funnel_log_link_fitted_mmm.incrementality

        parts = incr.decompose_incremental_contribution(frequency="all_time")
        roas = incr.contribution_over_spend(frequency="all_time")

        xr.testing.assert_allclose(
            parts["total"] / parts["spend_change"], roas, rtol=1e-9
        )
