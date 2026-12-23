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
"""Explicit equation replacements in undated prediction and scoring."""

import pandas as pd
import pytest
import xarray as xr
from pymc_extras.prior import Prior

from pymc_marketing.experimental.terms import SCM, Problem, Scenario
from pymc_marketing.terms import Data, Equation, Named, Parameter, Ref


@pytest.fixture(scope="module")
def fitted_intervention() -> tuple[SCM, Named]:
    x = Equation(
        name="X",
        observed="measured_x",
        mu=Data("upstream") + Parameter("offset", Prior("Normal")),
        likelihood=Prior("Normal", sigma=1),
    )
    x_ref = Ref("X").named("referenced_x")
    mean = (x + x_ref + Data("U")).named("Y_mean")
    scm = SCM(
        x,
        Equation(observed="y", mu=mean, likelihood=Prior("Normal", sigma=1)),
        Equation(
            observed="mixed",
            mu=(x + Data("measured_x")).named("mixed_mean"),
            likelihood=Prior("Normal", sigma=1),
        ),
        Equation(
            name="Z",
            observed="measured_z",
            mu=Data("baseline"),
            likelihood=Prior("Normal", sigma=1),
        ),
    )
    scm.fit(
        xr.Dataset(
            {
                "upstream": 2.0,
                "measured_x": 1.0,
                "U": 4.0,
                "y": 6.0,
                "mixed": 2.0,
                "baseline": (("site", "shift"), [[1.0, 0.0], [2.0, 3.0]]),
                "measured_z": (("site", "shift"), [[2.0, 1.0], [1.0, 3.0]]),
            },
            coords={"site": ["east", "west"], "shift": ["early", "late"]},
        ),
        draws=6,
        tune=20,
        chains=2,
        cores=1,
        random_seed=49,
        progressbar=False,
        compute_convergence_checks=False,
    )
    return scm, mean


@pytest.mark.parametrize("dim", ["subject", "date"])
def test_common_cause_contrasts_condition_on_the_fitted_latent_only_if_undated(
    dim: str,
) -> None:
    labels = (
        ["a", "b", "c"]
        if dim == "subject"
        else pd.to_datetime(["2026-03-01", "2026-03-04", "2026-03-19"])
    )
    train = xr.Dataset(
        {
            "treatment": (dim, [1.5, 1.0, -0.5]),
            "offset": (dim, [0.0, 0.5, 1.0]),
            "outcome": (dim, [6.75, 4.5, -0.25]),
        },
        coords={dim: labels},
    )
    cause = Equation(name="C", dims=dim, mu=0, likelihood=Prior("Normal", sigma=1))
    x = Equation(observed="treatment", mu=cause, likelihood=Prior("Normal", sigma=0.1))
    mean = (x + (2 + x) * cause + Data("offset")).named("expected")
    source = SCM(
        x, Equation(observed="outcome", mu=mean, likelihood=Prior("Normal", sigma=0.1))
    )
    fit = source.fit_result(
        train,
        draws=8,
        tune=16,
        chains=1,
        cores=1,
        random_seed=42,
        compute_convergence_checks=False,
        progressbar=False,
    )
    posterior = fit.idata.posterior.C
    outputs = ["expected", "C"]
    policies = {
        value: {"treatment": xr.full_like(train.treatment, value)}
        for value in (0.0, 2.0)
    }
    paired_value = 2.0 if dim == "date" else 0.0
    template = fit.prediction_template(
        var_names=outputs,
        interventions=policies[paired_value],
        dates=labels if dim == "date" else None,
    )
    assert set(template.data_vars) == {"offset"}
    template["offset"] = train.offset

    for value, policy in policies.items():
        assigned = Scenario(template, interventions=policy)
        draws = fit.sample_posterior_predictive(
            assigned, var_names=outputs, random_seed=84, progressbar=False
        )
        if dim == "date":
            xr.testing.assert_equal(
                draws.C.coords.to_dataset(), posterior.coords.to_dataset()
            )
            assert (draws.C != posterior).any().item()
        else:
            xr.testing.assert_equal(draws.C, posterior)
        expected = value + (2 + value) * draws.C + train.offset
        xr.testing.assert_allclose(
            draws.expected, expected.transpose(*draws.expected.dims)
        )

        if value == paired_value:
            held = Scenario(template.assign(policy), condition_on=("treatment",))
            conditioned = fit.sample_posterior_predictive(
                held, var_names=outputs, random_seed=84, progressbar=False
            )
            xr.testing.assert_equal(draws, conditioned)
            with pytest.raises(ValueError, match=r"stochastic Equation.*C"):
                fit.compile(mean, assigned)


def test_misplaced_scenario_cannot_silently_change_cut_points(
    fitted_intervention: tuple[SCM, Named],
) -> None:
    scm, _ = fitted_intervention
    case = Scenario(xr.Dataset(), interventions={"X": 1.0})
    with pytest.raises(TypeError, match="condition_on"):
        scm.prediction_template(
            var_names="Y_mean", condition_on=case, interventions={"X": 3.0}
        )
    with pytest.raises(TypeError, match="condition_on"):
        scm.validate_prediction(
            xr.Dataset({"U": 4.0}), var_names="Y_mean", condition_on=case
        )


def test_intervention_replaces_observation_for_prediction_and_scoring(
    fitted_intervention: tuple[SCM, Named],
) -> None:
    scm, mean = fitted_intervention
    assert scm.idata is not None
    posterior = scm.idata["posterior"].to_dataset().copy(deep=True)
    hold = Scenario(xr.Dataset({"U": 4.0, "measured_x": 1.0}), condition_on=("X",))
    data = xr.Dataset({"U": 4.0})
    policies = {"measured_x": 3.0}
    assigned = Scenario(data, interventions=policies)
    data["U"].values[...] = 99.0
    policies["measured_x"] = -1.0

    names = ["X", "referenced_x", "Y_mean"]
    for scenario, x_value, y_value in [(hold, 1.0, 6.0), (assigned, 3.0, 10.0)]:
        predicted = scm.sample_posterior_predictive(
            scenario, var_names=names, random_seed=13, progressbar=False
        )
        for name, value in zip(names, (x_value, x_value, y_value), strict=True):
            expected = xr.full_like(posterior["offset"], value).rename(name)
            actual = predicted[name].transpose(*expected.dims)
            xr.testing.assert_equal(actual, expected)

    plan = xr.Dataset({"U": 4.0})
    evaluator = scm.compile(mean, assigned)
    xr.testing.assert_allclose(evaluator.evaluate(plan), xr.Dataset({"term": 10.0}))
    problem = Problem(
        model=scm,
        terms=Ref("Y_mean"),
        data=assigned,
        bounds={"U": (0.0, 8.0)},
        objective=lambda e, u: -((e(u)["term"] - 11.0) ** 2),
    )
    xr.testing.assert_allclose(problem.evaluate(plan), xr.Dataset({"term": 10.0}))
    result = problem.solve(plan)
    assert result.scipy.success and result.feasible
    xr.testing.assert_allclose(result.allocation, xr.Dataset({"U": 5.0}), atol=1e-6)
    assert result.objective == pytest.approx(0.0, abs=1e-10)
    xr.testing.assert_identical(scm.idata["posterior"].to_dataset(), posterior)


def test_intervention_aligns_labeled_policy_and_can_be_reused_for_other_outputs(
    fitted_intervention: tuple[SCM, Named],
) -> None:
    scm, mean = fitted_intervention
    expected = xr.DataArray(
        [[2.0, 5.0], [1.0, -3.0]],
        dims=("site", "shift"),
        coords={"site": ["east", "west"], "shift": ["early", "late"]},
    )
    policy = expected.isel(site=[1, 0], shift=[1, 0]).transpose("shift", "site")
    scenario = Scenario(xr.Dataset({"U": 4.0}), interventions={"Z": policy, "X": 3.0})
    policy.values[...] = 0.0
    scenario.interventions["Z"].values[...] = -10.0

    prediction = scm.sample_posterior_predictive(
        scenario, var_names="Z", random_seed=13, progressbar=False
    )["Z"]
    expected_draws = expected.rename("Z").expand_dims(
        chain=prediction["chain"], draw=prediction["draw"]
    )
    xr.testing.assert_equal(prediction.transpose(*expected_draws.dims), expected_draws)
    xr.testing.assert_allclose(
        scm.compile(mean, scenario).evaluate(xr.Dataset({"U": 4.0})),
        xr.Dataset({"term": 10.0}),
    )


@pytest.mark.parametrize(
    ("condition_on", "vary", "message"),
    [
        pytest.param(("X",), None, r"Equation 'X' cannot be both held", id="held"),
        pytest.param(
            (), ("X",), r"Intervention target 'X'.*cannot vary", id="vary-equation"
        ),
        pytest.param(
            (),
            ("measured_x",),
            r"Intervention target 'X'.*cannot vary",
            id="vary-alias",
        ),
    ],
)
def test_intervention_conflicts_with_hold_or_vary(
    fitted_intervention: tuple[SCM, Named],
    condition_on: tuple[str, ...],
    vary: tuple[str, ...] | None,
    message: str,
) -> None:
    scm, mean = fitted_intervention
    scenario = Scenario(
        xr.Dataset({"U": 4.0, "X": 1.0, "measured_x": 1.0}),
        interventions={"measured_x": 3.0},
        condition_on=condition_on,
        vary=vary,
    )
    with pytest.raises(ValueError, match=message):
        scm.compile(mean, scenario)


def test_intervention_cannot_target_one_equation_twice(
    fitted_intervention: tuple[SCM, Named],
) -> None:
    scm, mean = fitted_intervention
    case = Scenario(xr.Dataset({"U": 4.0}), interventions={"X": 1.0, "measured_x": 2.0})
    with pytest.raises(ValueError, match="Multiple interventions target equation 'X'"):
        scm.compile(mean, case)


def test_intervention_requires_a_known_equation(
    fitted_intervention: tuple[SCM, Named],
) -> None:
    scm, _ = fitted_intervention
    case = Scenario(xr.Dataset({"U": 4.0}), interventions={"upstream": 2.0})
    with pytest.raises(ValueError, match="Unknown intervention target 'upstream'"):
        scm.validate_prediction(case, var_names="Y_mean")


def test_intervention_rejects_explicit_raw_observation_in_same_expression(
    fitted_intervention: tuple[SCM, Named],
) -> None:
    scm, _ = fitted_intervention
    scenario = Scenario(xr.Dataset({"measured_x": 1.0}), interventions={"X": 3.0})
    with pytest.raises(ValueError, match="measured_x"):
        scm.validate_prediction(scenario, var_names="mixed_mean")
    with pytest.raises(ValueError, match="measured_x"):
        scm.compile(Ref("mixed_mean"), scenario)


@pytest.mark.parametrize(
    "policy",
    [
        float("nan"),
        xr.DataArray(
            [[float("inf"), 1.0]],
            dims=("date", "region"),
            coords={
                "date": pd.DatetimeIndex(["2026-03-05"]),
                "region": ["east", "west"],
            },
        ),
    ],
)
def test_scenario_rejects_nonfinite_intervention(policy: xr.DataArray | float) -> None:
    with pytest.raises(ValueError, match=r"Intervention 'X'.*nonfinite observations"):
        Scenario(xr.Dataset(), interventions={"X": policy})


def test_scenario_requires_labels_on_each_policy_dimension() -> None:
    policy = xr.DataArray(
        [[1.0, 2.0]],
        dims=("date", "region"),
        coords={"date": pd.DatetimeIndex(["2026-03-05"])},
    )
    with pytest.raises(
        ValueError, match=r"dimension 'region' needs.*coordinate labels"
    ):
        Scenario(xr.Dataset(), interventions={"meter": policy})


@pytest.mark.parametrize(
    ("policy", "message"),
    [
        (3.0, r"Intervention 'Z' must have dimensions"),
        (
            xr.DataArray(
                [[1.0, 2.0], [3.0, 4.0]],
                dims=("site", "shift"),
                coords={"site": ["east", "unknown"], "shift": ["early", "late"]},
            ),
            r"Intervention 'Z': Coordinate labels for dimension 'site' do not match",
        ),
    ],
    ids=["scalar-for-array", "wrong-labels"],
)
def test_intervention_rejects_incompatible_policy(
    fitted_intervention: tuple[SCM, Named], policy: xr.DataArray | float, message: str
) -> None:
    scm, _ = fitted_intervention
    scenario = Scenario(xr.Dataset(), interventions={"Z": policy})
    with pytest.raises(ValueError, match=message):
        scm.validate_prediction(scenario, var_names="Z")
