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
import numpy as np
import pandas as pd
import pymc as pm
import pymc.dims as pmd
import pytensor.tensor as pt
import pytensor.xtensor as ptx
import pytest
from pymc.model_graph import fast_eval
from pymc_extras.prior import Censored, Prior, Scaled
from pytensor.xtensor import as_xtensor
from scipy import stats
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import MaxAbsScaler
from xarray import DataArray

from pymc_marketing.mmm import GeometricAdstock
from pymc_marketing.mmm.components.saturation import (
    HillSaturation,
    LogisticSaturation,
    MichaelisMentenSaturation,
    SaturationTransformation,
)
from pymc_marketing.mmm.lift_test import (
    NonMonotonicError,
    UnalignedValuesError,
    _resolve_likelihood,
    add_cost_per_target_observations,
    add_cost_per_target_potentials,
    add_lift_measurements_to_likelihood_from_saturation,
    add_saturation_observations,
    assert_monotonic,
    create_time_varying_saturation,
    exact_row_indices,
    scale_channel_lift_measurements,
    scale_lift_measurements,
    scale_target_for_lift_measurements,
    validate_cost_per_target_rows,
)
from pymc_marketing.mmm.mmm import MMM


def test_add_saturation_observations_defaults_to_signed_normal_likelihood() -> None:
    sigma = 0.5
    with pm.Model(coords={"channel": ["one"]}) as model:
        pmd.Normal("beta", mu=1.0, sigma=0.1, dims="channel")

    df_lift_test = pd.DataFrame(
        {
            "channel": ["one"],
            "x": [2.0],
            "delta_x": [-1.0],
            "delta_y": [-0.5],
            "sigma": [sigma],
        }
    )
    add_saturation_observations(
        df_lift_test,
        variable_mapping={"beta": "beta"},
        saturation_function=lambda x, beta: beta * x,
        model=model,
    )

    lift_rv = model["lift_measurements"]
    assert model.rvs_to_values[lift_rv].eval().item() == -0.5
    logp = model.compile_logp(vars=[lift_rv])(model.initial_point())
    expected_logp = -np.log(sigma * np.sqrt(2 * np.pi)) - 0.5 * (0.5 / sigma) ** 2
    assert np.isclose(logp, expected_logp)
    assert "lift_measurements_model_estimated_lift" in model


@pytest.mark.parametrize("distribution", ["Normal", "StudentT"])
def test_supported_lift_likelihoods_build_with_finite_logp(distribution: str) -> None:
    with pm.Model(coords={"channel": ["one"]}) as model:
        pmd.HalfNormal("beta", sigma=1.0, dims="channel")

    df_lift_test = pd.DataFrame(
        {
            "channel": ["one"],
            "x": [0.0],
            "delta_x": [1.0],
            "delta_y": [1.0],
            "sigma": [0.5],
        }
    )
    likelihood = (
        Prior(distribution, nu=4) if distribution == "StudentT" else Prior(distribution)
    )
    add_saturation_observations(
        df_lift_test,
        variable_mapping={"beta": "beta"},
        saturation_function=lambda x, beta: beta * x,
        model=model,
        likelihood=likelihood,
    )

    logp = model.compile_logp()(model.initial_point())
    assert np.isfinite(logp)


def test_add_saturation_observations_allows_explicit_gamma_likelihood() -> None:
    with pm.Model(coords={"channel": ["one"]}) as model:
        pmd.HalfNormal("beta", sigma=1.0, dims="channel")

    df_lift_test = pd.DataFrame(
        {
            "channel": ["one"],
            "x": [0.0],
            "delta_x": [1.0],
            "delta_y": [1.0],
            "sigma": [0.5],
        }
    )
    add_saturation_observations(
        df_lift_test,
        variable_mapping={"beta": "beta"},
        saturation_function=lambda x, beta: beta * x,
        model=model,
        likelihood=Prior("Gamma"),
    )

    logp = model.compile_logp(vars=[model["lift_measurements"]])(model.initial_point())
    # Gamma(mu=1, sigma=0.5) has shape=4 and rate=4.
    expected_logp = np.log(4**4 / 6) - 4
    assert np.isclose(logp, expected_logp)


def test_positive_support_likelihood_rejects_unknown_or_signed_parameter_support() -> (
    None
):
    df_lift_test = pd.DataFrame(
        {
            "channel": ["one"],
            "x": [0.0],
            "delta_x": [1.0],
            "delta_y": [1.0],
            "sigma": [0.5],
        }
    )
    with pm.Model(coords={"channel": ["one"]}) as model:
        pmd.Normal("beta", mu=1.0, sigma=0.1, dims="channel")

    with pytest.raises(ValueError, match="positivity could not be established"):
        add_saturation_observations(
            df_lift_test,
            variable_mapping={"beta": "beta"},
            saturation_function=lambda x, beta: beta * x,
            model=model,
            likelihood=Prior("Gamma"),
        )

    with pytest.raises(ValueError, match="HalfNormal distribution is not supported"):
        add_saturation_observations(
            df_lift_test,
            variable_mapping={"beta": "beta"},
            saturation_function=lambda x, beta: beta * x,
            model=model,
            likelihood=Prior("HalfNormal"),
        )


@pytest.mark.parametrize("distribution", ["Laplace", "LogNormal", "InverseGamma"])
def test_unverified_lift_likelihoods_are_rejected(distribution: str) -> None:
    with pm.Model(coords={"channel": ["one"]}) as model:
        pmd.HalfNormal("beta", sigma=1.0, dims="channel")

    df_lift_test = pd.DataFrame(
        {
            "channel": ["one"],
            "x": [0.0],
            "delta_x": [1.0],
            "delta_y": [1.0],
            "sigma": [0.5],
        }
    )
    with pytest.raises(
        ValueError, match=f"{distribution} distribution is not supported"
    ):
        add_saturation_observations(
            df_lift_test,
            variable_mapping={"beta": "beta"},
            saturation_function=lambda x, beta: beta * x,
            model=model,
            likelihood=Prior(distribution),
        )


def test_lift_likelihood_rejects_user_sigma_parameter() -> None:
    with pm.Model(coords={"channel": ["one"]}) as model:
        pmd.HalfNormal("beta", sigma=1.0, dims="channel")

    df_lift_test = pd.DataFrame(
        {
            "channel": ["one"],
            "x": [0.0],
            "delta_x": [1.0],
            "delta_y": [1.0],
            "sigma": [0.5],
        }
    )
    with pytest.raises(ValueError, match="Do not pass `sigma` in `likelihood`"):
        add_saturation_observations(
            df_lift_test,
            variable_mapping={"beta": "beta"},
            saturation_function=lambda x, beta: beta * x,
            model=model,
            likelihood=Prior("StudentT", nu=4, sigma=2.0),
        )


@pytest.mark.parametrize(
    ("likelihood", "match"),
    [
        (Prior("Normal", mu=0.0), "Do not pass `mu` in `likelihood`"),
        (Prior("Normal", dims="channel"), "Do not pass `dims` in `likelihood`"),
        (Prior("Normal", tau=4.0), "Do not pass `tau` in `likelihood`"),
        (Prior("StudentT", nu=4, lam=2.0), "Do not pass `lam` in `likelihood`"),
        (Prior("Gamma", alpha=2.0), "Do not pass `alpha` in `likelihood`"),
        (
            Prior("StudentT", nu=4, centered=False),
            "Do not pass `centered=False` in `likelihood`",
        ),
        (
            Prior("StudentT", nu=Prior("Gamma", alpha=2, beta=0.1, dims="channel")),
            "Do not pass `dims` or arrays in `nu`",
        ),
        (Prior("StudentT", nu=-1), "`nu` must be a positive finite number"),
        (
            Prior("StudentT", nu=pt.constant(-2.0)),
            "`nu` must be a positive finite number",
        ),
        (
            Prior("StudentT", nu=Prior("Normal", mu=1, sigma=2)),
            "a Normal prior on it can be negative",
        ),
        (
            Prior("StudentT", nu=Scaled(Prior("StudentT", nu=3), factor=2.0)),
            "a StudentT prior on it can be negative",
        ),
        (
            Prior(
                "StudentT",
                nu=Scaled(Prior("Gamma", alpha=2, beta=1), factor=-1.0),
            ),
            "a Scaled prior with a negative factor on it can be negative",
        ),
        (
            Prior("StudentT", nu=Prior("Uniform", lower=-5, upper=5)),
            "a Uniform prior with a lower bound below zero",
        ),
        (
            Prior("StudentT", nu=Prior("TruncatedNormal", mu=5, sigma=10, upper=9)),
            "a TruncatedNormal prior with a lower bound below zero",
        ),
        (
            Prior("StudentT", nu=Censored(Prior("Normal"), upper=1)),
            "a Normal prior on it can be negative",
        ),
    ],
)
def test_lift_likelihood_rejects_model_determined_parameters(
    likelihood: Prior, match: str
) -> None:
    """Parameters the lift data and model decide are refused before any graph change."""
    with pm.Model(coords={"channel": ["one"]}) as model:
        pmd.HalfNormal("beta", sigma=1.0, dims="channel")
    lift = pd.DataFrame(
        {
            "channel": ["one"],
            "x": [0.0],
            "delta_x": [1.0],
            "delta_y": [1.0],
            "sigma": [0.5],
        }
    )
    names, coords = set(model.named_vars), dict(model.coords)
    with pytest.raises(ValueError, match=match):
        add_saturation_observations(
            lift,
            variable_mapping={"beta": "beta"},
            saturation_function=lambda x, beta: beta * x,
            model=model,
            likelihood=likelihood,
        )
    assert set(model.named_vars) == names
    assert model.coords == coords


@pytest.mark.parametrize(
    "nu",
    [
        Prior("Gamma", alpha=2, beta=0.1),
        Prior("HalfStudentT", nu=4, sigma=10),
        Prior("Uniform", lower=1, upper=50),
        Prior("TruncatedNormal", mu=5, sigma=10, lower=1),
        Prior("Gamma", mu=Prior("HalfNormal", sigma=10), sigma=1),
        Prior("Normal", mu=1, sigma=1, transform="exp"),
        Censored(Prior("Normal", mu=5, sigma=2), lower=1),
        Scaled(Prior("Gamma", alpha=2, beta=1), factor=2.0),
    ],
    ids=[
        "gamma",
        "halfstudentt",
        "uniform",
        "truncated-normal",
        "hierarchical",
        "exp-transform",
        "censored-above-zero",
        "scaled",
    ],
)
def test_lift_likelihood_accepts_positive_nu_priors(nu: Prior) -> None:
    """A ``nu`` prior that cannot go negative is accepted and sampled."""
    with pm.Model(coords={"channel": ["one"]}) as model:
        pmd.HalfNormal("beta", sigma=1.0, dims="channel")
    lift = pd.DataFrame(
        {
            "channel": ["one"],
            "x": [0.0],
            "delta_x": [1.0],
            "delta_y": [1.0],
            "sigma": [0.5],
        }
    )
    add_saturation_observations(
        lift,
        variable_mapping={"beta": "beta"},
        saturation_function=lambda x, beta: beta * x,
        model=model,
        likelihood=Prior("StudentT", nu=nu),
    )
    assert "lift_measurements_nu" in model.named_vars
    assert np.isfinite(model.compile_logp()(model.initial_point()))


def test_lift_likelihood_transform_keeps_the_observed_density() -> None:
    """A ``transform`` renames the observed variable and leaves its density alone.

    Lift tests have accepted it since before the calibration likelihoods
    became configurable, so records saved with one keep loading.
    """
    lift = pd.DataFrame(
        {
            "channel": ["one"],
            "x": [1.0],
            "delta_x": [0.2],
            "delta_y": [0.3],
            "sigma": [0.05],
        }
    )
    logps = {}
    for likelihood in (Prior("Normal"), Prior("Normal", transform="exp")):
        with pm.Model(coords={"channel": ["one"]}) as model:
            pmd.HalfNormal("beta", sigma=1.0, dims="channel")
        add_saturation_observations(
            lift,
            variable_mapping={"beta": "beta"},
            saturation_function=lambda x, beta: beta * x,
            model=model,
            likelihood=likelihood,
        )
        (observed,) = model.observed_RVs
        point = {"beta_log__": np.array([0.7])}
        logps[observed.name] = model.compile_logp()(point)
    assert set(logps) == {"lift_measurements", "lift_measurements_raw"}
    np.testing.assert_allclose(
        logps["lift_measurements_raw"], logps["lift_measurements"], rtol=1e-12
    )


def test_student_t_likelihood_requires_degrees_of_freedom() -> None:
    with pm.Model(coords={"channel": ["one"]}) as model:
        pmd.HalfNormal("beta", sigma=1.0, dims="channel")

    df_lift_test = pd.DataFrame(
        {
            "channel": ["one"],
            "x": [0.0],
            "delta_x": [1.0],
            "delta_y": [1.0],
            "sigma": [0.5],
        }
    )
    with pytest.raises(ValueError, match="requires a `nu` parameter"):
        add_saturation_observations(
            df_lift_test,
            variable_mapping={"beta": "beta"},
            saturation_function=lambda x, beta: beta * x,
            model=model,
            likelihood=Prior("StudentT"),
        )


def test_lift_likelihood_resolver_validates_legacy_and_invalid_inputs() -> None:
    with pytest.warns(DeprecationWarning, match="distribution class"):
        resolved = _resolve_likelihood(pmd.Gamma)
    assert resolved.distribution == "Gamma"

    with pytest.raises(ValueError, match="Specify only one"):
        _resolve_likelihood(Prior("Normal"), pmd.Gamma)

    with pytest.raises(TypeError, match=r"must be a pymc_extras.prior.Prior"):
        _resolve_likelihood("Normal")  # type: ignore[arg-type]


def test_gamma_likelihood_rejects_nonpositive_spend_change() -> None:
    with pm.Model(coords={"channel": ["one"]}) as model:
        pmd.HalfNormal("beta", sigma=1.0, dims="channel")

    df_lift_test = pd.DataFrame(
        {
            "channel": ["one"],
            "x": [0.0],
            "delta_x": [-1.0],
            "delta_y": [1.0],
            "sigma": [0.5],
        }
    )
    with pytest.raises(ValueError, match="only valid when the spend changes"):
        add_saturation_observations(
            df_lift_test,
            variable_mapping={"beta": "beta"},
            saturation_function=lambda x, beta: beta * x,
            model=model,
            likelihood=Prior("Gamma"),
        )


def test_gamma_likelihood_rejects_negative_initial_model_lift() -> None:
    with pm.Model(coords={"channel": ["one"]}) as model:
        pmd.HalfNormal("beta", sigma=1.0, dims="channel")

    df_lift_test = pd.DataFrame(
        {
            "channel": ["one"],
            "x": [0.0],
            "delta_x": [1.0],
            "delta_y": [1.0],
            "sigma": [0.5],
        }
    )
    with pytest.raises(ValueError, match="at the model's initial point"):
        add_saturation_observations(
            df_lift_test,
            variable_mapping={"beta": "beta"},
            saturation_function=lambda x, beta: -beta * x,
            model=model,
            likelihood=Prior("Gamma"),
        )


def test_explicit_gamma_rejects_negative_lift_at_construction() -> None:
    with pm.Model(coords={"channel": ["one"]}) as model:
        pmd.Normal("beta", mu=1.0, sigma=0.1, dims="channel")

    df_lift_test = pd.DataFrame(
        {
            "channel": ["one", "one"],
            "x": [0.0, 2.0],
            "delta_x": [1.0, -1.0],
            "delta_y": [1.0, -0.5],
            "sigma": [0.5, 0.5],
        }
    )
    with pytest.raises(ValueError, match="Gamma lift likelihood requires positive"):
        with pytest.warns(DeprecationWarning, match="`dist` argument is deprecated"):
            add_saturation_observations(
                df_lift_test,
                variable_mapping={"beta": "beta"},
                saturation_function=lambda x, beta: beta * x,
                model=model,
                dist=pmd.Gamma,
            )


@pytest.fixture(scope="module")
def df_lift_test() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "date": pd.to_datetime(["2020-01-01", "2020-01-03"]),
            "geo": ["A", "C"],
            "channel": [1, 2],
        }
    )


@pytest.fixture(scope="module")
def model() -> pm.Model:
    coords = {
        "date": pd.to_datetime(["2020-01-01", "2020-01-02", "2020-01-03"]),
        "channel": [1, 2, 3],
        "geo": ["A", "B", "C"],
    }
    return pm.Model(coords=coords)


def convert_to_lists(indices):
    return {key: value.tolist() for key, value in indices.items()}


@pytest.mark.parametrize(
    "columns, expected",
    [
        pytest.param(["date"], {"date": [0, 2]}, id="columns0-expected0"),
        pytest.param(["channel"], {"channel": [0, 1]}, id="columns1-expected1"),
        pytest.param(["geo"], {"geo": [0, 2]}, id="columns2-expected2"),
        pytest.param(
            ["date", "channel", "geo"],
            {"date": [0, 2], "channel": [0, 1], "geo": [0, 2]},
            id="columns4-expected4",
        ),
    ],
)
def test_exact_row_indices(df_lift_test, model, columns, expected) -> None:
    indices = exact_row_indices(df_lift_test[columns], model)

    assert convert_to_lists(indices) == expected


@pytest.fixture(scope="module")
def df_lift_test_unaligned() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "date": pd.to_datetime(["2020-01-01", "2020-01-03"]),
            "geo": ["A", "Z"],
            "channel": [1000, 2],
        }
    )


def test_exact_row_indices_raises(df_lift_test_unaligned, model) -> None:
    match = r"The following rows of the DataFrame"
    with pytest.raises(UnalignedValuesError, match=match) as res:
        exact_row_indices(df_lift_test_unaligned, model)

    e = res.value

    assert e.unaligned_values == {"geo": [1], "channel": [0]}
    assert e.unaligned_rows == [0, 1]


@pytest.fixture(scope="module")
def fixed_model() -> pm.Model:
    coords = {
        "geo": ["A", "B", "C"],
        "channel": [1, 2],
        "date": pd.to_datetime(["2020-01-01", "2020-01-02", "2020-01-03"]),
    }
    with pm.Model(coords=coords) as model:
        alpha = pm.DiracDelta("alpha", [10, 20], dims="channel")
        beta = pm.DiracDelta("beta", [1, 2, 3], dims="geo")
        gamma = pm.Deterministic(
            "gamma", alpha + beta[:, None], dims=("geo", "channel")
        )
        delta = pm.DiracDelta("delta", [1, 2, 3], dims="date")
        pm.Deterministic(
            "epsilon",
            delta[:, None, None] * gamma,
            dims=("date", "geo", "channel"),
        )
    return model


@pytest.fixture(scope="module")
def indices():
    return {
        "geo": [0, 2, 1],
        "channel": [0, 1, 0],
        "date": [2, 1, 0],
    }


def test_lift_test_missing_coords(df_lift_test) -> None:
    """Test that KeyError is raised when coords are missing from the model."""
    with pytest.raises(
        KeyError, match=r"The coords \['date', 'geo', 'channel'\] are not in the model"
    ):
        df_lift_test.pipe(exact_row_indices, model=pm.Model())


def test_lift_test_missing_single_coord(fixed_model) -> None:
    """Test that KeyError is raised with correct message for a single missing coord."""
    df_test = pd.DataFrame(
        {
            "date": fixed_model.coords["date"][:2],
            "channel": fixed_model.coords["channel"],
            "missing_coord": ["X", "Y"],  # This coord won't be in the model
        }
    )

    match = r"The coord \['missing_coord'\] is not in the model"
    with pytest.raises(KeyError, match=match):
        exact_row_indices(df_test, fixed_model)


def test_lift_test_missing_multiple_coords(fixed_model) -> None:
    """Test that KeyError is raised with correct message for multiple missing coords."""
    df_test = pd.DataFrame(
        {
            "channel": fixed_model.coords["channel"],
            "missing1": ["A", "B"],
            "missing2": ["X", "Y"],
        }
    )

    match = r"The coords \['missing1', 'missing2'\] are not in the model"
    with pytest.raises(KeyError, match=match):
        exact_row_indices(df_test, fixed_model)


@pytest.fixture(scope="module")
def df_lift_test_with_numerics(df_lift_test) -> pd.DataFrame:
    return df_lift_test.assign(
        x=100,
        delta_x=50,
        delta_y=0.1,
        sigma=0.15,
    )


@pytest.fixture(scope="module")
def mock_channel_pipeline() -> Pipeline:
    pipeline = Pipeline(steps=[("scaler", MaxAbsScaler())])

    max_value = np.array([1, 2, 3])
    n_channels = len(max_value)
    pipeline.fit(np.ones((5, n_channels)) * max_value)

    return pipeline


def test_scale_channel_lift_measurements(mock_channel_pipeline) -> None:
    df_lift_test = pd.DataFrame(
        {
            "channel": ["organic", "organic", "social"],
            "x": [1, 2, 3],
        }
    ).assign(delta_x=1)
    channel_columns = ["organic", "paid", "social"]

    result = scale_channel_lift_measurements(
        df_lift_test=df_lift_test,
        channel_col="channel",
        channel_columns=channel_columns,
        transform=mock_channel_pipeline.transform,
    )

    pd.testing.assert_frame_equal(
        result,
        pd.DataFrame(
            {
                "channel": ["organic", "organic", "social"],
                "x": [1.0, 2.0, 1.0],
                "delta_x": [1.0, 1.0, 1 / 3],
            }
        ),
    )


@pytest.fixture(scope="module")
def mock_target_pipeline() -> Pipeline:
    pipeline = Pipeline(steps=[("scaler", MaxAbsScaler())])

    max_value = 3

    pipeline.fit(np.ones((5, 1)) * max_value)

    return pipeline


def test_scale_target_for_lift_measurements(mock_target_pipeline) -> None:
    target = pd.Series([0, 3, 6, 9])

    result = scale_target_for_lift_measurements(
        target=target,
        transform=mock_target_pipeline.transform,
    )

    pd.testing.assert_series_equal(
        result,
        pd.Series([0, 1, 2, 3], dtype="float64"),
    )


def test_works_with_negative_delta(df_lift_test_with_numerics) -> None:
    df_lift_test_with_numerics_negative = df_lift_test_with_numerics.assign(
        delta_x=lambda row: row["delta_x"] * -1,
        delta_y=lambda row: row["delta_y"] * -1,
    )

    alpha_dims = "date"
    coords = {
        "date": pd.to_datetime(["2020-01-01", "2020-01-02", "2020-01-03"]),
        "channel": [0, 1, 2],
    }
    with pm.Model(coords=coords) as model:
        pmd.HalfNormal("saturation_alpha", dims=alpha_dims)
        pmd.HalfNormal("saturation_lam", dims="channel")

        add_lift_measurements_to_likelihood_from_saturation(
            df_lift_test=df_lift_test_with_numerics_negative,
            saturation=MichaelisMentenSaturation(),
        )

    assert "lift_measurements" in model

    try:
        with model:
            pm.sample(draws=10, tune=10)
    except pm.SamplingError:
        pytest.fail("Negative delta values caused a sampling error.")


def test_assert_monotonic_is_deprecated() -> None:
    delta_x = pd.Series([1, 2, 3])
    delta_y = pd.Series([1, -2, 3])

    with pytest.warns(DeprecationWarning, match="signed lift estimates are supported"):
        with pytest.raises(NonMonotonicError, match="not monotonic"):
            assert_monotonic(delta_x, delta_y)


def saturation_functions() -> list[SaturationTransformation]:
    transformations = [
        LogisticSaturation(),
        MichaelisMentenSaturation(),
        HillSaturation(),
    ]
    for transformation in transformations:
        transformation.set_dims_for_all_priors("channel")

    return transformations


@pytest.mark.parametrize(
    "saturation",
    saturation_functions(),
)
def test_create_time_varying_saturation_scales(saturation) -> None:
    kwargs = {name: 0.5 for name in saturation.default_priors.keys()}

    xx = DataArray(np.linspace(0, 1, 20), dims=("x",))
    yy = fast_eval(saturation.function(xx, **kwargs))

    MULTIPLIER = 3.5
    function, _ = create_time_varying_saturation(saturation, "time_varying_name")
    yy_tv = fast_eval(function(xx, **kwargs, time_varying=MULTIPLIER))

    np.testing.assert_allclose(MULTIPLIER * yy, yy_tv)


@pytest.mark.parametrize(
    "time_varying_variable_name",
    [
        "time_varying",
        "media_latent_multiplier",
    ],
)
@pytest.mark.parametrize(
    "saturation",
    saturation_functions(),
)
def test_create_time_varying_saturation_correct_variable_mapping(
    time_varying_variable_name, saturation
) -> None:
    _, variable_mapping = create_time_varying_saturation(
        saturation, time_varying_variable_name
    )

    assert variable_mapping == {
        **saturation.variable_mapping,
        "time_varying": time_varying_variable_name,
    }


@pytest.mark.parametrize("time_varying_var_name", ["tvp", None])
@pytest.mark.parametrize("saturation", saturation_functions())
def test_add_lift_measurements_to_likelihood_from_saturation(
    time_varying_var_name, saturation
) -> None:
    df_lift_tests = pd.DataFrame(
        {
            "x": [1, 2, 3],
            "delta_x": [0.1, 0.2, 0.3],
            "sigma": [0.1, 0.2, 0.3],
            "delta_y": [0.1, 0.2, 0.3],
            "channel": ["organic", "paid", "social"],
        }
    )

    if time_varying_var_name is not None:
        df_lift_tests["date"] = [1, 2, 3]

    coords = {
        "channel": ["organic", "paid", "social"],
        "date": [1, 2, 3, 4],
    }
    with pm.Model(coords=coords) as model:
        saturation._create_distributions()

        if time_varying_var_name is not None:
            tvp_raw = pmd.Normal("tvp_raw", dims="date")
            pmd.Deterministic(time_varying_var_name, pmd.math.exp(tvp_raw))

    assert "lift_measurements" not in model

    add_lift_measurements_to_likelihood_from_saturation(
        df_lift_tests,
        saturation=saturation,
        time_varying_var_name=time_varying_var_name,
        model=model,
    )

    assert "lift_measurements" in model


def test_tvp_needs_date_in_lift_tests() -> None:
    df_lift_tests = pd.DataFrame(
        {
            "x": [1, 2, 3],
            "delta_x": [0.1, 0.2, 0.3],
            "sigma": [0.1, 0.2, 0.3],
            "delta_y": [0.1, 0.2, 0.3],
            "channel": ["organic", "paid", "social"],
        }
    )

    saturation = saturation_functions()[0]

    time_varying_var_name = "tvp"
    coords = {
        "channel": ["organic", "paid", "social"],
        "date": [1, 2, 3, 4],
    }
    with pm.Model(coords=coords) as model:
        saturation._create_distributions()

        tvp_raw = pmd.Normal("tvp_raw", dims="date")
        pmd.Deterministic(time_varying_var_name, pmd.math.exp(tvp_raw))

    assert "lift_measurements" not in model

    match = r"The value"
    with pytest.raises(KeyError, match=match):
        add_lift_measurements_to_likelihood_from_saturation(
            df_lift_tests,
            saturation=saturation,
            time_varying_var_name=time_varying_var_name,
            model=model,
        )


def test_tvp_needs_exact_date() -> None:
    df_lift_tests = pd.DataFrame(
        {
            "x": [1, 2, 3],
            "delta_x": [0.1, 0.2, 0.3],
            "sigma": [0.1, 0.2, 0.3],
            "delta_y": [0.1, 0.2, 0.3],
            "channel": ["organic", "paid", "social"],
            "date": [1, 2, 5],
        }
    )
    saturation = saturation_functions()[0]

    time_varying_var_name = "tvp"
    coords = {
        "channel": ["organic", "paid", "social"],
        "date": [1, 2, 3, 4],
    }
    with pm.Model(coords=coords) as model:
        saturation._create_distributions()

        tvp_raw = pmd.Normal("tvp_raw", dims="date")
        pmd.Deterministic(time_varying_var_name, pmd.math.exp(tvp_raw))

    assert "lift_measurements" not in model

    match = r"The following rows of the DataFrame are not aligned.*columns: "
    with pytest.raises(
        UnalignedValuesError,
        match=match,
    ) as res:
        add_lift_measurements_to_likelihood_from_saturation(
            df_lift_tests,
            saturation=saturation,
            time_varying_var_name=time_varying_var_name,
            model=model,
        )

    assert res.value.unaligned_values == {"date": [2]}


def test_scale_lift_measurements(df_lift_test_with_numerics) -> None:
    result = scale_lift_measurements(
        df_lift_test=df_lift_test_with_numerics,
        channel_col="channel",
        channel_columns=[0, 1, 2],
        channel_transform=lambda x: x * 2,
        target_transform=lambda x: x / 2,
    )

    expected = df_lift_test_with_numerics.assign(
        x=lambda row: row["x"] * 2.0,
        delta_x=lambda row: row["delta_x"] * 2.0,
        delta_y=lambda row: row["delta_y"] / 2,
        sigma=lambda row: row["sigma"] / 2,
    ).loc[
        :,
        ["channel", "x", "delta_x", "delta_y", "sigma"]
        + (["date"] if "date" in df_lift_test_with_numerics.columns else []),
    ]

    pd.testing.assert_frame_equal(
        result,
        expected,
        check_like=True,
    )


@pytest.fixture
def dummy_mmm_model():
    # Create sample data for dummy model
    df = pd.DataFrame(
        {
            "date": pd.to_datetime(pd.date_range("2024-01-01", periods=52)),
            "organic": np.random.rand(52) * 520,
            "paid": np.random.rand(52) * 200,
            "social": np.random.rand(52) * 50,
            "y": np.random.rand(52) * 500,  # target variable
        }
    )
    X = df[["date", "organic", "paid", "social"]]
    y = df["y"]
    # Initialize model
    model = MMM(
        date_column="date",
        adstock=GeometricAdstock(l_max=6),
        saturation=LogisticSaturation(),
        channel_columns=["organic", "paid", "social"],
        time_varying_media=True,  # trigger the condition
    )
    # Build the model
    model.build_model(X, y)
    return model


@pytest.mark.xfail(reason="Multidimensional MMM does not add mising date column")
def test_adds_date_column_if_missing(dummy_mmm_model):
    df_lift_test = pd.DataFrame(
        {
            "x": [1, 2, 3],
            "delta_x": [0.1, 0.2, 0.3],
            "sigma": [0.1, 0.2, 0.3],
            "delta_y": [0.1, 0.2, 0.3],
            "channel": ["organic", "paid", "social"],
        }
    )

    # Make sure the column is missing initially
    assert "date" not in df_lift_test.columns

    # Run the method (it should handle date patching internally)
    dummy_mmm_model.add_lift_test_measurements(df_lift_test)

    # Check if the date was added inside the function
    assert dummy_mmm_model._last_lift_test_df["date"].notna().all()


@pytest.mark.parametrize("target_per_cost", [False, True])
@pytest.mark.parametrize(
    "likelihood",
    [
        None,
        Prior("StudentT", nu=4),
        Prior("StudentT", nu=pt.constant(4.0)),
        Prior("LogNormal"),
    ],
    ids=["normal", "studentt", "studentt-tensor-nu", "lognormal"],
)
def test_add_cost_per_target_observations_ratio_direction(
    dummy_mmm_model, target_per_cost, likelihood
):
    """`target_per_cost` flips mean(cost)/mean(target) to mean(target)/mean(cost).

    Every family is centred on that ratio with ``sigma`` read as the standard
    error of the table value: ``Normal`` and ``StudentT`` take it as is,
    ``LogNormal`` as the log-scale width ``sigma / target`` (the table's
    target, not the model ratio).
    """
    model = dummy_mmm_model.model

    dates = model.coords["date"]
    channels = model.coords["channel"]
    # Non-constant series so that the ratio of means differs from the mean of
    # per-date ratios, pinning down which of the two the implementation uses.
    cost_values = np.linspace(10.0, 50.0, len(dates) * len(channels)).reshape(
        len(dates), len(channels)
    )
    target_values = np.linspace(4.0, 1.0, len(dates) * len(channels)).reshape(
        len(dates), len(channels)
    )
    cost = as_xtensor(cost_values, dims=("date", "channel"))
    target = as_xtensor(target_values, dims=("date", "channel"))
    cost_mean = cost_values.mean(axis=0)
    target_mean = target_values.mean(axis=0)

    target_column = "roas" if target_per_cost else "cost_per_target"
    calibration_df = pd.DataFrame(
        {
            "channel": [channels[0], channels[1]],
            target_column: [1.0, 2.0],
            "sigma": [0.5, 0.5],
        }
    )

    add_cost_per_target_observations(
        calibration_df=calibration_df,
        model=model,
        cost_value=cost,
        target_value=target,
        target_column=target_column,
        name_prefix="ratio_calibration",
        target_per_cost=target_per_cost,
        likelihood=likelihood,
    )

    # Ratio of means over dates for the two calibrated channels, not the mean
    # of per-date ratios.
    expected_mu = (
        target_mean[:2] / cost_mean[:2]
        if target_per_cost
        else cost_mean[:2] / target_mean[:2]
    )
    observed = calibration_df[target_column].to_numpy()
    sigma = calibration_df["sigma"].to_numpy()

    logp = fast_eval(
        pm.logp(
            model["ratio_calibration"],
            as_xtensor(observed, dims=("_ratio_calibration",)),
        )
    )
    if likelihood is None:
        expected_logp = stats.norm.logpdf(observed, loc=expected_mu, scale=sigma)
    elif likelihood.distribution == "StudentT":
        expected_logp = stats.t.logpdf(observed, df=4, loc=expected_mu, scale=sigma)
    else:
        expected_logp = stats.lognorm.logpdf(
            observed, s=sigma / observed, scale=expected_mu
        )
    np.testing.assert_allclose(logp, expected_logp, rtol=1e-6)


def _constant_cost_and_target(model, cost_level=30.0, target_level=1.0):
    shape = (len(model.coords["date"]), len(model.coords["channel"]))
    cost = as_xtensor(np.full(shape, cost_level), dims=("date", "channel"))
    target = as_xtensor(np.full(shape, target_level), dims=("date", "channel"))
    return cost, target


@pytest.mark.parametrize(
    ("likelihood", "match"),
    [
        pytest.param(
            Prior("Normal", sigma=1.0),
            "Do not pass `sigma` in `likelihood`",
            id="sigma",
        ),
        pytest.param(
            Prior("Normal", mu=0.0), "Do not pass `mu` in `likelihood`", id="mu"
        ),
        pytest.param(
            Prior("Normal", dims="channel"),
            "Do not pass `dims` in `likelihood`",
            id="dims",
        ),
        pytest.param(Prior("StudentT"), "requires a `nu` parameter", id="no-nu"),
        pytest.param(
            Prior("Gamma"),
            "Gamma distribution is not supported as a calibration likelihood",
            id="gamma",
        ),
        pytest.param(
            Prior("HalfNormal"),
            "HalfNormal distribution is not supported",
            id="halfnormal",
        ),
        pytest.param(
            Prior("Normal", transform="log"),
            "Do not pass `transform` in `likelihood`",
            id="transform",
        ),
        pytest.param(
            Prior("Normal", tau=4.0), "Do not pass `tau` in `likelihood`", id="tau"
        ),
        pytest.param(
            Prior("LogNormal", tau=4.0),
            "Do not pass `tau` in `likelihood`",
            id="lognormal-tau",
        ),
        pytest.param(
            Prior("StudentT", nu=4, lam=2.0),
            "Do not pass `lam` in `likelihood`",
            id="lam",
        ),
        pytest.param(
            Prior("StudentT", nu=4, centered=False),
            "Do not pass `centered=False` in `likelihood`",
            id="non-centered",
        ),
        pytest.param(
            Prior("StudentT", nu=Prior("Gamma", alpha=2, beta=0.1, dims="channel")),
            "Do not pass `dims` or arrays in `nu`",
            id="nu-dims",
        ),
        pytest.param(
            Prior(
                "StudentT",
                nu=Prior("Gamma", mu=Prior("HalfNormal", dims="channel"), sigma=1),
            ),
            "Do not pass `dims` or arrays in `nu`",
            id="nu-hyperprior-dims",
        ),
        pytest.param(
            Prior("StudentT", nu=np.array([4.0, 4.0])),
            "Do not pass `dims` or arrays in `nu`",
            id="nu-array",
        ),
        pytest.param(
            Prior("StudentT", nu=Prior("Gamma", alpha=[2.0, 3.0], beta=0.1)),
            "Do not pass `dims` or arrays in `nu`",
            id="nu-hyperprior-array",
        ),
        pytest.param(
            Prior(
                "StudentT",
                nu=Scaled(
                    Prior("Gamma", mu=Prior("HalfNormal", dims="channel"), sigma=1),
                    factor=2.0,
                ),
            ),
            "Do not pass `dims` or arrays in `nu`",
            id="nu-wrapper-dims",
        ),
        pytest.param(
            Prior("StudentT", nu=0),
            "`nu` must be a positive finite number",
            id="nu-zero",
        ),
        pytest.param(
            Prior("StudentT", nu=pt.constant(-2.0)),
            "`nu` must be a positive finite number",
            id="nu-negative-tensor",
        ),
        pytest.param(
            Prior("StudentT", nu=Prior("Normal", mu=1, sigma=2)),
            "a Normal prior on it can be negative",
            id="nu-real-line-prior",
        ),
    ],
)
def test_add_cost_per_target_observations_refuses_bad_likelihood(
    dummy_mmm_model, likelihood, match
):
    """A likelihood whose contents the table decides is refused before any graph change."""
    model = dummy_mmm_model.model
    cost, target = _constant_cost_and_target(model)
    calibration_df = pd.DataFrame(
        {
            "channel": [model.coords["channel"][0]],
            "cost_per_target": [30.0],
            "sigma": [2.0],
        }
    )
    names, coords = set(model.named_vars), dict(model.coords)
    with pytest.raises(ValueError, match=match):
        add_cost_per_target_observations(
            calibration_df,
            model=model,
            cost_value=cost,
            target_value=target,
            likelihood=likelihood,
        )
    assert set(model.named_vars) == names
    assert model.coords == coords


def test_add_cost_per_target_observations_rejects_non_prior_likelihood(
    dummy_mmm_model,
):
    model = dummy_mmm_model.model
    cost, target = _constant_cost_and_target(model)
    calibration_df = pd.DataFrame(
        {
            "channel": [model.coords["channel"][0]],
            "cost_per_target": [30.0],
            "sigma": [2.0],
        }
    )
    with pytest.raises(TypeError, match=r"must be a pymc_extras\.prior\.Prior"):
        add_cost_per_target_observations(
            calibration_df,
            model=model,
            cost_value=cost,
            target_value=target,
            likelihood=pmd.LogNormal,
        )


@pytest.mark.parametrize("target", [0.0, -2.0])
def test_add_cost_per_target_observations_lognormal_refuses_nonpositive_target(
    dummy_mmm_model, target
):
    """LogNormal needs a positive table value; the real-line families accept it."""
    model = dummy_mmm_model.model
    cost, target_value = _constant_cost_and_target(model)
    calibration_df = pd.DataFrame(
        {
            "channel": [model.coords["channel"][0]],
            "cost_per_target": [target],
            "sigma": [2.0],
        }
    )
    names, coords = set(model.named_vars), dict(model.coords)
    with pytest.raises(ValueError, match=r"LogNormal.*positive calibration values"):
        add_cost_per_target_observations(
            calibration_df,
            model=model,
            cost_value=cost,
            target_value=target_value,
            likelihood=Prior("LogNormal"),
        )
    assert set(model.named_vars) == names
    assert model.coords == coords

    add_cost_per_target_observations(
        calibration_df,
        model=model,
        cost_value=cost,
        target_value=target_value,
        likelihood=Prior("Normal"),
    )
    assert "cpt_calibration" in {rv.name for rv in model.observed_RVs}


def test_add_cost_per_target_observations_lognormal_floor_is_the_same_both_ways():
    """A negative contribution gets a finite LogNormal penalty in either direction.

    With a real-line channel prior the initial point can be positive and the
    sampler still reach a negative contribution. Each mean is floored before
    the log, so a CPA table and the ROAS table holding its reciprocals give
    the same term there, as they do for positive contributions.
    """
    spend_values = np.array([[1.0, 2.0], [2.0, 3.0], [3.0, 4.0]])
    logps = {}
    for target_per_cost in (False, True):
        with pm.Model(coords={"date": [0, 1, 2], "channel": ["a", "b"]}) as model:
            pmd.Data("channel_data", spend_values, dims=("date", "channel"))
            beta = pmd.Normal("beta", mu=1.0, sigma=1.0, dims="channel")
        cost = as_xtensor(spend_values, dims=("date", "channel"))
        column = "roas" if target_per_cost else "cost_per_target"
        values = np.array([1.0, 2.0])
        add_cost_per_target_observations(
            pd.DataFrame(
                {
                    "channel": ["a", "b"],
                    column: values if target_per_cost else 1 / values,
                    "sigma": 0.1 * (values if target_per_cost else 1 / values),
                }
            ),
            model=model,
            cost_value=cost,
            target_value=cost * beta,
            target_column=column,
            target_per_cost=target_per_cost,
            likelihood=Prior("LogNormal"),
        )
        logp = model.compile_logp(vars=[model["cpt_calibration"]], sum=False)
        logps[target_per_cost] = [
            float(np.sum(logp({"beta": np.array([b, 1.0])})))
            for b in (1.0, 0.001, -0.5)
        ]
    assert np.isfinite(logps[True]).all()
    # The two tables differ by a constant (the log-Jacobian of the reciprocal).
    np.testing.assert_allclose(np.diff(logps[False]), np.diff(logps[True]), rtol=1e-9)


@pytest.mark.parametrize("target_per_cost", [False, True])
@pytest.mark.parametrize("zero", ["spend", "contribution"])
def test_add_cost_per_target_observations_lognormal_refuses_nonpositive_ratio(
    target_per_cost, zero
):
    """A calibrated row with zero mean spend or zero mean contribution is refused.

    Either gives LogNormal no positive ratio to take the log of, whichever
    way the table is written: zero spend makes the cost-per-target ratio
    zero, and a zero contribution leaves it at the clip floor of its
    denominator. The check runs at the initial point, before the coordinate
    and the observed variable are added; ``Normal`` accepts the same table.
    """
    spend_values = np.array([[1.0, 2.0], [2.0, 3.0], [3.0, 4.0]])
    if zero == "spend":
        spend_values[:, 0] = 0.0
    coords = {"date": [0, 1, 2], "channel": ["a", "b"]}
    with pm.Model(coords=coords) as model:
        spend = pmd.Data("channel_data", spend_values, dims=("date", "channel"))
        beta = pmd.HalfNormal("beta", dims="channel")
        # Channel `a` contributes nothing when `zero == "contribution"`.
        mask = as_xtensor(
            np.array([0.0 if zero == "contribution" else 1.0, 1.0]), dims=("channel",)
        )
        contribution = spend * beta * mask
    cost = as_xtensor(spend_values, dims=("date", "channel"))
    target_column = "roas" if target_per_cost else "cost_per_target"
    calibration_df = pd.DataFrame(
        {"channel": ["a", "b"], target_column: [1.0, 2.0], "sigma": [0.1, 0.2]}
    )
    kwargs = dict(
        model=model,
        cost_value=cost,
        target_value=contribution,
        target_column=target_column,
        target_per_cost=target_per_cost,
    )

    names, model_coords = set(model.named_vars), dict(model.coords)
    with pytest.raises(
        ValueError, match=r"positive model-implied ratio.*initial point.*Rows \[0\]"
    ):
        add_cost_per_target_observations(
            calibration_df, likelihood=Prior("LogNormal"), **kwargs
        )
    assert set(model.named_vars) == names
    assert model.coords == model_coords
    assert not model.observed_RVs

    add_cost_per_target_observations(
        calibration_df.iloc[[1]], likelihood=Prior("LogNormal"), **kwargs
    )
    assert "cpt_calibration" in {rv.name for rv in model.observed_RVs}
    assert np.isfinite(model.compile_logp()(model.initial_point()))

    add_cost_per_target_observations(
        calibration_df, name_prefix="normal", likelihood=Prior("Normal"), **kwargs
    )
    assert "normal" in {rv.name for rv in model.observed_RVs}


def test_add_cost_per_target_observations_missing_columns(dummy_mmm_model):
    """Test that KeyError is raised when required columns are missing from calibration_df."""
    model = dummy_mmm_model.model
    channels = model.coords["channel"]

    dates = model.coords["date"]
    cost = as_xtensor(
        np.full((len(dates), len(channels)), 30.0, dtype=float),
        dims=("date", "channel"),
    )
    target = as_xtensor(
        np.ones((len(dates), len(channels)), dtype=float),
        dims=("date", "channel"),
    )

    calibration_df = pd.DataFrame(
        {
            "channel": [channels[0], channels[1]],
            "cost_per_target": [30.0, 45.0],
        }
    )

    match = r"Missing required columns in calibration_df: \['sigma'\]"
    with pytest.raises(KeyError, match=match):
        add_cost_per_target_observations(
            calibration_df=calibration_df,
            model=model,
            cost_value=cost,
            target_value=target,
            name_prefix="cpt_calibration",
        )

    calibration_df_minimal = pd.DataFrame({"channel": [channels[0], channels[1]]})

    match = (
        r"Missing required columns in calibration_df: \['cost_per_target', 'sigma'\]"
    )
    with pytest.raises(KeyError, match=match):
        add_cost_per_target_observations(
            calibration_df=calibration_df_minimal,
            model=model,
            cost_value=cost,
            target_value=target,
            name_prefix="cpt_calibration",
        )


@pytest.fixture(scope="module")
def fitted_mmm_with_cpt(mock_pymc_sample):
    """MMM built, calibrated via add_cost_per_target_calibration, then fitted."""
    np.random.seed(42)
    n_train = 40
    channels = ["organic", "paid", "social"]

    df_train = pd.DataFrame(
        {
            "date": pd.to_datetime(pd.date_range("2024-01-01", periods=n_train)),
            "organic": np.random.rand(n_train) * 520,
            "paid": np.random.rand(n_train) * 200,
            "social": np.random.rand(n_train) * 50,
            "y": np.random.rand(n_train) * 500,
        }
    )

    X_train = df_train[["date", *channels]]
    y_train = df_train["y"]

    mmm = MMM(
        date_column="date",
        adstock=GeometricAdstock(l_max=4),
        saturation=LogisticSaturation(),
        channel_columns=channels,
    )
    mmm.build_model(X_train, y_train)
    mmm.add_original_scale_contribution_variable(["channel_contribution"])

    calibration_df = pd.DataFrame(
        {
            "channel": [channels[0], channels[1]],
            "cost_per_target": [25.0, 35.0],
            "sigma": [3.0, 4.0],
        }
    )
    mmm.add_cost_per_target_calibration(
        data=df_train,
        calibration_data=calibration_df,
    )

    assert "cpt_calibration" in [rv.name for rv in mmm.model.observed_RVs]

    mmm.fit(X_train, y_train, draws=25, tune=25, chains=1, random_seed=42)
    return mmm, df_train


def _assert_posterior_predictive(posterior_pred, expected_dates):
    assert "y" in posterior_pred
    assert set(posterior_pred["y"].dims) == {"sample", "date"}
    np.testing.assert_array_equal(
        posterior_pred.coords["date"].values,
        expected_dates,
    )
    assert not np.isnan(posterior_pred["y"].values).any()


def test_posterior_predictive_in_sample_with_cpt(fitted_mmm_with_cpt):
    mmm, df_train = fitted_mmm_with_cpt
    X_train = df_train[["date", "organic", "paid", "social"]]

    posterior_pred = mmm.sample_posterior_predictive(
        X_train, extend_idata=False, random_seed=42
    )
    _assert_posterior_predictive(posterior_pred, X_train["date"].values)


def test_posterior_predictive_out_of_sample_with_cpt(fitted_mmm_with_cpt):
    mmm, df_train = fitted_mmm_with_cpt
    np.random.seed(99)
    n_test = 10

    df_test = pd.DataFrame(
        {
            "date": pd.to_datetime(
                pd.date_range(
                    start=df_train["date"].max() + pd.Timedelta(days=1),
                    periods=n_test,
                )
            ),
            "organic": np.random.rand(n_test) * 520,
            "paid": np.random.rand(n_test) * 200,
            "social": np.random.rand(n_test) * 50,
        }
    )
    X_test = df_test[["date", "organic", "paid", "social"]]

    posterior_pred = mmm.sample_posterior_predictive(
        X_test, extend_idata=False, random_seed=42
    )
    _assert_posterior_predictive(posterior_pred, X_test["date"].values)


def test_add_cost_per_target_potentials_emits_deprecation_warning(dummy_mmm_model):
    model = dummy_mmm_model

    dates = model.model.coords["date"]
    channels = model.model.coords["channel"]
    cost = as_xtensor(
        np.full((len(dates), len(channels)), 30.0, dtype=float),
        dims=("date", "channel"),
    )
    target = as_xtensor(
        np.ones((len(dates), len(channels)), dtype=float),
        dims=("date", "channel"),
    )

    calibration_df = pd.DataFrame(
        {
            "channel": [channels[0], channels[1]],
            "cost_per_target": [30.0, 45.0],
            "sigma": [2.0, 3.0],
        }
    )

    with pytest.warns(
        FutureWarning, match="add_cost_per_target_potentials is deprecated"
    ):
        add_cost_per_target_potentials(
            calibration_df=calibration_df,
            model=model.model,
            cost_value=cost,
            target_value=target,
            name_prefix="cpt_calibration",
            likelihood=Prior("LogNormal"),
        )

    observed = model.model["cpt_calibration"]
    assert observed in model.model.observed_RVs
    # The alias forwards `likelihood`: a LogNormal is centred on log(30 / 1).
    logp = fast_eval(
        pm.logp(
            observed, as_xtensor(np.array([30.0, 45.0]), dims=("_cpt_calibration",))
        )
    )
    expected = stats.lognorm.logpdf(
        [30.0, 45.0], s=np.array([2.0, 3.0]) / np.array([30.0, 45.0]), scale=30.0
    )
    np.testing.assert_allclose(logp, expected, rtol=1e-6)


@pytest.mark.parametrize("column", ["x", "delta_x", "delta_y", "sigma"])
@pytest.mark.parametrize("bad_value", [np.nan, np.inf, -np.inf])
def test_lift_rejects_nonfinite_measurements_before_model_mutation(column, bad_value):
    with pm.Model(coords={"channel": ["one"]}) as model:
        pmd.HalfNormal("beta", sigma=1.0, dims="channel")
    frame = pd.DataFrame(
        {
            "channel": ["one", "one"],
            "x": [1.0, 1.0],
            "delta_x": [0.2, 0.2],
            "delta_y": [0.1, 0.1],
            "sigma": [0.05, 0.05],
        }
    )
    original_value = frame.loc[1, column]
    frame.loc[1, column] = bad_value
    names = set(model.named_vars)
    coords = dict(model.coords)
    with pytest.raises(ValueError, match=rf"'{column}'.*finite real numeric"):
        add_saturation_observations(
            frame,
            variable_mapping={"beta": "beta"},
            saturation_function=lambda x, beta: beta * x,
            model=model,
        )
    assert set(model.named_vars) == names
    assert model.coords == coords
    assert not model.observed_RVs

    frame.loc[1, column] = original_value
    add_saturation_observations(
        frame,
        variable_mapping={"beta": "beta"},
        saturation_function=lambda x, beta: beta * x,
        model=model,
    )
    assert len(model.observed_RVs) == 1
    assert model.rvs_to_values[model["lift_measurements"]].eval().shape == (2,)


@pytest.mark.parametrize("distribution", ["Normal", "StudentT"])
@pytest.mark.parametrize("delta_y", [0.0, -0.1, 1e-12])
@pytest.mark.parametrize("sigma", [0.5, 3.3e-11])
def test_lift_accepts_null_signed_estimates_and_small_uncertainty(
    distribution, delta_y, sigma
):
    with pm.Model(coords={"channel": ["one"]}) as model:
        pmd.HalfNormal("beta", sigma=1.0, dims="channel")
    frame = pd.DataFrame(
        {
            "channel": ["one"],
            "x": [1.0],
            "delta_x": [-0.2],
            "delta_y": [delta_y],
            "sigma": [sigma],
        }
    )
    likelihood = (
        Prior("StudentT", nu=4) if distribution == "StudentT" else Prior("Normal")
    )
    add_saturation_observations(
        frame,
        variable_mapping={"beta": "beta"},
        saturation_function=lambda x, beta: beta * x,
        model=model,
        likelihood=likelihood,
    )
    observed = model["lift_measurements"]
    assert model.rvs_to_values[observed].eval().item() == delta_y
    assert np.isfinite(model.compile_logp(vars=[observed])(model.initial_point()))


@pytest.mark.parametrize("sigma", [0.0, -0.1])
def test_lift_rejects_nonpositive_standard_errors(sigma):
    frame = pd.DataFrame(
        {"x": [1.0], "delta_x": [0.2], "delta_y": [-0.1], "sigma": [sigma]}
    )
    with pytest.raises(ValueError, match=r"'sigma'.*strictly positive"):
        add_saturation_observations(
            frame, variable_mapping={}, saturation_function=lambda x: x
        )


@pytest.mark.parametrize("column", ["cost_per_target", "sigma"])
@pytest.mark.parametrize("bad_value", [np.nan, np.inf, -np.inf])
def test_cost_per_target_rejects_nonfinite_measurements(
    dummy_mmm_model, column, bad_value
):
    model = dummy_mmm_model.model
    shape = (len(model.coords["date"]), len(model.coords["channel"]))
    cost = as_xtensor(np.ones(shape), dims=("date", "channel"))
    target = as_xtensor(np.ones(shape), dims=("date", "channel"))
    frame = pd.DataFrame(
        {
            "channel": [model.coords["channel"][0]],
            "cost_per_target": [2.0],
            "sigma": [0.2],
        }
    )
    frame.loc[0, column] = bad_value
    names = set(model.named_vars)
    coords = set(model.coords)
    with pytest.raises(ValueError, match=rf"'{column}'.*finite real numeric"):
        add_cost_per_target_observations(
            frame, model=model, cost_value=cost, target_value=target
        )

    assert set(model.named_vars) == names
    assert set(model.coords) == coords


@pytest.mark.parametrize("sigma", [0.0, -1.0])
def test_cost_per_target_rejects_nonpositive_standard_errors(dummy_mmm_model, sigma):
    model = dummy_mmm_model.model
    shape = (len(model.coords["date"]), len(model.coords["channel"]))
    cost = as_xtensor(np.ones(shape), dims=("date", "channel"))
    target = as_xtensor(np.ones(shape), dims=("date", "channel"))
    frame = pd.DataFrame(
        {
            "channel": [model.coords["channel"][0]],
            "cost_per_target": [2.0],
            "sigma": [sigma],
        }
    )
    with pytest.raises(ValueError, match=r"'sigma'.*strictly positive"):
        add_cost_per_target_observations(
            frame, model=model, cost_value=cost, target_value=target
        )


@pytest.mark.parametrize(
    "value", ["not numeric", "0.1", 1 + 2j, pd.Timestamp("2026-01-01"), True]
)
@pytest.mark.parametrize("column", ["x", "delta_x", "delta_y", "sigma"])
def test_lift_rejects_nonreal_measurement_dtypes(column, value):
    values = {"x": [1.0], "delta_x": [0.2], "delta_y": [0.1], "sigma": [0.05]}
    values[column] = [value]
    with pytest.raises(ValueError, match=rf"'{column}'.*finite real numeric"):
        add_saturation_observations(
            pd.DataFrame(values), variable_mapping={}, saturation_function=lambda x: x
        )


def test_lift_rejects_nullable_missing_measurements():
    frame = pd.DataFrame(
        {
            "x": [1.0],
            "delta_x": [0.2],
            "delta_y": pd.Series([pd.NA], dtype="Float64"),
            "sigma": [0.05],
        }
    )
    with pytest.raises(ValueError, match=r"'delta_y'.*finite real numeric"):
        add_saturation_observations(
            frame, variable_mapping={}, saturation_function=lambda x: x
        )


def test_cost_per_target_validates_custom_target_before_mutation(dummy_mmm_model):
    model = dummy_mmm_model.model
    names, coords = set(model.named_vars), set(model.coords)
    frame = pd.DataFrame(
        {
            "channel": [model.coords["channel"][0]],
            "custom_target": [np.nan],
            "sigma": [0.2],
        }
    )
    with pytest.raises(ValueError, match=r"'custom_target'.*finite real numeric"):
        add_cost_per_target_observations(
            frame,
            model=model,
            cost_value=None,
            target_value=None,
            target_column="custom_target",
        )
    assert set(model.named_vars) == names
    assert set(model.coords) == coords


def test_cost_per_target_preserves_numeric_string_conversion(dummy_mmm_model):
    model = dummy_mmm_model.model
    frame = pd.DataFrame(
        {
            "channel": [model.coords["channel"][0]],
            "cost_per_target": ["-2.0"],
            "sigma": ["0.2"],
        }
    )
    _, targets, sigmas, likelihood = validate_cost_per_target_rows(frame, model)
    np.testing.assert_allclose(targets, [-2.0])
    np.testing.assert_allclose(sigmas, [0.2])
    assert likelihood == Prior("Normal")


def test_add_saturation_observations_applies_lift_function():
    """The Gamma check runs on the saturation difference, not on the lift.

    ``level`` can be negative, so the check would refuse a lift that reads it.
    """
    df_lift_test = pd.DataFrame(
        {
            "channel": ["a", "b"],
            "x": [1.0, 2.0],
            "delta_x": [0.5, 1.0],
            "delta_y": [0.2, 0.3],
            "sigma": [0.1, 0.1],
        }
    )
    saturation = LogisticSaturation()
    with pm.Model(coords={"channel": ["a", "b"]}) as model:
        pmd.HalfNormal("saturation_lam", dims="channel")
        pmd.HalfNormal("saturation_beta", dims="channel")
        level = pmd.Normal("level")
        add_saturation_observations(
            df_lift_test,
            variable_mapping=saturation.variable_mapping,
            saturation_function=saturation.function,
            likelihood=Prior("Gamma"),
            lift_function=lambda before, after: ptx.math.exp(level) * (after - before),
        )

    names = [
        "lift_measurements_model_estimated_lift",
        "saturation_lam",
        "saturation_beta",
    ]
    lift, lam, beta = model.compile_fn(
        model.replace_rvs_by_values([model[name] for name in names]),
        inputs=model.value_vars,
        on_unused_input="ignore",
    )({**model.initial_point(), "level": np.array(-1.0)})
    x, x_after = df_lift_test["x"], df_lift_test["x"] + df_lift_test["delta_x"]
    difference = beta * (np.tanh(lam * x_after / 2) - np.tanh(lam * x / 2))
    np.testing.assert_allclose(lift, np.exp(-1.0) * difference)


@pytest.mark.parametrize(("column", "hint"), [("date", True), ("geo", False)])
def test_exact_row_indices_names_the_unaligned_column(column, hint):
    dates = pd.date_range("2025-01-06", periods=2, freq="W-MON")
    model = pm.Model(coords={"date": dates, "geo": ["a", "b"]})
    rows = pd.DataFrame({"date": dates, "geo": ["a", "b"]})
    rows[column] = "elsewhere"
    with pytest.raises(UnalignedValuesError, match=rf"columns: \['{column}'\]") as err:
        exact_row_indices(rows, model)
    assert ("pd.to_datetime" in str(err.value)) == hint
