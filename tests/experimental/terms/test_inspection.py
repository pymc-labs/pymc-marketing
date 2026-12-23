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
"""Inspection of mixed SCMs before and after a labeled model build."""

import pymc as pm
import pymc.dims as pmd
import pytest
import xarray as xr
from pymc_extras.prior import Prior
from pytensor.xtensor.type import XTensorVariable

from pymc_marketing.experimental.terms import SCM
from pymc_marketing.mmm import GeometricAdstock
from pymc_marketing.mmm.transformers import ConvMode
from pymc_marketing.terms import Data, Dot, Equation, ModelTerm, Parameter, Transform


class _TrialCounts(ModelTerm):
    @property
    def data_vars(self) -> tuple[str, ...]:
        return ("eligible",)

    def register_data(self, ds: xr.Dataset) -> None:
        pmd.Data("trials", ds["eligible"])

    def create_variable(self) -> XTensorVariable:
        return pm.modelcontext(None)["trials"]


def test_inspection_of_mixed_equations_before_and_after_build() -> None:
    slope = Parameter(
        "slope", Prior("Normal", mu=0, sigma=1, centered=False, dims="market")
    )
    features = Dot(var_name="features", prior=Prior("Normal", dims="feature"))
    probability = Transform(slope + features, pmd.math.sigmoid).named("probability")
    conversions = Equation(
        name="conversions",
        observed="converted",
        likelihood=Prior("Binomial"),
        parameters={"n": _TrialCounts(), "p": probability},
        dims="market",
    )
    mean = (conversions + slope + Data("offset") + Data("offset")).named("mean")
    reading = Equation(
        name="reading",
        observed="measurements",
        mu=mean,
        likelihood=Prior("Normal"),
        parameters={"sigma": Prior("HalfNormal", sigma=1)},
    )
    scm = SCM(reading)

    assert scm.inputs == ("eligible", "features", "offset")
    assert scm.outputs == ("reading",)
    assert scm.parameters == ("slope", "features_beta")
    assert scm.deterministics == ("probability", "mean")
    assert scm.required_history == 0
    expected_terms = {
        "slope": slope,
        "probability": probability,
        "conversions": conversions,
        "mean": mean,
        "reading": reading,
    }
    term_index = scm.terms
    assert term_index.keys() == expected_terms.keys()
    assert all(term_index[name] is term for name, term in expected_terms.items())
    with pytest.raises(TypeError):
        term_index["slope"] = Parameter("other_slope")

    declared = scm.describe()
    assert "not built" in declared
    assert "conversions ~ Binomial (observed='converted'; dims=('market',))" in declared
    assert "reading ~ Normal (observed='measurements'" in declared
    assert "Shared terms: slope" in declared.splitlines()
    assert scm.model is None

    model = scm.build_model(
        xr.Dataset(
            {
                "eligible": ("market", [20, 15]),
                "features": (("market", "feature"), [[0.5], [1.5]]),
                "converted": ("market", [5, 6]),
                "offset": ("market", [0.2, 0.3]),
                "measurements": ("market", [5.4, 6.7]),
            },
            coords={"market": ["north", "south"], "feature": ["score"]},
        )
    )

    assert {rv.name for rv in model.observed_RVs} == {"conversions", "reading"}
    assert "trials" in model.named_vars
    assert scm.inputs == ("eligible", "features", "offset")
    assert set(scm.parameters) == {"slope_offset", "features_beta", "reading_sigma"}
    assert set(scm.deterministics) == {"slope", "probability", "mean"}
    term_index = scm.terms
    assert term_index.keys() == expected_terms.keys()
    assert all(term_index[name] is term for name, term in expected_terms.items())
    built = scm.describe()
    assert "reading ~ Normal (observed='measurements'; dims=('market',))" in built
    assert "market=" in built and "north" in built and "south" in built
    assert "reading_sigma" in built


def test_unnamed_equation_is_visible_once_bound_in_a_scalar_model() -> None:
    scale = Equation(likelihood=Prior("HalfNormal", sigma=1))
    reading = Equation(
        observed="reading",
        mu=0,
        parameters={"sigma": scale},
        likelihood=Prior("Normal"),
    )
    scm = SCM(reading)

    assert tuple(scm.terms) == ("reading",)
    assert scm.parameters == ()
    assert "<unnamed> ~ HalfNormal (latent; dims=())" in scm.describe()

    model = scm.build_model(xr.Dataset({"reading": 1.0}))

    assert [rv.name for rv in model.observed_RVs] == ["reading"]
    assert scm.parameters == ("reading_sigma",)
    assert scm.terms["reading_sigma"] is scale
    assert scm.outputs == ("reading",)
    assert "reading_sigma ~ HalfNormal (latent; dims=())" in scm.describe()


def test_terms_rejects_distinct_objects_with_the_same_name() -> None:
    first = Parameter("location")
    second = Parameter("location")
    scm = SCM(Equation(observed="reading", mu=first + second))

    with pytest.raises(ValueError, match=r"'location'.*two different graph nodes"):
        scm.terms


def test_description_does_not_require_causal_forecast_history() -> None:
    term = Data("signal") >> GeometricAdstock(l_max=3, mode=ConvMode.Before)
    scm = SCM(Equation(observed="reading", mu=term))
    description = scm.describe()
    assert "reading ~ Normal" in description
    assert "Inputs: signal" in description
    assert "Required history: unavailable" in description
    with pytest.raises(ValueError, match="causal"):
        _ = scm.required_history


def test_training_validation_does_not_register_anything_in_an_ambient_model() -> None:
    scm = SCM(Equation(observed="response", mu=Parameter("effect")))
    with pm.Model() as outer:
        intercept = pm.Normal("effect")
        scm.validate(
            xr.Dataset(
                {"response": ("individual", [1.0])}, coords={"individual": ["one"]}
            )
        )
    assert outer.named_vars == {"effect": intercept}
    assert not outer.coords


def test_describe_counts_lookback_along_non_mean_dependencies() -> None:
    class Lag(Transform):
        def __init__(self, term: ModelTerm, rows: int) -> None:
            super().__init__(term, self.shift)
            self.required_history = rows

        def shift(self, values: XTensorVariable) -> XTensorVariable:
            rows = self.required_history
            return pmd.concat(
                [values.isel(batch=slice(rows)) * 0, values.isel(batch=slice(-rows))],
                dim="batch",
            )

    scm = SCM(
        Equation(
            observed="reading",
            mu=Lag(Data("location"), 4),
            likelihood=Prior("Normal"),
            parameters={
                "sigma": Transform(Lag(Lag(Data("scale"), 2), 3), pmd.math.exp)
            },
        )
    )

    assert scm.required_history == 5
    assert "Required history: 5" in scm.describe().splitlines()
