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
"""Structure and conditioning contracts for SCM diagrams."""

import sys
from typing import Literal

import pydot
import pymc.dims as pmd
import pytensor.xtensor as ptx
import pytest
import xarray as xr
from graphviz import Digraph
from pymc_extras.prior import Prior
from pytensor.xtensor.type import XTensorVariable

from pymc_marketing.experimental.terms import SCM
from pymc_marketing.terms import (
    Data,
    Dot,
    Equation,
    ModelTerm,
    Parameter,
    Ref,
    Transform,
    build_param,
)
from pymc_marketing.terms._graph import BuildContext, GraphTerm


def _contents(graph: Digraph) -> tuple[list[str], set[tuple[str, str]]]:
    (parsed,) = pydot.graph_from_dot_data(graph.source)
    labels = {
        node.get_name(): label.removeprefix('"').removesuffix('"')
        for node in parsed.get_nodes()
        if (label := node.get_label()) is not None
    }
    edges = {
        (
            labels[edge.get_source()].partition(r"\n")[0],
            labels[edge.get_destination()].partition(r"\n")[0],
        )
        for edge in parsed.get_edges()
    }
    return list(labels.values()), edges


@pytest.fixture
def joint_model() -> tuple[SCM, xr.Dataset]:
    scale = Parameter("scale", Prior("HalfNormal", sigma=1))
    latent = Equation(
        dims="specimen",
        mu=Dot(
            var_name="probe:signal",
            prior=Prior("Normal", dims="probe"),
            name="weights",
        ),
        likelihood=Prior("Normal", sigma=1),
    )
    reading = Equation(
        name="reading",
        observed="measured_voltage",
        mu=latent,
        likelihood=Prior("Normal"),
        parameters={"sigma": scale},
    )
    decay_shape = Transform(reading + scale * Data("calibration"), pmd.math.exp).named(
        "decay_shape"
    )
    decay = Equation(
        observed="decay_time",
        parameters={"alpha": decay_shape},
        likelihood=Prior("Gamma", beta=2),
    )
    data = xr.Dataset(
        {
            "probe:signal": (("specimen", "probe"), [[1.0, 2.0], [1.5, 0.5]]),
            "calibration": ("specimen", [0.5, 1.0]),
            "measured_voltage": ("specimen", [1.0, 2.0]),
            "decay_time": ("specimen", [0.4, 0.8]),
        },
        coords={"specimen": ["a", "b"], "probe": ["p1", "p2"]},
    )
    return SCM(reading, decay), data


def test_joint_graph_uses_effective_names_and_all_symbolic_likelihood_parameters(
    joint_model: tuple[SCM, xr.Dataset],
) -> None:
    scm, data = joint_model
    declared, declared_edges = _contents(scm.graph())
    (latent,) = [label.partition(r"\n")[0] for label in declared if "latent" in label]
    assert ("weights", latent) in declared_edges
    assert scm.model is None

    scm.build_model(data)
    labels, edges = _contents(scm.graph())
    assert any(
        label.startswith(r"reading_mu\n") and "latent" in label for label in labels
    )
    assert any(
        label.startswith(r"reading\n") and "observed: measured_voltage" in label
        for label in labels
    )
    assert labels.count("scale") == 1
    assert edges == {
        ("probe:signal", "reading_mu"),
        ("weights", "reading_mu"),
        ("reading_mu", "reading"),
        ("scale", "reading"),
        ("reading", "decay_time"),
        ("scale", "decay_time"),
        ("calibration", "decay_time"),
    }

    _, term_edges = _contents(scm.graph("term"))
    assert {
        ("probe:signal", "Dot"),
        ("weights", "Dot"),
        ("Dot", "reading_mu"),
    } <= term_edges
    assert ("weights", "reading_mu") not in term_edges


@pytest.mark.parametrize(
    ("level", "reading_child", "scale_child"),
    [("equation", "decay_time", "decay_time"), ("term", "Sum", "Product")],
)
def test_held_equation_cuts_its_parents_but_not_shared_paths(
    joint_model: tuple[SCM, xr.Dataset],
    level: Literal["equation", "term"],
    reading_child: str,
    scale_child: str,
) -> None:
    scm, data = joint_model
    scm.build_model(data)
    labels, edges = _contents(scm.graph(level, condition_on=("measured_voltage",)))

    assert any(
        label.startswith(r"reading\n") and "held: measured_voltage" in label
        for label in labels
    )
    assert not any(label.startswith(r"reading_mu\n") for label in labels)
    assert {"probe:signal", "weights"}.isdisjoint(labels)
    assert all(target != "reading" for _, target in edges)
    assert ("reading", reading_child) in edges
    assert ("scale", scale_child) in edges


def test_conditions_require_built_observed_equations(
    joint_model: tuple[SCM, xr.Dataset],
) -> None:
    scm, data = joint_model
    with pytest.raises(RuntimeError, match="build_model"):
        scm.graph(condition_on=("measured_voltage",))

    scm.build_model(data)
    with pytest.raises(ValueError, match="reading_mu"):
        scm.graph(condition_on=("reading_mu",))


def test_term_graph_expands_lag_and_wrappers_on_an_undated_axis() -> None:
    class RowLag(GraphTerm):
        required_history = 2

        @property
        def data_vars(self) -> tuple[str, ...]:
            return ("sensor",)

        def _build(self, context: BuildContext) -> XTensorVariable:
            values = context.data("sensor")
            return ptx.concat(
                [
                    values.isel(step=slice(0, 2)) * 0.0,
                    values.isel(step=slice(None, -2)),
                ],
                dim="step",
            )

    scm = SCM(
        Equation(
            observed="total_signal",
            mu=RowLag().named("lagged_signal").sum("step"),
            likelihood=Prior("Normal", sigma=1),
        )
    )
    scm.build_model(
        xr.Dataset(
            {"sensor": ("step", [1.0, 2.0, 3.0]), "total_signal": 1.0},
            coords={"step": [1, 2, 3]},
        )
    )
    labels, edges = _contents(scm.graph("term"))
    assert any(
        label.startswith(r"RowLag\n") and "lookback: 2" in label for label in labels
    )
    assert edges == {
        ("sensor", "RowLag"),
        ("RowLag", "lagged_signal"),
        ("lagged_signal", "SumOver(step)"),
        ("SumOver(step)", "total_signal"),
    }
    _, collapsed_edges = _contents(scm.graph())
    assert collapsed_edges == {("sensor", "total_signal")}


def test_resolved_reference_keeps_one_equation_and_its_conditioning_cut() -> None:
    reading = Equation(name="reading", observed="voltage", mu=Data("probe"))
    result = Equation(observed="result", mu=Ref("reading"))
    scm = SCM(result, reading)
    labels, edges = _contents(scm.graph())
    assert len([label for label in labels if label.startswith(r"reading\n")]) == 1
    assert edges == {("probe", "reading"), ("reading", "result")}
    scm.build_model(xr.Dataset({"voltage": 1.0, "probe": 2.0, "result": 1.1}))
    labels, edges = _contents(scm.graph(condition_on=["voltage"]))
    assert edges == {("reading", "result")}
    assert any(label.startswith(r"reading\nheld") for label in labels)


def test_generated_reference_connects_to_its_nested_publisher_after_build() -> None:
    class Filtered(GraphTerm):
        def __init__(self) -> None:
            self.signal = Data("signal")
            self.offset = Data("offset")
            self.reference = Ref("filtered")

        def dependencies(self) -> tuple[Data, Data, Ref]:
            return self.signal, self.offset, self.reference

        def _build(self, context: BuildContext) -> XTensorVariable:
            pmd.Deterministic(self.reference.name, 2 * context.build(self.signal))
            value: XTensorVariable = context.build(self.reference)
            return value + context.build(self.offset)

    publisher = Filtered()
    scm = SCM(
        Equation(
            name="reading",
            observed="voltage",
            mu=publisher.named("local_filter"),
        ),
        Equation(observed="result", mu=publisher.reference),
    )
    labels, declared = _contents(scm.graph())
    assert r"filtered\nreference" in labels
    assert {source for source, target in declared if target == "result"} == {"filtered"}
    assert scm.model is None

    scm.build_model(
        xr.Dataset({"signal": 1.0, "offset": 1.0, "voltage": 4.0, "result": 2.0})
    )

    labels, edges = _contents(scm.graph())
    assert r"filtered\nreference" not in labels
    assert edges == {("signal", "reading"), ("offset", "reading"), ("signal", "result")}

    _, term_edges = _contents(scm.graph("term"))
    assert term_edges == {
        ("signal", "Filtered"),
        ("signal", "filtered"),
        ("filtered", "Filtered"),
        ("offset", "Filtered"),
        ("Filtered", "local_filter"),
        ("local_filter", "reading"),
        ("filtered", "result"),
    }

    _, held_edges = _contents(scm.graph(condition_on=("voltage",)))
    assert held_edges == {("signal", "result")}
    _, held_term_edges = _contents(scm.graph("term", condition_on=("voltage",)))
    assert held_term_edges == {("signal", "filtered"), ("filtered", "result")}


@pytest.mark.parametrize("input_name", ["driver", "calibrated"])
def test_eager_callback_does_not_inherit_the_publishers_return_only_inputs(
    input_name: str,
) -> None:
    class Calibration(ModelTerm):
        data_vars = ("driver",)

        def register_data(self, ds: xr.Dataset) -> None:
            self.calibrated = pmd.Data("calibrated", 3 * ds.driver)

        def create_variable(self) -> XTensorVariable:
            return self.calibrated

    class Publisher(ModelTerm):
        driver = Data("driver")
        offset = Data("offset")

        def create_variable(self) -> XTensorVariable:
            exported = pmd.Deterministic("exported", 2 * build_param(self.driver))
            return exported + build_param(self.offset)

    class Capture(ModelTerm):
        source = Ref("exported")
        raw = Ref(input_name)

        def register_data(self, ds: xr.Dataset) -> None:
            pmd.Data("first", xr.DataArray(1.0))
            value = build_param(self.source).values.eval()
            self.saved = pmd.Data("saved", xr.DataArray(value))
            pmd.Data("copy", xr.DataArray(build_param(self.raw).get_value()))

        def create_variable(self) -> XTensorVariable:
            return self.saved

    scm = SCM(
        Equation(observed="local", mu=Publisher()),
        Equation(observed="adjustment", mu=Calibration()),
        Equation(observed="remote", mu=Capture()),
        Equation(observed="initial", mu=Ref("first")),
        Equation(observed="final", mu=Ref("saved")),
        Equation(observed="copied", mu=Ref("copy")),
    )
    scm.build_model(
        xr.Dataset(
            {
                "driver": 3.0,
                "offset": 40.0,
                "local": 46.0,
                "adjustment": 9.0,
                "remote": 6.0,
                "initial": 1.0,
                "final": 6.0,
                "copied": 3.0 if input_name == "driver" else 9.0,
            }
        )
    )
    _, edges = _contents(scm.graph())
    assert edges == {
        ("driver", "local"),
        ("driver", "adjustment"),
        ("offset", "local"),
        ("driver", "remote"),
        ("driver", "final"),
        ("driver", "copied"),
    }
    _, expanded = _contents(scm.graph("term"))
    assert {
        ("driver", "exported"),
        ("exported", "Capture"),
        ("Capture", "remote"),
        ("first", "initial"),
        ("exported", "saved"),
        (input_name, "copy"),
    } <= expanded
    assert ("Publisher", "Capture") not in expanded
    assert ("exported", "first") not in expanded
    for target in ("first", "saved"):
        assert ("driver", target) not in expanded
        assert ("calibrated", target) not in expanded


def test_generated_dot_coefficient_reference_has_no_predictor_dependency() -> None:
    class Projection(GraphTerm):
        def __init__(self) -> None:
            self.dot = Dot(
                var_name="features",
                name="weights",
                prior=Prior("Normal", dims="feature", transform="exp"),
            )

            self.weights = Ref("weights")
            self.offset = Data("offset")

        def dependencies(self) -> tuple[Dot, Ref, Data]:
            return self.dot, self.weights, self.offset

        def _build(self, context: BuildContext) -> XTensorVariable:
            value = context.build(self.dot)
            pmd.Deterministic(
                "adjusted", context.build(self.weights) + context.build(self.offset)
            )
            return pmd.Deterministic("projected", 1 + value)

    scm = SCM(
        Equation(observed="score", mu=Projection()),
        Equation(observed="calibration", mu=Ref("weights")),
        Equation(observed="outcome", mu=Ref("projected")),
        Equation(observed="adjustment", mu=Ref("adjusted")),
    )
    scm.build_model(
        xr.Dataset(
            {
                "features": ("feature", [1.0, 2.0]),
                "score": 1.0,
                "calibration": ("feature", [1.0, 2.0]),
                "outcome": 1.0,
                "offset": 1.0,
                "adjustment": ("feature", [2.0, 3.0]),
            },
            coords={"feature": ["width", "height"]},
        )
    )

    _, edges = _contents(scm.graph())
    assert edges == {
        ("features", "score"),
        ("weights", "score"),
        ("weights", "calibration"),
        ("features", "outcome"),
        ("weights", "outcome"),
        ("offset", "score"),
        ("offset", "adjustment"),
        ("weights", "adjustment"),
    }
    _, term_edges = _contents(scm.graph("term"))
    assert term_edges == {
        ("features", "Dot"),
        ("weights", "Dot"),
        ("Dot", "Projection"),
        ("Projection", "score"),
        ("weights", "calibration"),
        ("Dot", "projected"),
        ("projected", "outcome"),
        ("weights", "Projection"),
        ("offset", "Projection"),
        ("offset", "adjusted"),
        ("weights", "adjusted"),
        ("adjusted", "adjustment"),
    }


@pytest.mark.parametrize("separate_return", [False, True])
def test_sequential_registration_does_not_depend_on_its_later_publication(
    separate_return: bool,
) -> None:
    class Publish(ModelTerm):
        raw = Data("raw")
        first = Ref("first")

        def create_variable(self) -> XTensorVariable:
            pmd.Deterministic("adjusted", build_param(self.first))
            return build_param(self.raw)

    class Sequential(ModelTerm):
        data_vars = ("raw",)
        adjusted = Publish() if separate_return else Ref("first").named("adjusted")
        source = Ref("adjusted")

        def register_data(self, ds: xr.Dataset) -> None:
            pmd.Data("first", ds.raw)
            if separate_return:
                build_param(self.adjusted)
            value = build_param(self.source).values.eval()
            self.second = pmd.Data("second", xr.DataArray(1 + value))

        def create_variable(self) -> XTensorVariable:
            return self.second

    scm = SCM(
        Equation(observed="y", mu=Data("raw") + Sequential()),
        Equation(observed="initial", mu=Ref("first")),
        Equation(observed="final", mu=Ref("second")),
    )
    scm.build_model(xr.Dataset({"raw": 2.0, "y": 3.0, "initial": 2.0, "final": 3.0}))
    _, edges = _contents(scm.graph("term"))
    assert {("first", "adjusted"), ("adjusted", "second"), ("second", "final")} <= edges
    assert ("adjusted", "first") not in edges
    _, collapsed = _contents(scm.graph())
    assert {("raw", "initial"), ("raw", "final")} <= collapsed


def test_user_names_are_labels_not_dot_ports() -> None:
    scm = SCM(
        Equation(
            name="read:out",
            observed="measurement",
            mu=Data("read:in") + Data("<source>") + Ref("fit:scale"),
        )
    )
    labels, edges = _contents(scm.graph())
    assert any(
        label.startswith(r"fit:scale\n") and "reference" in label for label in labels
    )
    assert edges == {
        ("read:in", "read:out"),
        ("<source>", "read:out"),
        ("fit:scale", "read:out"),
    }


def test_graph_requires_optional_graphviz(monkeypatch: pytest.MonkeyPatch) -> None:
    scm = SCM(Equation(observed="reading", mu=0.0))
    monkeypatch.setitem(sys.modules, "graphviz", None)
    with pytest.raises(ImportError, match="pip install graphviz"):
        scm.graph()
