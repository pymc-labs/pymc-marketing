# API

## Modules
```{eval-rst}
.. currentmodule:: pymc_marketing
.. autosummary::
  :recursive:
  :toctree: generated/

  bass
  bundle
  causal_utils
  clv
  customer_choice
  data
  experimental
  hsgp_kwargs
  metrics
  mlflow
  mmm
  coupled
  model_builder
  model_config
  model_graph
  names
  paths
  pie
  plot
  pytensor_utils
  r2d2
  serialization
  serialization_migration
  special_priors
  testing
  terms
  utils
```

## Observed equations

`pymc_marketing.terms` hosts the observed-equation language: declare a likelihood
statement whose parameters are model expressions or dataset variables, and fit
or forecast it through `pymc_marketing.experimental.terms.SCM`.

```{eval-rst}
.. currentmodule:: pymc_marketing.terms
.. autosummary::
  :toctree: generated/

  Bart
  Data
  Equation
  Observed
```

## Gaussian process terms

`pymc_marketing.terms.gp` composes Hilbert Space Gaussian Processes into a
term recipe: a trend, seasonality, or time-varying multiplier over the time
reference, serialized with the rest of the recipe.

```{eval-rst}
.. currentmodule:: pymc_marketing.terms.gp
.. autosummary::
  :toctree: generated/

  GPDataTerm
  HSGPTerm
  HSGPPeriodicTerm
  SoftPlusHSGPTerm
```

## Experimental graph-first terms

`pymc_marketing.experimental.terms` provides graph-first Structural Causal Models (SCMs) and term-first optimization.
Shared primitives remain in `pymc_marketing.terms`, and MMM components remain in `pymc_marketing.mmm`.
These APIs are under active development and do not replace the stable `MMM` optimizer.
See the [term-first optimization guide](../guide/mmm/experimental_optimizer.md) for the `Problem` → `evaluate` → `solve` workflow.

Inspect the specification before fitting, then check new inputs without sampling or replacing the fit.
For example, a cross-sectional model needs no time axis:

```python
import xarray as xr
from pymc_marketing.experimental.terms import SCM
from pymc_marketing.terms import Data, Equation, Parameter

train = xr.Dataset(
    {"dose": ("subject", [1., 2., 3.]), "response": ("subject", [2., 3.9, 6.1])},
    coords={"subject": ["a", "b", "c"]},
)
future = train[["dose"]] * 1.1
mean = (Parameter("slope") * Data("dose")).named("mean_response")
scm = SCM(Equation(observed="response", mu=mean))
print(scm.describe())
scm.check_serializable()  # check the equation recipe before spending time sampling
scm.validate(train)  # dose and response indexed by subject
scm.fit(train)
scm.validate_prediction(future, var_names="mean_response")
scorer = scm.compile({"expected": mean})
scores = scorer.evaluate(future)  # paired posterior draws, indexed by sample and subject
```

`scm.fit(train)` updates `scm` and returns an `xarray.DataTree`.
For independent experiments, `fit = scm.fit_result(train)` instead returns a read-only `FittedSCM` and leaves `scm` unchanged.
You can fit a second dataset or edit the original specification without replacing the first result.
The result owns its inputs and draws. Accessing `fit.training_data` or `fit.idata` returns a copy.

```python
first = scm.fit_result(train)
second = scm.fit_result(train.assign(response=train.response + 1))
first_scores = first.compile(mean).evaluate(future)
second_scores = second.compile(second.terms["mean_response"]).evaluate(future)
```

Use `first` in place of `scm` for prediction, diagnostics, `Problem(model=first, ...)` and saving.
The original expression objects still select their fitted counterparts. `first.terms` gives fresh named references, not mutable model objects.
Custom `Transform` functions must build pure symbolic expressions of their inputs and constants.
The fit captures those expressions once. Do not rely on external shared tensors, mutable callbacks or changes to Python globals to update them.
The snapshot rejects opaque operations and custom derivative callbacks it cannot isolate.
Custom term builders run again on new inputs. For `fit_result`, store configuration on the instance, not in globals, closures, mutable class attributes or mutable method defaults.
Use the build context, ordinary arithmetic and explicitly imported operations such as `from pytensor.xtensor.math import exp`.
For NumPy, use numerical ufuncs such as `from numpy import square`, or `where`, not arbitrary helpers such as `asarray` or `sum`.
Keep arrays for scalar data and labels. Store helper objects directly on the instance or in ordinary lists, tuples or dictionaries, not inside opaque containers.
Store `Prior` recipes on the instance rather than constructing them in a build method, so the snapshot can check any registered transforms.
The snapshot checks build methods and properties on custom builders, their base classes and helper objects, including methods not used in the current fit.
Construct helpers once before fitting. Do not construct new helpers while rebuilding the graph: initialization hooks are not checked for replay.
It rejects imports inside those methods, module or class settings namespaces, direct dynamic namespace lookups and random generators.
These checks cannot inspect arbitrary code or expressions inside strings. Do not read external settings indirectly, for example through a pandas `query` or `eval` string with a global `@name`.
On Python 3.12 and 3.13, use `from __future__ import annotations` for nested helpers. Otherwise the snapshot can reject annotations that refer to unsupported globals, including modules or user types.
Store realized random values instead. Rebinding an imported operation or a constant class declaration after fitting invalidates replay rather than silently changing the prediction.
For more complex numerical helpers, use a symbolic `Transform` so the result captures the expression once.
Use `scm.fit` instead for builders that need live Python settings or direct module access, such as a custom `ModelTerm` or `VariableFactory` that calls `pm.modelcontext`.
This also applies to custom `Transformation` subclasses that declare a mutable `default_priors` dictionary on the class.
Use `scm.fit` for `LatentStateSpace` prior functions, for example when learning a covariance matrix from per-state scales.
For persistence, use registered functions that still produce the same graph.

Use `scm.diagnostics.summary()` for an ArviZ posterior summary and `scm.diagnostics.check()` for sampler statistics.
An unavailable diagnostic such as R-hat for a single chain is not evidence that sampling succeeded.
To examine one equation on its training labels:

```python
checks = scm.diagnostics
prior = checks.prior_predictive("response", random_seed=42)
replicates = checks.posterior_predictive("response", conditional=True, random_seed=42)
errors = checks.residuals("response", random_seed=42)
log_density = checks.log_likelihood("response")
```

`errors` is the observation minus each replicated draw, not the difference from a fitted mean.
Residuals hold upstream measurements fixed by default. Pass `conditional=False` to propagate their uncertainty instead.
The log density is pointwise over likelihood events, not necessarily independent observations.
A joint marginalized state-space likelihood cannot be split into separate equation scores.

Use `scm.compile(terms, data=..., vary=...)` to compare deterministic expressions without setting up an optimizer.
`scorer.inputs` gives a labeled template for the varying predictors; all other selected inputs stay fixed.
`vary=()` binds the entire scenario, so `scorer.evaluate()` needs no plan.

`Attribution` compares an explicit reference and alternative on the same posterior draws.
For example, split the dose change by subject, without splitting the fitted model:

```python
from pymc_marketing.experimental.terms import Attribution

reference = train[["dose"]]
first_subject = reference.subject == "a"
analysis = Attribution(
    scorer,
    response="expected",
    reference=reference,
    alternative=future,
    players={
        "first": xr.Dataset({"dose": first_subject}),
        "others": xr.Dataset({"dose": ~first_subject}),
    },
)
joint = analysis.joint()
removed = analysis.removal()
allocated = analysis.shapley()
xr.testing.assert_allclose(allocated.sum("player"), joint)
```

For whole inputs, pass their names instead of masks, for example `players=["dose"]`.
`analysis.contrast(["first"])` changes only that player from the reference.
Removal starts at the alternative and switches each player back separately, so interactions can count more than once.
Exact Shapley values average marginal changes over all orderings and require scoring every coalition.
The default limit is 4,096 coalitions. These comparisons do not establish causal identification.

To reuse the same inputs across workflows, create `case = Scenario(future, vary=["dose"])` from `pymc_marketing.experimental.terms`.
Pass `case` to `scm.sample_posterior_predictive(case)`, `scm.compile(mean, case)` or `Problem(..., data=case)`.
Only varying inputs are decisions. Held observations in `condition_on` supply fixed values, not new evidence.
A scenario adds no training history by default. Optional `history` precedes the base window and is excluded from reports; `continuation` follows it and is included in reports.
Neither window can be optimized, and neither is needed for an undated model.

To replace a mechanism instead of holding a measurement, give `Scenario` an explicit assignment.
For example, `Scenario(xr.Dataset(), interventions={"response": xr.full_like(train.response, 3.0)})` sets every subject’s response to three without requiring `dose`.
Use the equation itself or `Ref("response")` in downstream expressions, not `Data("response")`.
A scalar assignment requires a scalar equation. Otherwise, supply a labeled array covering every target dimension and any continuation dates.
With explicit history, a dated assignment needs the measured observations for those earlier rows in `history`.
`condition_on` reads measurements from the input dataset and only targets observed equations.
An intervention supplies values separately and can also replace a latent equation.
Where both are valid, the same observed target and values produce the same downstream substitution. Neither updates the posterior or establishes a causal effect.
An intervention cannot replace an ancestor of a reused latent or change a static input to a lagged mechanism during measured history.
To preserve those observations, hold them at their measured values instead.

Predictions and predictive residuals retain the fitted draws of undated latent equations. Changing the upstream inputs or measurements raises an error rather than redrawing the latent.
If an explicitly modeled latent is a common cause of treatment and outcome, the contrast is conditional on what the fit learned about it, not necessarily a population effect.
No additional noise is inferred from the original observations.
Latent equations indexed by `date` instead generate new draws, even on the original dates and even if their spacing is irregular.
For deterministic scoring, optimization or attribution, replace any reached stochastic equation explicitly or hold its observations.

`scm.inputs` and `scm.outputs` list the declared predictors and root equations.
After building, `scm.parameters` and `scm.deterministics` also include variables generated by the model.
`scm.terms["mean_response"]` retrieves the expression belonging to this graph, including after loading.
With Graphviz installed, `scm.graph()` shows equations and `scm.graph(level="term")` expands their expressions.

Inside an SCM, `Ref("mean_response")` and the declared `mean` expression above refer to the same value.
References to declared equations, named expressions, parameters and `Data` inputs work in either root order.
Equation references preserve held observations and measured history.
For generated PyMC names, such as a `Dot` coefficient, build the producing term first: the name identifies the registered variable rather than the whole expression.

`var_names` selects what to simulate, not just what to return.
For example, `scm.sample_posterior_predictive(future, var_names="mean_response")` needs only the inputs for that mean.
An unrelated time series, calibration equation or marginalized state does not impose its data requirements on the selection.
An observed equation listed in `condition_on` uses the supplied observations instead of generating them. This does not update the posterior.
If a forecast would both generate an observation and read it through `Data`, hold that equation with `condition_on` or use the equation itself (or `Ref`) to propagate the generated values.

`scm.prediction_template(var_names="mean_response")` returns an unfilled `dose(subject)` array with the fitted subject labels.
Fill its missing values before predicting. Pass `dates=` only for selections that use `date`.
Use the same `var_names`, `condition_on` and `interventions` when planning and predicting.
For example, `scm.prediction_template(var_names="response", interventions=policy)` needs no `dose` when `policy = {"response": xr.full_like(train.response, 3.0)}`.
Pass the filled base template and `interventions=policy` to `Scenario`. Supply any history and continuation separately.
Use `scm.validate_prediction(case, var_names=...)` to check the complete scenario before sampling.

A `date` coordinate alone does not require regular intervals.
A lagged mechanism needs regular training dates and forecasts at the fitted spacing and calendar phase, even when `include_last_observations=False` starts an independent window.
With only two training dates, the observed interval is the step. Supply a longer series to establish a calendar frequency such as month end.
As in `Problem`, a one-period adstock kernel still uses that cadence but needs no historical rows; `NoAdstock` imposes neither requirement.
With automatic history, forecast immediately after training and keep static inputs to lagged terms unchanged.
To summarize across dates, request a dated result and reduce it after prediction so measured history is never included.

Gaussian process forecasts reuse the fitted time reference, basis and centering.
For example, `SoftPlusHSGPTerm` keeps each draw's training normalization, so predicting a single row does not force its value to one.
Custom terms can declare `frozen_deterministics` for quantities that must come from the fitted posterior; other expressions recompute on new inputs.

Save the fit with `scm.save("analysis.zarr.zip", metadata={"units": "mg"})`.
Use a new or empty destination unless you intend to replace an entire supported SCM artifact.
Keep unrelated files outside its directory. If your filesystem locks open ZIP files, use a different destination while reading.
New destinations use normal filesystem defaults. Replacing a writable store preserves the access bits of the ZIP file or top-level directory, not individual files or custom access rules.
Use `with SCM.load("analysis.zarr.zip") as restored:` to read `restored.metadata` and work with the lazy posterior before closing the archive.
A `.zarr` directory is loaded into memory, so replacing it cannot change the results of a previous read.
Both formats check the posterior against the fitted variables and coordinates, then compare the joint log density and each observed likelihood at selected draws.
Older SCM/1 artifacts without per-likelihood records use the joint numerical check only.
Use compatible versions of any registered transformations when loading. These checks do not verify arbitrary changes to user code.
`check=False` skips only the numerical comparison. A shared state-space likelihood is one joint factor.

```{eval-rst}
.. currentmodule:: pymc_marketing.experimental.terms
.. autosummary::
  :toctree: generated/

  SCM
  FittedSCM
  Scenario
  Evaluator
  Attribution
  Diagnostics
  DiagnosticReport
  LatentStateSpace
  MediaTransform
  OptimizationResult
  Problem
```
