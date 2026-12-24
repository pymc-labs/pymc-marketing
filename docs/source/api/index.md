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
  conversion
  customer_choice
  data
  decision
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

```{eval-rst}
.. currentmodule:: pymc_marketing.experimental.terms
.. autosummary::
  :toctree: generated/

  SCM
  LatentStateSpace
  MediaTransform
  OptimizationResult
  Problem
```
