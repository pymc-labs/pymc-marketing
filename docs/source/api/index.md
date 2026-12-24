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
See the [observed equations reference](terms.md).

## Gaussian process terms

`pymc_marketing.terms.gp` composes Hilbert Space Gaussian Processes into a
term recipe: a trend, seasonality, or time-varying multiplier over the time
reference, serialized with the rest of the recipe.
See the [GP terms reference](terms-gp.md).

## Experimental graph-first terms

`pymc_marketing.experimental.terms` provides graph-first Structural Causal Models (SCMs) and term-first optimization.
These APIs are under active development and do not replace the stable `MMM` optimizer.
See the [experimental terms reference](experimental-terms.md).

```{toctree}
:hidden:
:maxdepth: 1

terms
terms-gp
experimental-terms
```
