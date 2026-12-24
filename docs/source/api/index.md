# API

Every public module is listed below; its generated page documents the
members defined in it. Modules that re-export their public API from
private submodules list those members explicitly in a per-module
section below.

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

## Terms

`pymc_marketing.terms` composes model terms for building ``pymc.dims``
subgraphs from xarray data: the arithmetic core, the GP terms in
`pymc_marketing.terms.gp` (generated page from the module listing
above), and the observed-equation machinery. The members defined in
private submodules are listed explicitly.

```{eval-rst}
.. currentmodule:: pymc_marketing.terms
.. autosummary::
  :toctree: generated/

  Bart
  Data
  Equation
  Observed
```

## Experimental terms

`pymc_marketing.experimental.terms` provides graph-first Structural
Causal Models (SCMs) and term-first optimization, under active
development and not a replacement for the stable `MMM` optimizer. See
the [term-first optimization guide](../guide/mmm/experimental_optimizer.md)
for the `Problem` → `evaluate` → `solve` workflow. The members defined
in private submodules are listed explicitly.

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
