# Gaussian process terms

`pymc_marketing.terms.gp` composes Hilbert Space Gaussian Processes into a
term recipe: a trend, seasonality, or time-varying multiplier over the time
reference, serialized with the rest of the recipe. The terms are re-exported
by `pymc_marketing.terms`.

```{eval-rst}
.. currentmodule:: pymc_marketing.terms.gp
.. autosummary::
  :toctree: generated/

  GPDataTerm
  HSGPTerm
  HSGPPeriodicTerm
  SoftPlusHSGPTerm
```
