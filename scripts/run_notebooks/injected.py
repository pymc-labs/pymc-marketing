"""Injected code to the top of each notebook to mock long running code."""

import impulso.samplers
import numpy as np
import pymc as pm
import pymc.testing

# Memory grows with the number of draws, so a notebook's draws=2_000 can exhaust
# the 16 GB CI runner (#3582). Posterior draws stay high enough for PSIS-LOO and
# the sanity checks some notebooks run on mocked posteriors.
MAX_POSTERIOR_DRAWS = 250
MAX_PRIOR_DRAWS = 50

_sample_prior_predictive = pm.sample_prior_predictive


def capped_sample_prior_predictive(draws=500, *args, **kwargs):
    return _sample_prior_predictive(min(draws, MAX_PRIOR_DRAWS), *args, **kwargs)


def mock_diverging(size):
    return np.zeros(size, dtype=int)


def mock_sample(draws=10, **kwargs):
    # The mock draws its posterior with pm.sample_prior_predictive: skip the prior cap
    pm.sample_prior_predictive = _sample_prior_predictive
    try:
        return pymc.testing.mock_sample(
            draws=min(draws, MAX_POSTERIOR_DRAWS),
            sample_stats={"diverging": mock_diverging},
            **kwargs,
        )
    finally:
        pm.sample_prior_predictive = capped_sample_prior_predictive


pm.sample = mock_sample
pm.sample_prior_predictive = capped_sample_prior_predictive
pm.HalfFlat = pm.HalfNormal
pm.Flat = pm.Normal
# impulso's NUTSSampler rejects a posterior with fewer draws than it requested
impulso.samplers._raise_on_incomplete_draws = lambda idata, expected_draws: None
