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
"""Subsampling draws per chain."""

import numpy as np
import pytest
import xarray as xr

from pymc_marketing.data.idata.utils import subsample_draws
from pymc_marketing.mmm import incrementality as incrementality_module
from pymc_marketing.mmm.incrementality import subsample_draws_per_chain


class TestSubsampleDraws:
    """Choosing the posterior draws a subsampled result is computed from."""

    def test_rounding_up_to_every_draw_returns_the_posterior(self):
        """Five of six draws round up to three per chain, which is all of them."""
        posterior = xr.Dataset(
            {"x": (("chain", "draw"), np.arange(2 * 3, dtype=float).reshape(2, 3))}
        )

        subsample = subsample_draws_per_chain(posterior, num_samples=5)

        assert subsample is posterior

    @pytest.mark.parametrize(
        "subsample",
        [subsample_draws_per_chain, subsample_draws],
        ids=["per_chain", "flattened"],
    )
    @pytest.mark.parametrize("num_samples", [0, -1])
    def test_refuses_fewer_than_one_draw(self, subsample, num_samples):
        """Zero would return an empty ``draw`` dimension instead of failing."""
        posterior = xr.Dataset(
            {"x": (("chain", "draw"), np.arange(2 * 3, dtype=float).reshape(2, 3))}
        )

        with pytest.raises(ValueError, match="num_samples must be at least 1"):
            subsample(posterior, num_samples=num_samples)

    def test_picks_the_draws_the_incrementality_methods_read(
        self, log_link_two_chain_fitted_mmm
    ):
        """The same sample count and seed select the draws a method computes from.

        A readout computed on the subsample then pairs with the method's result
        by ``chain`` and ``draw``.
        """
        mmm = log_link_two_chain_fitted_mmm
        posterior = mmm.idata.posterior.dataset

        result = mmm.incrementality.compute_incremental_contribution(
            frequency="all_time", num_samples=10, random_state=123
        )
        subsample = subsample_draws_per_chain(
            posterior, num_samples=10, random_state=123
        )

        # Two chains, so a subsampler that flattens them would pick other draws.
        assert subsample.sizes["chain"] == 2
        assert subsample.sizes["draw"] < posterior.sizes["draw"]
        np.testing.assert_array_equal(result["chain"], subsample["chain"])
        np.testing.assert_array_equal(result["draw"], subsample["draw"])

    def test_the_private_name_warns(self):
        """The private name released up to 1.5.0 still works, with a warning."""
        posterior = xr.Dataset(
            {"x": (("chain", "draw"), np.arange(2 * 3, dtype=float).reshape(2, 3))}
        )

        with pytest.warns(
            FutureWarning, match=r"incrementality\.subsample_draws_per_chain"
        ):
            subsample = incrementality_module._subsample_draws_per_chain(
                posterior, num_samples=2, random_state=0
            )

        xr.testing.assert_identical(
            subsample,
            subsample_draws_per_chain(posterior, num_samples=2, random_state=0),
        )
