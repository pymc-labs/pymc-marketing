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
"""The trailing lags of an adstock kernel."""

import numpy as np
import pytensor.xtensor as ptx
import pytest

from pymc_marketing.mmm.incrementality import kernel_trailing_lags
from pymc_marketing.mmm.transformers import ConvMode, batched_convolution


class TestKernelTrailingLags:
    """``kernel_trailing_lags``, the floor every carryover horizon starts from."""

    @pytest.mark.parametrize("mode", list(ConvMode), ids=str)
    @pytest.mark.parametrize("l_max", [1, 2, 3, 4, 5])
    def test_matches_the_convolution(self, l_max, mode):
        """The lags returned are exactly the ones ``batched_convolution`` reaches.

        A unit impulse convolved with an all-ones kernel is nonzero on every
        date the kernel covers, so its last nonzero date after the impulse is
        the last trailing lag.  An even ``l_max`` under ``Overlap`` separates
        ``l_max // 2`` from ``(l_max - 1) // 2``, and ``l_max >= 2`` separates
        ``After``'s ``l_max - 1`` from ``l_max``.
        """
        impulse_at = 10
        spend = np.zeros(2 * impulse_at + 1)
        spend[impulse_at] = 1.0
        response = batched_convolution(
            ptx.as_xtensor(spend, dims=("date",)),
            ptx.as_xtensor(np.ones(l_max), dims=("lag",)),
            dim="date",
            kernel_dim="lag",
            mode=mode,
        ).eval()

        last_reached = int(np.flatnonzero(response)[-1])
        assert kernel_trailing_lags(l_max, mode) == last_reached - impulse_at

    def test_rejects_an_unknown_mode(self):
        """A mode the convolution does not know has no trailing lags."""
        with pytest.raises(ValueError, match="Wrong Mode"):
            kernel_trailing_lags(4, "Sideways")
