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
"""PyMC-Marketing."""

# Load the data accessor
# Register the BART term serializer
import pymc_marketing.bart  # noqa: E402
import pymc_marketing.data.fivetran  # noqa: E402

# Register R2D2 deserializers
import pymc_marketing.r2d2

# Register SpecialPrior deserializers (LogNormalPrior, LaplacePrior, etc.)
import pymc_marketing.special_priors  # noqa: F401
from pymc_marketing import (
    bass,
    clv,
    customer_choice,
    mmm,
    pie,
    terms,
    terms_gp,
)
from pymc_marketing.version import __version__

__all__ = [
    "__version__",
    "bart",
    "bass",
    "clv",
    "customer_choice",
    "mmm",
    "pie",
    "r2d2",
    "terms",
    "terms_gp",
]
