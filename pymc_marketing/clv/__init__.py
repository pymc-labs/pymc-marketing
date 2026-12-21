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
"""CLV models and utilities."""

from pymc_marketing.clv.models import (
    BetaGeoBetaBinomModel,
    BetaGeoModel,
    GammaGammaModel,
    GammaGammaModelIndividual,
    ModifiedBetaGeoModel,
    ParetoGGGModel,
    ParetoNBDModel,
    ShiftedBetaGeoModel,
)
from pymc_marketing.clv.plotting import (
    plot_cohorts,
    plot_customer_exposure,
    plot_expected_purchases_over_time,
    plot_expected_purchases_ppc,
    plot_frequency_recency_matrix,
    plot_probability_alive_matrix,
    plot_transaction_cohorts,
    simultaneous_band,
)
from pymc_marketing.clv.rfm import rfm_segments, rfm_summary, rfm_train_test_split
from pymc_marketing.clv.utils import customer_lifetime_value

__all__ = (
    "BetaGeoBetaBinomModel",
    "BetaGeoModel",
    "GammaGammaModel",
    "GammaGammaModelIndividual",
    "ModifiedBetaGeoModel",
    "ParetoGGGModel",
    "ParetoNBDModel",
    "ShiftedBetaGeoModel",
    "customer_lifetime_value",
    "plot_cohorts",
    "plot_customer_exposure",
    "plot_expected_purchases_over_time",
    "plot_expected_purchases_ppc",
    "plot_frequency_recency_matrix",
    "plot_probability_alive_matrix",
    "plot_transaction_cohorts",
    "rfm_segments",
    "rfm_summary",
    "rfm_train_test_split",
    "simultaneous_band",
)
