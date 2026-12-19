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
"""Marketing Mix Models (MMM)."""

from pymc_marketing.mmm import preprocessing, validating
from pymc_marketing.mmm.additive_effect import (
    ControlMuEffect,
    DataVarMuEffect,
    IncrementalitySpec,
    MediaMuEffect,
    MediatorSpec,
)
from pymc_marketing.mmm.budget_model import BudgetModelEffect, lift_test_design
from pymc_marketing.mmm.budget_optimizer import (
    BudgetOptimizationResult,
    BudgetOptimizer,
    PlanEvaluation,
    merge_inference_data,
    merge_models_and_idata,
)
from pymc_marketing.mmm.components.adstock import (
    AdstockTransformation,
    BinomialAdstock,
    DelayedAdstock,
    GeometricAdstock,
    NoAdstock,
    WeibullCDFAdstock,
    WeibullPDFAdstock,
)
from pymc_marketing.mmm.components.saturation import (
    HillSaturation,
    HillSaturationSigmoid,
    InverseScaledLogisticSaturation,
    LogisticSaturation,
    LogSaturation,
    MichaelisMentenSaturation,
    NoSaturation,
    RootSaturation,
    SaturationTransformation,
    TanhSaturation,
    TanhSaturationBaselined,
)
from pymc_marketing.mmm.estimand_label import EstimandLabel
from pymc_marketing.mmm.fourier import (
    MonthlyFourier,
    WeeklyFourier,
    WindowedYearlyFourier,
    YearlyFourier,
)
from pymc_marketing.mmm.fused_ops import (
    FusedGeometricAdstockOp,
    fused_geometric_adstock,
)
from pymc_marketing.mmm.hsgp import (
    HSGP,
    CovFunc,
    HSGPPeriodic,
    PeriodicCovFunc,
    SoftPlusHSGP,
    approx_hsgp_hyperparams,
    create_complexity_penalizing_prior,
    create_constrained_inverse_gamma_prior,
    create_eta_prior,
    create_m_and_L_recommendations,
)
from pymc_marketing.mmm.incrementality import Incrementality
from pymc_marketing.mmm.linear_regression import FancyLinearRegression
from pymc_marketing.mmm.linear_trend import LinearTrend
from pymc_marketing.mmm.media_transformation import (
    MediaConfig,
    MediaConfigList,
    MediaTransformation,
)
from pymc_marketing.mmm.mmm import (
    MMM,
    BudgetOptimizerWrapper,
    WindowLayout,
)
from pymc_marketing.mmm.nested_media import (
    NestedMediaEffect,
)
from pymc_marketing.mmm.optimization_variables import (
    OptimizationVariable,
    OptimizationVariables,
)
from pymc_marketing.mmm.plotting import MMMPlotSuiteFacade
from pymc_marketing.mmm.preprocessing import (
    preprocessing_method_X,
    preprocessing_method_y,
)
from pymc_marketing.mmm.price_response import (
    PowerPriceResponse,
    PriceResponse,
    TieredPriceResponse,
)
from pymc_marketing.mmm.scaling import (
    DataDerivedScaling,
    FixedScaling,
    Scaling,
    VariableScaling,
)
from pymc_marketing.mmm.sensitivity_analysis import SensitivityAnalysis
from pymc_marketing.mmm.time_slice_cross_validation import (
    TimeSliceCrossValidationResult,
    TimeSliceCrossValidator,
)
from pymc_marketing.mmm.types import MMMBuilder
from pymc_marketing.mmm.validating import validation_method_X, validation_method_y
from pymc_marketing.mmm.var_baseline import VARBaselineEffect

__all__ = [
    "HSGP",
    "MMM",
    "AdstockTransformation",
    "BinomialAdstock",
    "BudgetModelEffect",
    "BudgetOptimizationResult",
    "BudgetOptimizer",
    "BudgetOptimizerWrapper",
    "ControlMuEffect",
    "CovFunc",
    "DataDerivedScaling",
    "DataVarMuEffect",
    "DelayedAdstock",
    "EstimandLabel",
    "FancyLinearRegression",
    "FixedScaling",
    "FusedGeometricAdstockOp",
    "GeometricAdstock",
    "HSGPPeriodic",
    "HillSaturation",
    "HillSaturationSigmoid",
    "Incrementality",
    "IncrementalitySpec",
    "InverseScaledLogisticSaturation",
    "LinearTrend",
    "LogSaturation",
    "LogisticSaturation",
    "MMMBuilder",
    "MMMPlotSuiteFacade",
    "MediaConfig",
    "MediaConfigList",
    "MediaMuEffect",
    "MediaTransformation",
    "MediatorSpec",
    "MichaelisMentenSaturation",
    "MonthlyFourier",
    "NestedMediaEffect",
    "NoAdstock",
    "NoSaturation",
    "OptimizationVariable",
    "OptimizationVariables",
    "PeriodicCovFunc",
    "PlanEvaluation",
    "PowerPriceResponse",
    "PriceResponse",
    "RootSaturation",
    "SaturationTransformation",
    "Scaling",
    "SensitivityAnalysis",
    "SoftPlusHSGP",
    "TanhSaturation",
    "TanhSaturationBaselined",
    "TieredPriceResponse",
    "TimeSliceCrossValidationResult",
    "TimeSliceCrossValidator",
    "VARBaselineEffect",
    "VariableScaling",
    "WeeklyFourier",
    "WeibullCDFAdstock",
    "WeibullPDFAdstock",
    "WindowLayout",
    "WindowedYearlyFourier",
    "YearlyFourier",
    "approx_hsgp_hyperparams",
    "create_complexity_penalizing_prior",
    "create_constrained_inverse_gamma_prior",
    "create_eta_prior",
    "create_m_and_L_recommendations",
    "fused_geometric_adstock",
    "lift_test_design",
    "merge_inference_data",
    "merge_models_and_idata",
    "preprocessing",
    "preprocessing_method_X",
    "preprocessing_method_y",
    "validating",
    "validation_method_X",
    "validation_method_y",
]
