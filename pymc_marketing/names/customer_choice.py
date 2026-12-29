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
"""Names the discrete choice (logit) models share.

Covers :class:`~pymc_marketing.customer_choice.mnl_logit.MNLogit`,
:class:`~pymc_marketing.customer_choice.nested_logit.NestedLogit`,
:class:`~pymc_marketing.customer_choice.mixed_logit.MixedLogit`,
:class:`~pymc_marketing.customer_choice.consideration_set_logit.ConsiderationSetMixedLogit`
and their shared data mixin. A name is listed when more than one of these
modules has to agree on it, and so are the names of the arrays a model stores in
``fit_data``, the child groups that hold them and the dims they carry. Other
names that a single model creates and reads stay in that model's module, and so
do ``model_config`` keys.

Each name is a ``Final`` string attribute, so ``mypy`` reports a typo as
``attr-defined`` and the runtime value stays a plain ``str``. The values are
public API: saved models store them, so they must not change.
"""

from typing import Final

from pymc_marketing import names


class Dim:
    """Dimension names of the logit models."""

    ALTS: Final = "alts"
    ALTS_PROBS: Final = "alts_probs"
    OBS: Final = "obs"
    ALT_COVARIATES: Final = "alt_covariates"
    FIXED_COVARIATES: Final = "fixed_covariates"
    COVARIATES: Final = "covariates"
    INDIVIDUALS: Final = "individuals"
    INSTRUMENT_COLUMNS: Final = "instrument_columns"
    Z_INSTRUMENTS: Final = "z_instruments"


class Var:
    """Model variable and data container names of the logit models.

    The fixed-covariate data container is ``F`` in ``MNLogit`` and ``W`` in the
    nested, mixed and consideration-set models. Unifying them would rename a
    saved variable, so both names stay.
    """

    P: Final = "p"
    U: Final = "U"
    LIKELIHOOD: Final = "likelihood"
    X: Final = "X"
    Y: Final = "y"
    F: Final = "F"
    W: Final = "W"
    ALPHAS: Final = "alphas"
    BETAS_FIXED: Final = "betas_fixed"
    GRP_IDX: Final = "grp_idx"
    X_INSTRUMENTS: Final = "X_instruments"
    Y_PRICE: Final = "y_price"
    Z_TILDE: Final = "Z_tilde"


class Group(names.Group):
    """InferenceData child groups the logit models store under ``fit_data``."""

    INSTRUMENTS: Final = "_instruments"
    CONSIDERATION: Final = "_consideration"


class Attr(names.Attr):
    """``idata.attrs`` and ``fit_data`` attribute keys of the logit models.

    The keys that copy ``__init__`` parameters are listed because the three
    model modules write them and ``ChoiceDataMixin.attrs_to_init_kwargs`` reads
    them. ``CHOICE_DATA_COLUMNS`` is not an ``__init__`` parameter: it is an
    attribute of the ``fit_data`` dataset that records the choice-data column
    order.
    """

    UTILITY_EQUATIONS: Final = "utility_equations"
    DEPVAR: Final = "depvar"
    COVARIATES: Final = "covariates"
    CHOICE_DATA_COLUMNS: Final = "choice_data_columns"
