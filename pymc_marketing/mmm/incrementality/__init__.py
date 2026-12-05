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
r"""Incrementality and counterfactual analysis for Marketing Mix Models.

This module provides functionality to compute **incremental channel
contributions** using counterfactual analysis, properly accounting for
adstock carryover effects.

Concept
-------
Incrementality measures the *causal* impact of a marketing channel by
comparing two scenarios:

1. **Actual**: the model prediction with real spend data.
2. **Counterfactual**: the model prediction with spend removed or perturbed.

The difference between these two predictions is the **incremental
contribution** of that channel.  Because MMMs include adstock
transformations, spend at time *t* affects outcomes at
*t, t + 1, ..., t + l_max*.  A naïve element-wise comparison ignores this
temporal attribution; this module handles it correctly by extending the
evaluation window to capture both carry-in and carry-out effects.

**Total incrementality** (zero-out counterfactual):

.. math::

    \Delta Y_m = \sum_{t=t_0}^{t_1 + L - 1}
        \bigl[\hat{Y}_t(x;\,\Omega)
            - \hat{Y}_t(x^{\text{cf}};\,\Omega)\bigr]

where the counterfactual spend zeroes out only the evaluation period:

.. math::

    x^{\text{cf}}_{s,m} =
    \begin{cases}
        0        & s \in [t_0,\, t_1] \\
        x_{s,m}  & \text{otherwise}
    \end{cases}

**Marginal incrementality** (small perturbation):

.. math::

    \delta Y_m = \sum_{t=t_0}^{t_1 + L - 1}
        \bigl[\hat{Y}_t(\tilde{x};\,\Omega)
            - \hat{Y}_t(x;\,\Omega)\bigr]

where the perturbed spend scales only the evaluation period:

.. math::

    \tilde{x}_{s,m} =
    \begin{cases}
        \alpha\, x_{s,m}  & s \in [t_0,\, t_1] \\
        x_{s,m}           & \text{otherwise}
    \end{cases}

Here *m* is the channel, *x* the spend vector, *L* the adstock window
length (``l_max``), *Ω* the posterior parameter samples, and
*α* the ``counterfactual_spend_factor``.  Spend **outside**
:math:`[t_0, t_1]` is always kept at its actual value so that adstock
carry-in is correctly accounted for.

The intervention is on **spend**, not on a channel's effect.  With
:math:`\alpha = 0` the two agree only if the saturation sends zero spend to
zero contribution; otherwise (or with ``time_varying_media``) a residual
effect survives the counterfactual.  To remove a component's effect
directly, see
:meth:`~pymc_marketing.mmm.mmm.MMM.compute_counterfactual_contributions_dataset`.

Incrementality is a **general-purpose building block**.  Dividing
incremental contribution by spend gives **ROAS** (Return on Ad Spend) when
the model's target variable is revenue; taking the reciprocal
(spend / contribution) gives **CAC** (Customer Acquisition Cost) when the
target is customer count.  The same logic applies to any target variable.

Link functions
--------------
The counterfactual is applied to spend and evaluated on
``channel_contribution``, which lives in the **linear predictor**
:math:`\mu_t = \text{base}_t + \sum_c v_{t,c}` -- not on the response
scale.  Turning a change in :math:`v_{t,m}` into a change in
:math:`\hat{Y}_t = \text{inv}(\mu_t)\,s` is link-dependent, and is the job
of an :class:`IncrementalReducer`:

* ``link="identity"`` (:class:`IdentityLinkReducer`) -- the response is
  additive in the media contributions, the base term cancels, and the
  increment is :math:`s \sum_t \Delta_{t,m}`.  Per-channel increments are
  independent of the baseline and of each other, and they sum to the total
  media increment.
* ``link="log"`` (:class:`LogLinkReducer`) -- the response is
  *multiplicative*, so the base term does **not** cancel and the increment
  is :math:`\sum_t \hat{Y}_t [\exp(\Delta_{t,m}) - 1]`.  Per-channel
  increments depend on the baseline, the controls and the other channels,
  and they do **not** sum to the total media increment.  This is a property
  of the model, not of the estimator: the paper's derivation of
  :math:`\text{ROAS}_m` assumes an additive response, and that assumption
  does not survive a non-linear link.

Because the increment is formed per posterior draw and only then
aggregated, credible intervals are correct under both links.

Mediated effects
----------------
Spend does not always reach the response through ``channel_contribution``
alone.  A ``mu_effect`` can read ``channel_data`` itself -- a funnel
mediator, where upper-funnel spend creates demand, demand drives
lower-funnel spend, and only that converts -- and then part of the
incremental response travels through the effect.  Such an effect is
included in the increment, additively in the linear predictor:

.. math::

    \Delta \mu_t = \Delta v_{t,m} + \sum_j \Delta e_{t,j}

which is then handed to the same :class:`IncrementalReducer` as before.
The reducers are untouched by mediation: they convert a change in the
linear predictor into a change in the response, and do not care how many
nodes that change was collected from.

Three things follow, and they are why mediation is not free:

* **Effects must opt in.**  An effect whose contribution depends on
  ``channel_data`` and has not implemented
  :meth:`~pymc_marketing.mmm.additive_effect.MuEffect.incrementality_spec`
  raises ``NotImplementedError``.  Ignoring it would report the direct path
  as if it were the total.  Effects that do *not* depend on spend -- trends,
  events, seasonality -- are part of the baseline, cancel in the difference,
  and are skipped without being asked anything.
* **One counterfactual per channel.**  Without mediation a single
  all-channels perturbation is enough, because :math:`v_{t,c}` depends on
  channel *c*'s spend alone and column *m* of that one evaluation *is*
  channel *m*'s counterfactual.  A funnel sums over channels *inside* a
  nonlinear transform, so no per-channel column survives and each channel
  needs its own perturbation.
* **The window gets longer.**  A mediated path that chains a second adstock
  behind the model's own outlives it, so the evaluation window is sized for
  the longest path spend can take -- measured on the graph, not declared.

Both the measurement and the check that the increment is complete live in
:mod:`~pymc_marketing.mmm.spend_reach`, which reads them off single-date spend
perturbations.  This module asks it for a window length and a
mode and otherwise knows nothing about either.

Estimands
---------
:meth:`Incrementality.compute_incremental_contribution` is a *unilateral
intervention*: each channel's number answers "what changes if this channel's
spend is scaled by ``counterfactual_spend_factor``, holding the others at
their actual spend".  At the default ``factor = 0`` that is the familiar
leave-one-out question, "what would we lose without this channel"; at
``0.5`` it is a halving and at ``1.01`` a one-percent increase, and neither
is a leave-one-out.
:meth:`Incrementality.compute_joint_incremental_contribution` applies the
same factor to every channel at once and answers "how much does media drive
in total".

Both intervene on *spend*, which is not the same as removing a channel's
term from the model: at ``factor = 0`` they coincide only where zero spend
produces zero contribution, as it does for a saturation through the origin
but not for one with an intercept.

The two estimands agree only when the response is additive in the channels,
that is under ``link="identity"`` with no channel-dependent effect.
Otherwise they differ by the interaction between the channels, and the sign
of the gap is not fixed: at ``factor = 0`` with strictly positive
contributions the unilateral numbers sum to *more* than the joint, because
interaction mass is counted by every channel that touches it, but with
contributions of mixed sign, or with ``factor > 1``, the gap can go the
other way.  Summing per-channel increments is not a way to get a total
either way, and the gap is a property of the model rather than an error in
either number.

Path estimands
--------------
A model with a mediated effect has more than one path from spend to the
response.  Write :math:`x` for actual spend, :math:`x'` for the
counterfactual, and :math:`M(x)` for the value the model implies for its
mediators at actual spend, for one posterior draw.  It is never an observed
series.  The ``paths`` argument of the increments and of the ratios picks
one of three differences:

.. math::

    \text{total} &= Y(x) - Y(x') \\
    \text{direct} &= Y(x) - Y(x', M(x)) \\
    \text{mediated} &= Y(x', M(x)) - Y(x')

with the signs flipped for a factor above one, as for the total.  The direct
path moves spend and keeps every mediator where the model had it under actual
spend: what the channel delivered with the lower funnel where it was.  The
mediated path is the rest, so the two add up to the total for every draw.
:meth:`Incrementality.decompose_incremental_contribution` returns all three
from one evaluation, next to the spend the counterfactual moves.

What is held comes from the model and not from the request.  An effect
declares ``role="mediator"`` and the nodes it routes spend through in its
:class:`~pymc_marketing.mmm.additive_effect.IncrementalitySpec`, the
declaration is checked against the graph, and a direct path holds the terms
of every mediator effect at once.  A model with none answers the direct path
with its total and the mediated path with zeros.

In the terms of the mediation literature [1]_ [2]_ the names depend on the
factor, because the treated arm is whichever scenario has more spend:

========  ============================  ==============================
factor    direct                        mediated
========  ============================  ==============================
``<= 1``  total natural direct effect   pure natural indirect effect
``> 1``   pure natural direct effect    total natural indirect effect
========  ============================  ==============================

The other decomposition, with the mediators at their counterfactual value, is
not computed.

Two more quantities are read from the same evaluation.
:meth:`Incrementality.compute_incremental_mediator` is how far a declared
node moves under the total counterfactual, in the units its declaration
reports.  ``induced_spend=`` on the ratio methods adds the movement of the
mediators that are spend to the denominator, for a return on all the spend a
channel accounts for rather than on its own budget.

The increments, the ratios, the decomposition and the mediator movements carry
an :class:`~pymc_marketing.mmm.estimand_label.EstimandLabel` as their one
attribute.  It records the request, the terms held, the mediators in the
denominator and whether the accounting was checked, so an array read back from
a file still says which of these it is.  A table made from a result does not
keep it, and the two ``split_`` methods describe their results in attributes
of their own.

Examples
--------
Compute quarterly incremental contributions:

.. code-block:: python

    incremental = mmm.incrementality.compute_incremental_contribution(
        frequency="quarterly",
        start_date="2024-01-01",
        end_date="2024-12-31",
    )

Compute quarterly ROAS (when target variable is revenue):

.. code-block:: python

    roas = mmm.incrementality.contribution_over_spend(
        frequency="quarterly",
        start_date="2024-01-01",
        end_date="2024-12-31",
    )

Compute monthly CAC (when target variable is customer count):

.. code-block:: python

    cac = mmm.incrementality.spend_over_contribution(
        frequency="monthly",
    )

Compute marginal ROAS (return on next dollar):

.. code-block:: python

    mroas = mmm.incrementality.marginal_contribution_over_spend(
        frequency="quarterly",
    )

Split each channel's effect into what it delivered directly and what went
through the mediators, and take a direct-only ROAS (for a model with a
mediator effect):

.. code-block:: python

    parts = mmm.incrementality.decompose_incremental_contribution(
        frequency="all_time",
    )
    direct_roas = mmm.incrementality.contribution_over_spend(
        frequency="all_time",
        paths="direct",
    )

Read what a result is before using it:

.. code-block:: python

    from pymc_marketing.mmm import EstimandLabel

    label = EstimandLabel.read(direct_roas)
    label.definition  # "[Y(x) - Y(x', M(x))] / [S(x) - S(x')]"
    label.held  # the terms kept at their factual value

References
----------
Google MMM Paper: https://storage.googleapis.com/gweb-research2023-media/pubtools/3806.pdf

.. [1] Robins, J. M. and Greenland, S. (1992). Identifiability and
   exchangeability for direct and indirect effects. *Epidemiology*, 3(2),
   143-155.
.. [2] Pearl, J. (2001). Direct and indirect effects. *Proceedings of the
   Seventeenth Conference on Uncertainty in Artificial Intelligence*, 411-420.
"""

from __future__ import annotations

import warnings
from collections.abc import Sequence
from functools import cached_property, partial
from typing import TYPE_CHECKING, Any, Literal

import numpy as np
import pandas as pd
import xarray as xr

from pymc_marketing.data.idata.mmm_wrapper import MMMIDataWrapper
from pymc_marketing.data.idata.schema import Frequency
from pymc_marketing.mmm.counterfactual import (
    CounterfactualEvaluator,
    CounterfactualScenarios,
    Estimand,
    EvaluationWindows,
)
from pymc_marketing.mmm.estimand_label import PathEffect
from pymc_marketing.mmm.evaluator_cache import constant_data_fingerprint
from pymc_marketing.mmm.incrementality.allocation import _split_allocation
from pymc_marketing.mmm.incrementality.arguments import (
    _induced_names,
    _validate_horizon,
    _validate_paths,
    _validate_scope,
    _validated_names,
)
from pymc_marketing.mmm.incrementality.carryover import (
    INCOMPLETE_SPLIT_NOTE,
    _carryover_attrs,
    _carryover_band_to_matrix,
    _finish_counterfactual_matrix,
    _stack_current_future,
)
from pymc_marketing.mmm.incrementality.closed_form import (
    _current_future_closed_form,
    _split_closed_form,
)
from pymc_marketing.mmm.incrementality.guards import (
    _check_reach_supports_split,
    _refuse_unsupported_closed_form,
)
from pymc_marketing.mmm.incrementality.kernel import kernel_trailing_lags
from pymc_marketing.mmm.incrementality.pipeline import (
    _compute_increments,
    _compute_results,
)
from pymc_marketing.mmm.incrementality.posterior import subsample_draws_per_chain
from pymc_marketing.mmm.incrementality.readouts import (
    PeriodBand,
    PeriodCurrentFuture,
    PeriodTotal,
)
from pymc_marketing.mmm.incrementality.reducers import (
    CentralTendency,
    IdentityLinkReducer,
    IncrementalReducer,
    LogLinkReducer,
)
from pymc_marketing.mmm.incrementality.results import (
    PathReads,
    PeriodResults,
    _label,
    _mark_complete,
    _stack_period_arrays,
)
from pymc_marketing.mmm.incrementality.spend import (
    _aggregate_spend,
    _induced_movement,
    _spend_change,
    _spend_with_induced,
)
from pymc_marketing.mmm.mediation import resolve_mediators
from pymc_marketing.mmm.spend_reach import (
    _PKG_PREFIX,
    resolve_channel_dependent_effects,
)
from pymc_marketing.mmm.transformers import ConvMode
from pymc_marketing.names.mmm import IncrementalityResult, Var

if TYPE_CHECKING:
    from numpy.random import Generator, RandomState

    from pymc_marketing.mmm.mmm import MMM

# Re-exported for backwards compatibility: these names were module-level
# names of ``incrementality.py`` before it became a package.
from pymc_marketing.mmm.incrementality.closed_form import (
    ClosedFormInputs as ClosedFormInputs,
)
from pymc_marketing.mmm.incrementality.guards import (
    ALLOCATION_REQUIREMENT as ALLOCATION_REQUIREMENT,
)
from pymc_marketing.mmm.incrementality.guards import (
    CLOSED_FORM_REQUIREMENT as CLOSED_FORM_REQUIREMENT,
)
from pymc_marketing.mmm.incrementality.kernel import (
    BUILTIN_ADSTOCKS as BUILTIN_ADSTOCKS,
)
from pymc_marketing.mmm.incrementality.kernel import (
    CUSTOM_ADSTOCK_NOTE as CUSTOM_ADSTOCK_NOTE,
)
from pymc_marketing.mmm.incrementality.kernel import LAG_DIM as LAG_DIM
from pymc_marketing.mmm.incrementality.posterior import (
    _subsample_draws_per_chain as _subsample_draws_per_chain,
)
from pymc_marketing.mmm.incrementality.preparation import (
    PreparedEvaluation as PreparedEvaluation,
)
from pymc_marketing.mmm.incrementality.preparation import ProbedReach as ProbedReach
from pymc_marketing.mmm.incrementality.readouts import CurrentFuture as CurrentFuture
from pymc_marketing.mmm.incrementality.readouts import PeriodReadout as PeriodReadout
from pymc_marketing.mmm.incrementality.readouts import ReadoutContext as ReadoutContext
from pymc_marketing.mmm.incrementality.reduction import PathDeltas as PathDeltas
from pymc_marketing.mmm.incrementality.reduction import (
    PeriodReduction as PeriodReduction,
)
from pymc_marketing.mmm.incrementality.results import (
    PeriodIncrements as PeriodIncrements,
)

__all__ = [
    "CentralTendency",
    "CounterfactualEvaluator",
    "CounterfactualScenarios",
    "Estimand",
    "EvaluationWindows",
    "IdentityLinkReducer",
    "IncrementalReducer",
    "Incrementality",
    "LogLinkReducer",
    "kernel_trailing_lags",
    "subsample_draws_per_chain",
]


class Incrementality:
    """Incrementality and counterfactual analysis for MMM models.

    Computes incremental channel contributions by comparing predictions with
    actual spend vs. counterfactual (perturbed) spend, accounting for
    adstock carryover effects.  See the :mod:`module docstring
    <pymc_marketing.mmm.incrementality>` for the full mathematical
    formulation and design rationale.

    Parameters
    ----------
    model : MMM
        Fitted MMM model instance.  Its ``frozen_deterministics`` property
        decides which deterministics are held at their posterior values during
        counterfactual evaluation.
    idata : xr.DataTree, optional
        DataTree containing posterior samples and fit data.  Exactly one of
        ``idata`` and ``data`` must be provided.
    data : MMMIDataWrapper, optional
        Existing data wrapper to reuse instead of building one from ``idata``.

    Attributes
    ----------
    model : MMM
        The fitted model whose graph the counterfactuals are evaluated on.
    idata : xr.DataTree
        Posterior samples and fit data.
    data : MMMIDataWrapper
        Data wrapper for accessing model data.
    mediators : pd.DataFrame
        The mediator nodes the model's effects declare, one row each.

    Raises
    ------
    ValueError
        If both ``idata`` and ``data`` are provided, or neither is; or if the
        idata coordinates do not match the fitted model's.

    Notes
    -----
    Computation reuses compiled evaluators cached on the fitted model, so repeated calls do not recompile.  A call
    leases the evaluator it uses and returns it when it finishes, so concurrent calls on one model each hold their own
    evaluator -- a call that finds the cache empty compiles one -- rather than sharing the draws it is rebound to.
    An in-place edit of ``idata.constant_data`` while an instance is held is not detected by that instance; a fresh
    ``mmm.incrementality`` sees it.

    Examples
    --------
    >>> incr = mmm.incrementality
    >>> roas = incr.contribution_over_spend(frequency="quarterly")
    >>> cac = incr.spend_over_contribution(frequency="monthly")
    """

    def __init__(
        self,
        model: MMM,
        idata: xr.DataTree | None = None,
        data: MMMIDataWrapper | None = None,
    ):
        if idata is not None and data is not None:
            raise ValueError("Provide either 'idata' or 'data', not both.")
        if idata is None and data is None:
            raise ValueError("Provide either 'idata' or 'data'.")

        self.model = model
        if data is None:
            data = MMMIDataWrapper.from_mmm(model, idata)
        self.data = data
        self.idata = data.idata

        in_model_not_idata, in_idata_not_model = self.data.compare_coords(model)
        if in_idata_not_model or in_model_not_idata:
            raise ValueError(
                "idata coordinates don't match the fitted model. "
                "Compute incrementality on the original (unfiltered) data "
                "first, then aggregate the results."
            )

    def compute_incremental_contribution(
        self,
        frequency: Frequency,
        start_date: str | pd.Timestamp | None = None,
        end_date: str | pd.Timestamp | None = None,
        include_carryover: bool = True,
        num_samples: int | None = None,
        random_state: RandomState | Generator | None = None,
        counterfactual_spend_factor: float = 0.0,
        central_tendency: CentralTendency = "median",
        *,
        paths: PathEffect = "total",
    ) -> xr.DataArray:
        r"""Compute incremental channel contributions using counterfactual analysis.

        Core incrementality function.  Compares the model's prediction under
        actual spend with its prediction under a counterfactual spend
        scenario, properly accounting for adstock carryover.  Results are
        always returned in the original scale of the target variable, with the
        model's link function applied -- see the :mod:`module docstring
        <pymc_marketing.mmm.incrementality>` for the full mathematical
        formulation and for what per-channel increments do and do not mean
        under a multiplicative (log-link) model.

        Parameters
        ----------
        frequency : {"original", "weekly", "monthly", "quarterly", "yearly", "all_time"}
            Time aggregation frequency. ``"original"`` uses data's native
            frequency. ``"all_time"`` returns a single value across the entire
            period.
        start_date : str or pd.Timestamp, optional
            Start date for evaluation window. If None, uses start of fitted data.
        end_date : str or pd.Timestamp, optional
            End date for evaluation window. If None, uses end of fitted data.
        include_carryover : bool, default=True
            Include adstock carryover effects.  When True, prepends ``l_max``
            observations before the period to capture historical effects
            carrying into the evaluation period. The dates summed outside the
            period follow ``adstock.mode``: after the period for ``After``,
            and on both sides for ``Before`` and ``Overlap``.  Under
            ``Before`` the dates after the period hold the movement of an
            effect whose own adstock carries forward.
        num_samples : int or None, optional
            Number of posterior samples to use. If None, all samples are used.
            Otherwise the same randomly chosen draws are kept in every chain,
            ``ceil(num_samples / n_chains)`` of them (all of them if that is
            as many as each chain has), under the posterior's ``chain`` and
            ``draw`` labels.  Every chain keeps at least one
            draw, so with many chains (as from ensemble samplers) the call
            can use far more than ``num_samples`` draws.
        random_state : RandomState or Generator or None, optional
            Random state for reproducible subsampling.
            Only used when ``num_samples`` is not None.
        counterfactual_spend_factor : float, default=0.0
            Multiplicative factor *α* applied to channel spend in the
            counterfactual scenario.

            - ``0.0`` (default): Zeroes out channel spend → **total**
              incremental contribution (classic on/off counterfactual).
            - ``1.01``: Scales spend to 101% of actual → **marginal**
              incremental contribution (response to a 1 % spend increase).
            - Any value ≥ 0: Supported.  Values > 1 measure the upside of
              *more* spend; values in (0, 1) measure the cost of *less* spend.

            Note that *α* intervenes on **spend**, which is not the same as
            removing a channel's *effect*.  The two coincide only when the
            saturation maps zero spend to zero contribution (as
            :class:`~pymc_marketing.mmm.components.saturation.LogSaturation`
            does).  With a saturation whose value at zero spend is non-zero,
            or with ``time_varying_media`` scaling the contribution, ``0.0``
            still leaves a residual channel effect in the response.  To remove
            a component's effect outright, use
            :meth:`~pymc_marketing.mmm.mmm.MMM.compute_counterfactual_contributions_dataset`.
        central_tendency : {"median", "mean"}, default="median"
            Central tendency of the predictions being differenced.  Only
            meaningful for non-linear links: under ``link="log"`` the model's
            response-scale prediction :math:`\exp(\mu)\,s` is the *median* of
            the ``LogNormal`` likelihood, and ``"mean"`` rescales it by
            :math:`\exp(\sigma^2 / 2)` to give an increment on the
            conditional-mean scale.  Under ``link="identity"`` it is a no-op
            for the likelihoods whose mean is ``mu``, but it *raises* for
            ``TruncatedNormal``: the truncation correction is an offset that
            is nonlinear in ``mu``, so it neither cancels in the difference
            nor folds into the reducer's scale.  Use ``"median"`` there, or
            :meth:`~pymc_marketing.mmm.mmm.MMM.compute_counterfactual_contributions_dataset`,
            which corrects a level rather than a difference.  A wrapped
            likelihood (``Censored``, ``Scaled``) is refused under ``"mean"``
            on either link and by both methods, because the wrapper moves the
            observed mean off any ``mu``-based quantity; use ``"median"``.
        paths : {"total", "direct", "mediated"}, default="total"
            Which paths from spend to the response the increment follows.  Only
            a model with a channel-dependent ``mu_effect`` has more than one.

            - ``"total"``: every path.  Spend is moved and everything
              downstream of it follows.
            - ``"direct"``: spend is moved and every mediator is kept at the
              value the model implies for it under *actual* spend, draw by
              draw.  What the channel delivered with the lower funnel where
              it was.
            - ``"mediated"``: the rest of the total, so that ``"direct"`` and
              ``"mediated"`` add up to ``"total"`` for every draw.

            A mediator is a ``mu_effect`` whose
            :class:`~pymc_marketing.mmm.additive_effect.IncrementalitySpec`
            declares ``role="mediator"``.  ``"direct"`` holds all of them at
            once, and the result's label lists their terms.  A model with none
            answers ``"direct"`` with its total and ``"mediated"`` with zeros.
            See *Path estimands* in the :mod:`module docstring
            <pymc_marketing.mmm.incrementality>`.

        Returns
        -------
        xr.DataArray
            Incremental contributions in original scale.  The result carries an
            :class:`~pymc_marketing.mmm.estimand_label.EstimandLabel` as its one
            attribute, which says what was asked for and what was held; read it
            with ``EstimandLabel.read(result)`` before selecting from the
            result.  Dimensions:

            - ``(chain, draw, date, channel, *custom_dims)`` when
              ``frequency != "all_time"``
            - ``(chain, draw, channel, *custom_dims)`` when
              ``frequency == "all_time"``

            For models with hierarchical dimensions like ``dims=("country",)``,
            output has shape ``(chain, draw, date, channel, country)``.

            **Sign convention**: The result is always
            ``Y(perturbed) − Y(actual)`` when *α > 1* and
            ``Y(actual) − Y(counterfactual)`` when *α < 1* (including 0).
            Both total and marginal incrementality are therefore positive for
            channels with a positive effect.

            **Estimand**: each channel's number is a *unilateral intervention*
            -- what changes when that channel's spend is scaled by *α*, with the
            others at actual spend.  At *α = 0* that is the leave-one-out
            question.  The numbers sum to the total only when the response is
            additive in the channels; see
            :meth:`compute_joint_incremental_contribution`.

            **End of the data**: with ``include_carryover=True`` and
            ``ConvMode.After``, a period's increment is summed only up to the
            last fitted date, which leaves out the carryover the data does not
            show: that of the last periods, and with the default ``end_date``
            that of the ``"all_time"`` period.
            Their numbers are then lower bounds on the periods' effects, not
            totals, provided more spend never lowers the response on a later
            date (as with the library's adstocks and saturations and
            non-negative coefficients, under either link) and the spend probe
            bounded the reach, the usual case (``effective_horizon`` is then in
            the ``attrs`` of :meth:`split_incremental_contribution_over_time`).
            The shortfall grows with the spend late in the data;
            :meth:`split_incremental_contribution_current_future` flags those
            periods with ``complete=False``.

        Raises
        ------
        ValueError
            If frequency is invalid, period dates are outside fitted data
            range, ``counterfactual_spend_factor`` is negative, or
            ``central_tendency`` is not one of ``{"median", "mean"}``.  Also
            raised if a ``mu_effect`` declares fewer carryover lags, or a
            narrower ``evaluation_mode``, than a spend counterfactual was
            measured to need (a declaration narrower than what was measured is
            refused rather than silently overridden); if the model produces
            non-finite predictions (NaN or infinity) for some posterior draw,
            which usually means a transform is dividing zero by zero; or if a
            post-fit mutation of an auxiliary date-indexed input is detected
            (``MMM.sample_posterior_predictive(..., clone_model=False)`` or a
            direct ``pm.set_data(...)`` call after fitting).  See
            :mod:`~pymc_marketing.mmm.spend_reach` for the full story on each.

            For ``paths`` other than ``"total"``: if the graph contradicts the
            roles the effects declare (see
            :func:`~pymc_marketing.mmm.mediation.check_roles`), or if an
            evaluated term takes another value on a period's window than on
            the full date axis with spend unchanged, in which case the message
            names the term and ``evaluation_mode="full"``.
        NotImplementedError
            If the model's link function has no :class:`~pymc_marketing.mmm.incrementality.reducers.IncrementalReducer`,
            or a
            ``mu_effect`` that depends on channel spend has not opted in via
            :meth:`~pymc_marketing.mmm.additive_effect.MuEffect.incrementality_spec`.
            Also raised if a path from spend to the linear predictor passes
            through a random variable or a frozen deterministic, which an
            evaluation conditioned on the posterior holds fixed, so that the
            path would be left out of the increment; see
            :func:`~pymc_marketing.mmm.spend_reach.refuse_blocked_spend_paths`.
            Also raised if the accounted nodes (``channel_contribution`` plus
            the resolved effects) do not reproduce the full move in the linear
            predictor, which means some path from spend to the response is
            unattributed; see
            :meth:`~pymc_marketing.mmm.spend_reach.SpendProbe.assert_increment_is_complete`.

            For ``paths`` other than ``"total"``: if a ``mu_effect`` that
            depends on channel spend declares no role, if the model's linear
            predictor cannot be recovered to check the path against, or if the
            evaluated terms do not carry its whole move on the rows of the
            request.

        Warns
        -----
        UserWarning
            If a spend counterfactual's reach could not be measured because no
            interior date could be probed, the evaluation falls back to
            evaluating every period on the full date axis instead of a window,
            which is correct but slower, and the completeness check above is
            skipped for lack of anything to compare it against.  See
            :meth:`~pymc_marketing.mmm.spend_reach.SpendProbe.measure`.

            If a date-indexed posterior variable that is not cut to windows
            meets a windowed ``date`` axis in a term the request reads on each
            window, every period is evaluated on the full date axis, which is
            correct but slower.  The message names the variables; see
            :attr:`~pymc_marketing.mmm.additive_effect.MuEffect.frozen_deterministics`.

        See Also
        --------
        compute_joint_incremental_contribution :
            All channels perturbed together, for a total rather than a split.

        References
        ----------
        Google MMM Paper:
        https://storage.googleapis.com/gweb-research2023-media/pubtools/3806.pdf


        Examples
        --------
        Compute quarterly incremental contributions:

        .. code-block:: python

            incremental = mmm.incrementality.compute_incremental_contribution(
                frequency="quarterly",
                start_date="2024-01-01",
                end_date="2024-12-31",
            )

        Mean contribution per channel per quarter:

        .. code-block:: python

            incremental.mean(dim=["chain", "draw"])

        Total annual contribution (all_time):

        .. code-block:: python

            annual = mmm.incrementality.compute_incremental_contribution(
                frequency="all_time",
                start_date="2024-01-01",
                end_date="2024-12-31",
            )

        Quarterly marginal incrementality (1 % spend increase):

        .. code-block:: python

            marginal = mmm.incrementality.compute_incremental_contribution(
                frequency="quarterly",
                counterfactual_spend_factor=1.01,
            )

        """
        increment, results = self._increment(
            scope="per_channel",
            paths=paths,
            frequency=frequency,
            start_date=start_date,
            end_date=end_date,
            include_carryover=include_carryover,
            num_samples=num_samples,
            random_state=random_state,
            counterfactual_spend_factor=counterfactual_spend_factor,
            central_tendency=central_tendency,
        )
        return _label(
            results,
            quantity="incremental_contribution",
            scope="per_channel",
            frequency=frequency,
            counterfactual_spend_factor=counterfactual_spend_factor,
            include_carryover=include_carryover,
            central_tendency=central_tendency,
            paths=paths,
        ).attach(increment)

    def compute_joint_incremental_contribution(
        self,
        frequency: Frequency,
        start_date: str | pd.Timestamp | None = None,
        end_date: str | pd.Timestamp | None = None,
        include_carryover: bool = True,
        num_samples: int | None = None,
        random_state: RandomState | Generator | None = None,
        counterfactual_spend_factor: float = 0.0,
        central_tendency: CentralTendency = "median",
        *,
        paths: PathEffect = "total",
    ) -> xr.DataArray:
        r"""Compute the incremental contribution of *all* channels together.

        Perturbs every channel in the same counterfactual and returns one number
        per period, rather than perturbing channels one at a time.

        This is a different estimand from summing
        :meth:`compute_incremental_contribution` over ``channel``, and the
        difference is not an error in either of them.  Per-channel increments are
        *unilateral*: each answers "what changes if this channel's spend is
        scaled by *α*, holding the others at their actual spend" -- at the
        default *α = 0*, "what would we lose without this channel".  Whenever the
        response is not additive in the channels -- under ``link="log"``, or when
        a ``mu_effect`` mixes channels before they reach the response -- the two
        disagree by the interaction between the channels.  Under
        ``link="identity"`` with no channel-dependent effects they coincide
        exactly.

        The direction of the disagreement is not fixed.  With strictly positive
        contributions at *α = 0* the unilateral numbers sum to more than the
        joint, since interaction mass is counted by every channel that touches
        it; with contributions of mixed sign, or with *α > 1*, the sum can fall
        short instead.  Either way it is not a total.

        Report this number when the question is "how much of the target does
        media drive in total", and the per-channel ones when the question is
        "which channel should I cut".  Adding the per-channel numbers up answers
        neither.

        Parameters
        ----------
        frequency : {"original", "weekly", "monthly", "quarterly", "yearly", "all_time"}
            Time aggregation frequency, as in
            :meth:`compute_incremental_contribution`.
        start_date : str or pd.Timestamp, optional
            Start date for evaluation window.  If None, uses start of fitted data.
        end_date : str or pd.Timestamp, optional
            End date for evaluation window.  If None, uses end of fitted data.
        include_carryover : bool, default=True
            Include adstock carryover effects.
        num_samples : int or None, optional
            Number of posterior samples to use.
            Rounded up to a multiple of the number of chains; see
            :meth:`compute_incremental_contribution`.
        random_state : RandomState or Generator or None, optional
            Random state for reproducible subsampling.
        counterfactual_spend_factor : float, default=0.0
            Multiplicative factor applied to *every* channel's spend.
        central_tendency : {"median", "mean"}, default="median"
            Central tendency of the predictions being differenced.
        paths : {"total", "direct", "mediated"}, default="total"
            Which paths from spend to the response the increment follows, as
            in :meth:`compute_incremental_contribution`.

        Returns
        -------
        xr.DataArray
            Joint incremental contribution in original scale, with dimensions
            ``(chain, draw, date, *custom_dims)``, or without ``date`` when
            ``frequency == "all_time"``.  There is no ``channel`` dimension: the
            number is not attributable to a single channel.

        Examples
        --------
        Total media incrementality, and how far the per-channel numbers are from
        it:

        .. code-block:: python

            joint = mmm.incrementality.compute_joint_incremental_contribution(
                frequency="all_time"
            )
            unilateral = mmm.incrementality.compute_incremental_contribution(
                frequency="all_time"
            )
            interaction = (
                unilateral.sum("channel").mean(("chain", "draw"))
                / joint.mean(("chain", "draw"))
                - 1
            )

        See Also
        --------
        compute_incremental_contribution : Per-channel, unilateral increments.
        """
        increment, results = self._increment(
            scope="joint",
            paths=paths,
            frequency=frequency,
            start_date=start_date,
            end_date=end_date,
            include_carryover=include_carryover,
            num_samples=num_samples,
            random_state=random_state,
            counterfactual_spend_factor=counterfactual_spend_factor,
            central_tendency=central_tendency,
        )
        return _label(
            results,
            quantity="incremental_contribution",
            scope="joint",
            frequency=frequency,
            counterfactual_spend_factor=counterfactual_spend_factor,
            include_carryover=include_carryover,
            central_tendency=central_tendency,
            paths=paths,
        ).attach(increment)

    def decompose_incremental_contribution(
        self,
        frequency: Frequency,
        start_date: str | pd.Timestamp | None = None,
        end_date: str | pd.Timestamp | None = None,
        include_carryover: bool = True,
        num_samples: int | None = None,
        random_state: RandomState | Generator | None = None,
        counterfactual_spend_factor: float = 0.0,
        central_tendency: CentralTendency = "median",
        *,
        scope: Estimand = "per_channel",
        induced_spend: Sequence[str] | None = None,
    ) -> xr.Dataset:
        r"""Split an incremental contribution into its direct and mediated parts.

        One call, one evaluation and one set of posterior draws for the total,
        the two parts, the spend the counterfactual moves and the spend it
        induces.  Any ratio of them, at any level of aggregation, is then
        arithmetic on one result.  Asking for the parts one by one with
        ``num_samples`` and a ``Generator`` would draw a different subsample
        each time.

        Parameters
        ----------
        frequency : {"original", "weekly", "monthly", "quarterly", "yearly", "all_time"}
            Time aggregation frequency, as in
            :meth:`compute_incremental_contribution`.
        start_date, end_date : str or pd.Timestamp, optional
            Date range for computation.
        include_carryover : bool, default=True
            Include adstock carryover effects.
        num_samples : int or None, optional
            Number of posterior samples to use; see
            :meth:`compute_incremental_contribution`.
        random_state : RandomState or Generator or None, optional
            Random state for reproducible subsampling.
        counterfactual_spend_factor : float, default=0.0
            Multiplicative factor applied to spend in the counterfactual.
        central_tendency : {"median", "mean"}, default="median"
            Central tendency of the predictions being differenced.
        scope : {"per_channel", "joint"}, default="per_channel"
            Whether each channel is moved on its own, as in
            :meth:`compute_incremental_contribution`, or all of them together,
            as in :meth:`compute_joint_incremental_contribution`.
        induced_spend : sequence of str, optional
            Names of declared mediators with ``is_spend=True``, as in
            :meth:`contribution_over_spend`.  Their summed movement is returned
            as ``induced_spend``.  Unlike a ratio, the decomposition takes
            mediators with fewer dimensions than the model, such as a national
            one in a panel model, as long as the named ones share theirs.

        Returns
        -------
        xr.Dataset
            Each variable carries its own
            :class:`~pymc_marketing.mmm.estimand_label.EstimandLabel`; the
            dataset has no attributes.

            - ``total``, ``direct``, ``mediated``: the three paths of
              :meth:`compute_incremental_contribution`, with
              ``direct + mediated == total`` for every draw, to rounding.
              ``total`` equals the method's own total to rounding and not
              bit for bit: the terms are added in another order.
            - ``spend_change``: the channel spend the counterfactual removes or
              adds over each period, ``|1 - factor|`` times the spend the
              ratio methods divide by.  No ``chain`` or ``draw`` dimension, and
              summed over ``channel`` under ``scope="joint"``.
            - ``induced_spend``, with ``induced_spend=``: the summed movement
              of the named mediators, per draw, in the mediators' own
              dimensions and with the sign of ``spend_change``.

            With ``induced_spend=`` the variables share a boolean ``complete``
            coordinate, false for the periods whose carryover runs past the
            dates the period sums; see :meth:`compute_incremental_mediator`.

        Raises
        ------
        ValueError, NotImplementedError
            As for ``paths="direct"`` in
            :meth:`compute_incremental_contribution`, and as for
            ``induced_spend`` in :meth:`contribution_over_spend` except for its
            rule on dimensions.

        Examples
        --------
        The share of each channel's effect that goes through the funnel:

        .. code-block:: python

            parts = mmm.incrementality.decompose_incremental_contribution(
                frequency="all_time"
            )
            mediated_share = (parts.mediated / parts.total).drop_attrs()

        A direct-only ROAS over every geo of a panel model.  Each part is
        summed over its own dimensions before anything is divided, and the
        attributes are dropped because the quotient is a new quantity that
        neither label describes:

        .. code-block:: python

            cells = ("channel", "geo")
            direct_roas = (
                parts.direct.sum(cells) / parts.spend_change.sum(cells)
            ).drop_attrs()

        A ROAS over all incremental spend, with a national spend mediator:

        .. code-block:: python

            parts = mmm.incrementality.decompose_incremental_contribution(
                frequency="all_time", induced_spend=["lower_funnel"]
            )
            roas = (
                parts.total.sum(cells)
                / (parts.spend_change.sum(cells) + parts.induced_spend.sum("channel"))
            ).drop_attrs()
        """
        _validate_scope(scope)
        induced = (
            ()
            if induced_spend is None
            else _validated_names(induced_spend, "induced_spend")
        )
        paths: tuple[PathEffect, ...] = ("total", "direct", "mediated")
        results = _compute_results(
            self,
            scope=scope,
            frequency=frequency,
            start_date=start_date,
            end_date=end_date,
            include_carryover=include_carryover,
            num_samples=num_samples,
            random_state=random_state,
            counterfactual_spend_factor=counterfactual_spend_factor,
            central_tendency=central_tendency,
            readout=PeriodTotal(),
            reads=PathReads(
                wanted=paths,
                mediators=induced,
                induced_into="decomposition" if induced else None,
            ),
        )
        arrays: dict[str, xr.DataArray] = {
            path: _stack_period_arrays(results.responses[path], frequency)
            for path in paths
        }
        described: dict[str, dict[str, Any]] = {
            path: {
                "quantity": "incremental_contribution",
                "central_tendency": central_tendency,
                "paths": path,
            }
            for path in paths
        }
        spend_change = IncrementalityResult.SPEND_CHANGE
        arrays[spend_change] = _spend_change(
            self,
            frequency=frequency,
            start_date=start_date,
            end_date=end_date,
            counterfactual_spend_factor=counterfactual_spend_factor,
            scope=scope,
            like=arrays["total"],
        )
        described[spend_change] = {"quantity": spend_change}
        if results.mediators:
            induced_spend_name = IncrementalityResult.INDUCED_SPEND
            arrays[induced_spend_name] = _induced_movement(results, frequency)
            described[induced_spend_name] = {
                "quantity": induced_spend_name,
                "induced": results.mediators,
            }
        return xr.Dataset(
            {
                name: _label(
                    results,
                    scope=scope,
                    frequency=frequency,
                    counterfactual_spend_factor=counterfactual_spend_factor,
                    include_carryover=include_carryover,
                    **described[name],
                ).attach(_mark_complete(array, results.complete, frequency))
                for name, array in arrays.items()
            }
        )

    def compute_incremental_mediator(
        self,
        frequency: Frequency,
        start_date: str | pd.Timestamp | None = None,
        end_date: str | pd.Timestamp | None = None,
        include_carryover: bool = True,
        num_samples: int | None = None,
        random_state: RandomState | Generator | None = None,
        counterfactual_spend_factor: float = 0.0,
        *,
        scope: Estimand = "per_channel",
        mediators: Sequence[str] | None = None,
    ) -> xr.Dataset:
        r"""Compute how far a spend counterfactual moves the declared mediators.

        A mediator is a node between spend and the response that a
        ``mu_effect`` declares: demand, branded search, the spend of a lower
        funnel channel.  For each one this returns, per draw,

        .. math::

            \sum_{t} \bigl[ M_t(x) - M_t(x') \bigr],

        the node under actual spend minus the node under the counterfactual,
        summed over the dates each period is evaluated on, in the units the
        declaration reports.  For ``counterfactual_spend_factor > 1`` the sign
        is flipped, as for the response, so a node that grows with spend moves
        by a positive amount either way.

        Parameters
        ----------
        frequency : {"original", "weekly", "monthly", "quarterly", "yearly", "all_time"}
            Time aggregation frequency, as in
            :meth:`compute_incremental_contribution`.
        start_date, end_date : str or pd.Timestamp, optional
            Date range for computation.
        include_carryover : bool, default=True
            Include the movement a period's spend causes on the dates outside
            the period, as in :meth:`compute_incremental_contribution`.
        num_samples : int or None, optional
            Number of posterior samples to use; see
            :meth:`compute_incremental_contribution`.
        random_state : RandomState or Generator or None, optional
            Random state for reproducible subsampling.
        counterfactual_spend_factor : float, default=0.0
            Multiplicative factor applied to spend in the counterfactual.
        scope : {"per_channel", "joint"}, default="per_channel"
            Whether each channel is moved on its own or all of them together.
        mediators : sequence of str, optional
            Names of the declared mediators to report; see :attr:`mediators`.
            By default every one that can be read, with a warning that names
            any that cannot.

        Returns
        -------
        xr.Dataset
            One variable per mediator, named as declared, with dimensions
            ``(chain, draw, date, channel, *dims of the node)``: without
            ``date`` for ``"all_time"``, without ``channel`` under
            ``scope="joint"``, and with the node's own dimensions, which can be
            fewer than the model's.  Each variable carries its
            :class:`~pymc_marketing.mmm.estimand_label.EstimandLabel` and a
            boolean ``complete`` coordinate, false for the periods whose
            carryover runs past the dates the period sums: the movement there
            is the part those dates cover.

        Raises
        ------
        ValueError
            If the model declares no mediator, a name is not declared, or a
            named mediator cannot be read; if a mediator takes another value
            on a period's evaluation window than on the full date axis with
            spend unchanged, in which case the message names it and
            ``evaluation_mode="full"``; and as for
            :meth:`compute_incremental_contribution`.
        NotImplementedError
            As for :meth:`compute_incremental_contribution`.

        Warns
        -----
        UserWarning
            If ``mediators`` is left out and a declared mediator cannot be
            read.

        Notes
        -----
        The movement is that of the whole node under the total counterfactual.
        It is not split by the path spend took to reach the node.

        ``complete`` is read off the last lag at which the spend probe measured
        each node of the request to move, also for a model evaluated on the
        full date axis.  A period is complete when that lag after its last
        spend date is a date it sums.  Under every adstock ``mode`` the dates
        a period sums reach that lag unless the data ends first, so a period
        is marked incomplete only when its carryover runs past the last fitted
        date.  For a model no probe can be placed on, the declarations stand
        in for the measurement: the
        adstock's own kernel plus the widest carryover the channel-dependent
        effects declare, or the carryover the effects that declare a node
        declare for it, if that is wider.  A node none of its effects declares
        carryover for is bounded by nothing, and so is a node the probe finds
        still moving at the last fitted date, or before the date it perturbed:
        no period is marked complete.

        Examples
        --------
        .. code-block:: python

            moved = mmm.incrementality.compute_incremental_mediator(
                frequency="quarterly", mediators=["demand"]
            )
            moved["demand"].mean(("chain", "draw"))
        """
        _validate_scope(scope)
        names = None if mediators is None else _validated_names(mediators, "mediators")
        results = _compute_results(
            self,
            scope=scope,
            frequency=frequency,
            start_date=start_date,
            end_date=end_date,
            include_carryover=include_carryover,
            num_samples=num_samples,
            random_state=random_state,
            counterfactual_spend_factor=counterfactual_spend_factor,
            central_tendency="median",
            readout=PeriodTotal(),
            reads=PathReads(wanted=(), mediators=names),
        )
        return xr.Dataset(
            {
                mediator.name: _label(
                    results,
                    quantity="incremental_mediator",
                    scope=scope,
                    frequency=frequency,
                    counterfactual_spend_factor=counterfactual_spend_factor,
                    include_carryover=include_carryover,
                    mediator=mediator,
                ).attach(
                    _mark_complete(
                        _stack_period_arrays(
                            results.movements[mediator.name], frequency
                        ),
                        results.complete,
                        frequency,
                    )
                )
                for mediator in results.mediators
            }
        )

    @property
    def mediators(self) -> pd.DataFrame:
        """The mediator nodes the model's effects declare, one row each.

        The names are what :meth:`compute_incremental_mediator` takes as
        ``mediators`` and the ratio methods take as ``induced_spend``.  A node
        with a fault is a row and not an exception, so the table can be read on
        a model whose declarations are still being written.

        Returns
        -------
        pd.DataFrame
            Sorted by name, with columns

            - ``name``, ``variable``: the declared name and the model variable.
            - ``effects``: the classes of the effects that declare it.
            - ``units``, ``scale``, ``is_spend``: as declared.
            - ``feeds_term``: whether a term of the linear predictor reads the
              node.  A spend mediator that feeds none cannot enter a
              denominator.
            - ``readable``: whether its movement can be reported.
            - ``problem``: why the node cannot be used at all, or ``None``.
            - ``unreadable``: why its movement cannot be reported although the
              node can be held, or ``None``.

        Raises
        ------
        NotImplementedError
            If an effect of the model has not declared how it behaves under a
            counterfactual; see
            :meth:`~pymc_marketing.mmm.additive_effect.MuEffect.incrementality_spec`.
        ValueError
            If an effect's ``incrementality_spec`` returns something that is
            not a valid
            :class:`~pymc_marketing.mmm.additive_effect.IncrementalitySpec`.
        """
        registry = resolve_mediators(
            self.model, resolve_channel_dependent_effects(self.model)
        )
        # The text columns are objects, so that a missing value is None in
        # every pandas version, with or without text beside it.
        dtypes: dict[str, type] = {
            "name": object,
            "variable": object,
            "effects": object,
            "units": object,
            "scale": float,
            "is_spend": bool,
            "feeds_term": bool,
            "readable": bool,
            "problem": object,
            "unreadable": object,
        }
        return pd.DataFrame(
            {
                column: pd.Series(
                    [getattr(entry, column) for entry in registry], dtype=dtype
                )
                for column, dtype in dtypes.items()
            }
        )

    def split_incremental_contribution_over_time(
        self,
        frequency: Frequency,
        start_date: str | pd.Timestamp | None = None,
        end_date: str | pd.Timestamp | None = None,
        estimand: Literal["counterfactual", "allocation"] = "counterfactual",
        method: Literal["pipeline", "closed_form"] = "pipeline",
        num_samples: int | None = None,
        random_state: RandomState | Generator | None = None,
        counterfactual_spend_factor: float = 0.0,
        central_tendency: CentralTendency = "median",
    ) -> xr.DataArray:
        r"""Split each period's incremental contribution by when it lands.

        :meth:`compute_incremental_contribution` evaluates the response to each
        period's spend on every date the carryover reaches, then sums those
        dates.  This method keeps them.  Entry :math:`A[s, u]` is the increment
        that spend in period :math:`s` produces on date :math:`u`, so

        .. math::

            \sum_u A[s, u] = \text{compute\_incremental\_contribution}[s]

        holds to floating-point tolerance for ``estimand="counterfactual"``, for
        both links and either ``adstock_first``.  Rows are the
        carryover-inclusive value of a period's spend, up to the last fitted
        date (see Notes); reading a column instead (what landed on a date, from
        all earlier spend) is a different estimand when the response mixes
        cohorts, which is what ``estimand="allocation"`` provides.  Its rows are
        Aumann-Shapley values, so with ``adstock_first=True`` and a concave
        saturation they do not equal
        :meth:`compute_incremental_contribution`.

        In particular, the entries do not add up to ``channel_contribution``
        when saturation follows adstock (``adstock_first=True``, the default).
        Each row zeroes one period's spend against all the others, so with a
        concave response the period increments summed over ``spend_date``
        come in below the channel's total contribution, by how much depends on
        how saturated the channel is.  Use these numbers to value a period's
        spend, not to decompose the reported total; ``estimand="allocation"``
        is the one that reconciles with it.  On an identity-link model
        without mediated effects, the all-time counterfactual, which zeroes
        every period at once, matches ``channel_contribution``; the
        period increments match it only with ``adstock_first=False``, where the
        response is separable by cohort.  Under the log link
        ``channel_contribution`` lives in the linear predictor and the
        increments on the response scale, so neither matches it.

        Parameters
        ----------
        frequency : {"original", "weekly", "monthly", "quarterly", "yearly", "all_time"}
            Aggregation of the spend periods, as in
            :meth:`compute_incremental_contribution`.  At ``"original"`` a row is
            one date's spend and the realization axis is a lag axis; at an
            aggregated frequency a row is a period cohort spanning the period's
            dates plus the carryover after them.
        start_date, end_date : str or pd.Timestamp, optional
            Range of spend periods.  Defaults to the fitted data.
        estimand : {"counterfactual", "allocation"}, default="counterfactual"
            ``"counterfactual"`` zeroes (or scales) one period's spend and records
            the per-date response, which reconciles with today's incrementality
            row by row.  ``"allocation"`` splits each date's contribution among
            the spend periods that produced it, so that it reconciles with
            ``channel_contribution`` column by column; see the Notes.  It needs
            an identity link, a forward-looking adstock (``ConvMode.After``) and
            ``counterfactual_spend_factor=0``, and it covers the fitted dates
            only.
            It also needs a linear convolution for an adstock: the built-in ones
            are, a custom one is checked for homogeneity, warned about if it
            passes and refused if it fails.  With ``adstock_first=True`` it
            needs non-negative channel data and kernel weights too.
        method : {"pipeline", "closed_form"}, default="pipeline"
            ``"pipeline"`` evaluates the model once per spend period and is
            exact for every supported model.  ``"closed_form"`` computes the
            same matrix from the adstock kernel and the saturated spend, with
            no evaluation per period, for models where saturation runs first;
            see the Notes.  It raises on any other model:

            - ``adstock_first=True``, or a link other than identity;
            - a custom adstock, or one that is not ``ConvMode.After``;
            - a channel-dependent ``mu_effect``, or ``time_varying_media``;
            - a media transform the spend probe finds to carry spend over a
              window of dates or to mix channels;
            - an effect the spend probe cannot bound within the fitted dates,
              such as carryover longer than the data, which the pipeline still
              evaluates on the full date axis;
            - ``estimand="allocation"`` with a ``counterfactual_spend_factor``
              other than ``0``.
        num_samples : int or None, optional
            Number of posterior samples to use; all of them when None.
            Rounded up to a multiple of the number of chains; see
            :meth:`compute_incremental_contribution`.
        random_state : RandomState or Generator or None, optional
            Seed for the subsample.
        counterfactual_spend_factor : float, default=0.0
            As in :meth:`compute_incremental_contribution`.
        central_tendency : {"median", "mean"}, default="median"
            As in :meth:`compute_incremental_contribution`.

        Returns
        -------
        xr.DataArray
            Dims ``(chain, draw, spend_date, realization_date, channel,
            *custom_dims)``; for ``"all_time"`` ``spend_date`` is a scalar
            coordinate rather than a dimension.  The
            posterior is returned draw by draw: any summary belongs after
            whatever reduction the caller applies.  Coordinates:

            - ``spend_date``: the period end, matching ``date`` in
              :meth:`compute_incremental_contribution`; ``period_start`` on the
              same dimension gives the other bound.
            - ``observed`` on ``(spend_date, realization_date)``: ``False``
              where the period's carryover runs past the end of the fitted data.
              Those entries are ``NaN``, and they run from the first date after
              the last fitted date to the period's last spend date plus
              ``effective_horizon``, or, where no ``effective_horizon`` is
              reported, plus the lags described below.  The allocation never
              has such entries: its ``realization_date`` is the fitted dates,
              and ``observed`` is ``True`` throughout.
            - ``complete`` on ``spend_date``, for ``estimand="allocation"``
              only: ``False`` for a period whose carryover runs past the last
              fitted date, so that its row is the part of its effect the data
              can show.  A scalar for ``"all_time"``.

            Entries outside a period's evaluated dates are ``0``.  With a
            windowed evaluation (the usual case) the probe measured every date
            the period's spend moves, so these are zero by construction.  When
            the probe could not bound the reach, when ``adstock.mode`` is not
            ``ConvMode.After``, or when a date-indexed posterior variable that
            is not cut to windows meets a windowed ``date`` axis in a term the
            request reads on each window
            (see :attr:`~pymc_marketing.mmm.additive_effect.MuEffect.frozen_deterministics`),
            every period is evaluated on the full date axis
            (``assumptions["evaluation"] == "full_axis"``), and two things
            change.

            First, which dates a row covers follows ``adstock.mode``.  Under
            ``ConvMode.After`` a row runs from the period's start to the end of
            the axis, and the dates before the period are left out by
            convention: a node that reduces over ``date`` can move them, and
            keeping them would make rows overlap.  A leading kernel places real
            mass before the period, so those dates are kept: under
            ``ConvMode.Before`` and ``ConvMode.Overlap`` a row runs from the
            start of the axis to its end.

            Second, when the reach needs the full axis, because the probe
            could not bound it or an effect declares
            ``evaluation_mode="full"``, no horizon is reported, and the
            unobserved tail runs to the period's last spend date plus the
            longest lag the probe measured for a node whose reach it bounded,
            or plus the kernel's own trailing lags if those are longer
            (``l_max - 1`` under ``After``, ``l_max // 2`` under ``Overlap``,
            none under ``Before``).  A node whose reach the probe could not
            bound does not count.  One still moving at the last date only
            shows that the axis ended first.  One that reduces over ``date``
            moves dates that carryover does not reach: dividing spend by its
            date-mean moves every date that carries spend.  One that moves
            earlier dates through a ``Before`` or ``Overlap`` kernel, such as an
            effect whose term reads ``channel_contribution``, is left out as
            well, even though its forward lag is carryover: the probe keeps one
            flag for both kinds of backward move.  ``observed=False`` is then a
            lower bound on what the data cannot show, because such a node can
            carry the effect further.
            ``observed`` only ever marks the trailing side: a leading kernel's
            mass before the first fitted date has no date on the axis to mark.

            Its ``attrs``:

            - ``estimand`` and ``method``, as passed.
            - ``effective_horizon``: the longest carryover lag, in data periods
              (:attr:`~pymc_marketing.mmm.spend_reach.SpendReach.max_lag`).
              The kernel's own trailing lags for a plain adstock, ``l_max - 1``
              under ``ConvMode.After``, and longer where the probe measured a
              mediated path that outlives them.  Absent when the probe could
              not bound the reach, where there is no measured horizon;
              ``attrs.get("effective_horizon")`` then gives ``None``.
            - ``assumptions``: a JSON string (``json.loads`` it) recording the
              model settings the matrix depends on and ``"evaluation"``,
              ``"window"`` or ``"full_axis"``.  For ``estimand="allocation"``
              also ``"allocation_rule"``: ``"aumann_shapley_share"`` with
              ``adstock_first=True``, ``"separable_cohorts"`` with
              ``adstock_first=False``, where the counterfactual matrix is the
              allocation.  A string, like every attribute here, so the result
              can be written with ``to_netcdf``.
            - ``warnings``: notes on how to read the result, as a JSON string
              holding a list (``json.loads`` it), for the same reason.

        Raises
        ------
        NotImplementedError
            For ``method="closed_form"`` on a model outside the class it is
            exact for (see ``method``).  For ``estimand="allocation"`` under a
            log link, an adstock that is not ``ConvMode.After`` or a
            channel-dependent ``mu_effect``, and when the spend probe cannot
            verify that the effect of a change in spend dies out within the
            fitted dates, or cannot establish that each channel's column
            depends on that channel's spend alone.  The probe falls short on a
            transform that reduces over ``date`` or mixes channels, but also on
            carryover that outlasts the fitted dates and on a channel that
            spends only on the first or last date, which a plain adstock can
            have.  Also for ``estimand="allocation"`` when the probe finds that
            spend moves the response further than the adstock's kernel reaches
            (a saturation that carries spend over a window), and, with
            ``adstock_first=True``, for negative channel data and for a negative
            kernel weight, and for a custom adstock that is not homogeneous
            (doubling the spend does not double the kernel).
        ValueError
            For an unknown ``estimand`` or ``method``, for
            ``estimand="allocation"`` with a ``counterfactual_spend_factor``
            other than ``0`` or, with ``adstock_first=True`` or a custom
            adstock, an adstock parameter that is missing from the posterior.
            The same for ``method="closed_form"``, which also needs the
            saturation's parameters in the posterior.  And for everything
            :meth:`compute_incremental_contribution` raises on.

        Warns
        -----
        UserWarning
            If ``adstock.mode`` is not ``ConvMode.After``.  The entries remain
            correct, and dates before the spend period carry the kernel's
            leading mass, but "realized now vs later" does not describe them.

            If a date-indexed posterior variable that is not cut to windows
            meets a windowed ``date`` axis in a term the request reads on each
            window; see :meth:`compute_incremental_contribution`.

        Notes
        -----
        Nothing past ``l_max`` is modelled.  With ``l_max=13`` on weekly data the
        future value reported here is future-within-a-quarter, whatever the
        channel's real carryover; raising ``l_max`` to lengthen the tail buys a
        number driven by the adstock prior, not by the data.

        ``estimand="allocation"`` answers the column question: how much of the
        contribution on date :math:`t` does the spend of period :math:`s`
        account for?  With ``adstock_first=True`` one date's contribution is
        :math:`\beta\,g(z_t)` for the adstocked spend
        :math:`z_t = \sum_l w_l x_{t-l}`, and saturation mixes the cohorts into
        :math:`z_t`, so no cohort has a contribution of its own.  The
        Aumann-Shapley value, the continuous counterpart of the Shapley value
        (integrated gradients along the ray from zero spend to actual spend), is
        symmetric between cohorts and adds up.  It is one choice among several
        such splits -- the discrete Shapley value has the same properties and
        gives different numbers for a concave response -- and for this response
        it collapses to a share split,

        .. math::

            A[s, t] = \left(c_t - c_t^{0}\right)
            \frac{w_{t-s}\,x_s}{z_t},

        where :math:`c_t^{0}` is the contribution at zero spend.  Hence
        ``A.sum("spend_date")`` is ``channel_contribution`` (less its zero-spend
        value, which is nil for a saturation through the origin) on every date.
        With a linear response it equals the ``"counterfactual"`` matrix; with a
        concave one the counterfactual rows are smaller, which is the gap
        described above.  With ``adstock_first=False`` the response is already
        separable by cohort, the counterfactual matrix reconciles by column,
        and the allocation is that matrix; its columns too are
        ``channel_contribution`` less its zero-spend value.  The allocation
        covers the fitted
        dates only: attributing a date past the data would need spend that has
        not happened, so there is no ``observed=False`` tail.  Rows are the part
        of each period's effect the data can show, and the ``complete``
        coordinate on ``spend_date`` marks the ones that are the whole of it:
        ``False`` for the last periods, whose carryover runs past the last
        fitted date.  Reduce only ``complete`` rows to a current-vs-future
        reading.  The columns add up to the contribution only when every spend
        period is a row; a narrower ``start_date`` / ``end_date`` leaves out the
        other periods' shares.

        The matrix is dense in ``realization_date``, so that columns line up
        across rows and ``sel`` works directly.  Reductions need care on two
        counts.  With xarray's default ``skipna`` they count the unobserved cells
        as zero: ``A.sum("spend_date")`` is ``0`` on every date past the last
        fitted one instead of a gap, and
        ``A.resample(realization_date="MS").sum()`` gives a finite total for a
        month the data only partly shows.  Pass ``skipna=False`` to any reduction
        over the matrix to keep those cells ``NaN``.  And because ``observed`` is
        defined on both ``spend_date`` and ``realization_date``, a reduction or
        ``resample`` over either one drops it, so reduce it alongside if you
        need it, for example ``A.observed.all("spend_date")``.  Row sums are the
        one deliberate exception: ``A.sum("realization_date")`` with the default
        ``skipna`` adds up the observed part of each period's effect, which is
        what :meth:`compute_incremental_contribution` reports.  For a row with
        ``observed=False`` cells, that sum is a lower bound on the period's
        effect, not its total, under the conditions given in
        :meth:`compute_incremental_contribution`: ``ConvMode.After``, a reach
        the probe bounded (``effective_horizon`` in ``attrs``), and a response
        that more spend never lowers on a later date.  Pass
        ``skipna=False`` to get ``NaN`` for those rows instead.

        At ``frequency="original"`` the matrix's size is
        ``n_samples x n_dates x (n_dates + effective_horizon) x n_channels``;
        use ``num_samples`` or an aggregated frequency on long series.
        :meth:`split_incremental_contribution_current_future` works on each
        period's band instead and never builds this matrix.

        ``method="closed_form"`` applies when saturation runs before the
        adstock.  The model is then additively separable across spend dates:
        spend on date :math:`s` puts :math:`w_l V_s` on date :math:`s + l`,
        with :math:`w_l` the adstock's kernel and
        :math:`V_s = \beta g(x_s) - \beta g(f x_s)` the change in the saturated
        spend when the spend is scaled by the counterfactual factor :math:`f`.
        Both are read off the posterior, the second in one evaluation of the
        saturation for all dates, and the matrix is the pipeline's entry for
        entry.  The counterfactual and the allocation coincide on such a
        model, so either estimand can use it.  Its cost does not grow with the
        number of periods; the spend probe, which both methods run, does not
        depend on them either, so at coarse frequencies the two cost about the
        same.

        See Also
        --------
        split_incremental_contribution_current_future : The matrix reduced to
            realized vs future value.

        Examples
        --------
        .. code-block:: python

            A = mmm.incrementality.split_incremental_contribution_over_time(
                frequency="monthly", num_samples=500, random_state=0
            )
            # Reconciles with today's per-period incrementality, and like it is
            # a lower bound for the last periods (see Notes):
            A.sum("realization_date")
            # Increments landing on each date, NaN where the data cannot show
            # it.  With adstock_first=True (the default) this is not the
            # channel_contribution on that date: see the summary above.
            A.sum("spend_date", skipna=False)
        """
        if estimand not in ("counterfactual", "allocation"):
            raise ValueError(
                f"estimand must be 'counterfactual' or 'allocation', got {estimand!r}"
            )

        if method not in ("pipeline", "closed_form"):
            raise ValueError(
                f"method must be 'pipeline' or 'closed_form', got {method!r}"
            )

        # One route per combination, each refusing what it does not cover before
        # anything is evaluated.  The closed form takes both estimands, which
        # coincide on the models it accepts.
        if method == "closed_form":
            return _split_closed_form(
                self,
                frequency=frequency,
                start_date=start_date,
                end_date=end_date,
                estimand=estimand,
                method=method,
                num_samples=num_samples,
                random_state=random_state,
                counterfactual_spend_factor=counterfactual_spend_factor,
                central_tendency=central_tendency,
            )
        elif estimand == "allocation":
            return _split_allocation(
                self,
                frequency=frequency,
                start_date=start_date,
                end_date=end_date,
                method=method,
                num_samples=num_samples,
                random_state=random_state,
                counterfactual_spend_factor=counterfactual_spend_factor,
                central_tendency=central_tendency,
            )
        elif estimand == "counterfactual":
            return self._split_counterfactual(
                frequency=frequency,
                start_date=start_date,
                end_date=end_date,
                method=method,
                num_samples=num_samples,
                random_state=random_state,
                counterfactual_spend_factor=counterfactual_spend_factor,
                central_tendency=central_tendency,
            )
        else:  # pragma: no cover - estimand was validated above
            raise ValueError(f"An unknown estimand {estimand!r} reached the dispatch.")

    def _split_counterfactual(
        self,
        *,
        frequency: Frequency,
        start_date: str | pd.Timestamp | None,
        end_date: str | pd.Timestamp | None,
        method: str,
        num_samples: int | None,
        random_state: RandomState | Generator | None,
        counterfactual_spend_factor: float,
        central_tendency: CentralTendency,
    ) -> xr.DataArray:
        """Build the ``estimand="counterfactual"`` matrix with ``method="pipeline"``.

        The body of :meth:`split_incremental_contribution_over_time` for that
        combination; see there for the definition and the layout.  Each period
        is evaluated with its spend scaled, so none of the structural guards of
        the other routes apply: an adstock that is not ``ConvMode.After`` is
        only warned about.

        Parameters
        ----------
        frequency, start_date, end_date, num_samples, random_state
            As in :meth:`split_incremental_contribution_over_time`.
        counterfactual_spend_factor, central_tendency
            As in :meth:`split_incremental_contribution_over_time`.
        method : str
            Echoed into the result's attributes.

        Returns
        -------
        xr.DataArray
            As :meth:`split_incremental_contribution_over_time`.

        Raises
        ------
        ValueError
            If an input is out of range, or the date frequency cannot be inferred.
        NotImplementedError
            If the link has no reducer, a channel-dependent ``mu_effect`` has
            not opted in, or the posterior holds a spend path fixed.

        Warns
        -----
        UserWarning
            If ``adstock.mode`` is not ``ConvMode.After``.
        """
        mode = self.model.adstock.mode
        notes: list[str] = []

        if mode != ConvMode.After:
            message = (
                f"adstock.mode is {mode!s}, so spend moves dates before its own "
                "period.  The carryover matrix records those dates, but they are "
                "leading kernel mass, not value realized after the spend, and a "
                "current-vs-future reading of the matrix does not apply."
            )
            notes.append(message)
            warnings.warn(message, UserWarning, skip_file_prefixes=(_PKG_PREFIX,))

        increments = _compute_increments(
            self,
            scope="per_channel",
            frequency=frequency,
            start_date=start_date,
            end_date=end_date,
            include_carryover=True,
            num_samples=num_samples,
            random_state=random_state,
            counterfactual_spend_factor=counterfactual_spend_factor,
            central_tendency=central_tendency,
            readout=PeriodBand(),
        )

        matrix = _carryover_band_to_matrix(increments, frequency=frequency)

        return _finish_counterfactual_matrix(
            self,
            matrix,
            increments.reach,
            notes=notes,
            estimand="counterfactual",
            method=method,
            frequency=frequency,
            counterfactual_spend_factor=counterfactual_spend_factor,
        )

    def split_incremental_contribution_current_future(
        self,
        frequency: Frequency,
        start_date: str | pd.Timestamp | None = None,
        end_date: str | pd.Timestamp | None = None,
        horizon: int | None = None,
        method: Literal["pipeline", "closed_form"] = "pipeline",
        num_samples: int | None = None,
        random_state: RandomState | Generator | None = None,
        counterfactual_spend_factor: float = 0.0,
        central_tendency: CentralTendency = "median",
    ) -> xr.Dataset:
        r"""Split each period's incremental contribution into current and future.

        *Current* is what a period's spend produced on the dates of that same
        reporting period, *future* is the carryover that lands afterwards.  The
        two add up to :meth:`compute_incremental_contribution` wherever the
        carryover window is fully observed.  Elsewhere ``future`` is ``NaN``,
        while :meth:`compute_incremental_contribution` counts only the observed
        part, a lower bound on the period's effect when more spend never lowers
        the response on a later date.  The numbers are those of
        :meth:`split_incremental_contribution_over_time` reduced over
        ``realization_date``, but they are reduced one period's band at a time,
        so the dense matrix is never built.

        Parameters
        ----------
        frequency : {"original", "weekly", "monthly", "quarterly", "yearly", "all_time"}
            Reporting period.  At an aggregated frequency, *current* is the
            whole period, so spend late in a month that lands early the next
            month is future value.  This is a period-level cohort; computing at
            ``"original"`` and aggregating afterwards answers a different
            question.
        start_date, end_date : str or pd.Timestamp, optional
            Range of spend periods.  Defaults to the fitted data.
        horizon : int, optional
            Count lags ``0 .. horizon`` after each spend date as current, for a
            fixed near-term window instead of the same-period default.  ``0``
            equals the default.  A positive ``horizon`` needs
            ``frequency="original"``: at an aggregated frequency, "the period
            plus ``horizon`` data periods" would give spend early in a month a
            longer current window than spend late in it, which is neither
            definition of current.  Must lie in ``0 .. effective_horizon``.
        method : {"pipeline", "closed_form"}, default="pipeline"
            ``"pipeline"`` evaluates the model once per spend period and is
            exact for every supported model.  ``"closed_form"`` computes the
            same split, ``NaN`` for ``NaN``, from the adstock kernel and the
            saturated spend, with no evaluation per period and no matrix; see
            the Notes.  It raises on the models listed under ``method`` in
            :meth:`split_incremental_contribution_over_time`, except the last:
            the split has no estimand, so a ``counterfactual_spend_factor``
            other than ``0`` works here.
        num_samples : int or None, optional
            Number of posterior samples to use; all of them when None.
            Rounded up to a multiple of the number of chains; see
            :meth:`compute_incremental_contribution`.
        random_state : RandomState or Generator or None, optional
            Seed for the subsample.
        counterfactual_spend_factor : float, default=0.0
            As in :meth:`compute_incremental_contribution`.
        central_tendency : {"median", "mean"}, default="median"
            As in :meth:`compute_incremental_contribution`.

        Returns
        -------
        xr.Dataset
            Variables ``current``, ``future`` and ``future_share`` (future over
            current plus future), each ``(chain, draw, spend_date, channel,
            *custom_dims)`` without ``spend_date`` for ``"all_time"``.  A boolean
            ``complete`` coordinate on ``spend_date`` marks periods whose
            carryover is fully observed.  Neither sum skips the unobserved
            carryover past the last fitted date: ``future`` is ``NaN`` whenever
            ``complete`` is ``False``, and so is ``current`` when some of the
            unobserved carryover falls inside its own window (a positive
            ``horizon`` near the end of the data, or a last period the data ends
            partway through).  ``future_share`` is ``NaN`` there too, and also
            wherever current plus future is zero, as for a channel with no spend
            in the period; ``complete`` tells the two apart.  Attributes are
            those of :meth:`split_incremental_contribution_over_time`, plus
            ``horizon``.

        Raises
        ------
        TypeError
            If ``horizon`` is not an integer.
        ValueError
            If ``adstock.mode`` is not ``ConvMode.After``: spend then moves dates
            before its period, which neither *current* nor *future* describes.
            If the reach probe forced full-axis evaluation: there is then no
            measured horizon for *future* to be a share of.  If ``horizon`` is
            negative, positive at an aggregated frequency, or past
            ``effective_horizon``, or if ``method`` is unknown.  All of these
            are raised before any period is evaluated.
        NotImplementedError
            For ``method="closed_form"`` on a model outside the class it is
            exact for, or when the spend probe finds that spend moves the
            response further than the kernel reaches.

        Notes
        -----
        The shares are shares of *modelled* value within the truncated kernel.
        Nothing past ``l_max`` is attributed, so with ``l_max=13`` on weekly data
        "future" means future within a quarter.

        At an aggregated frequency ``future_share`` is not a property of the
        channel.  It depends on when the spend fell within the period: the same
        channel and model give a month whose spend is front-loaded a smaller
        future share than one whose spend comes in the last week, exactly as the
        adstock weights predict.  To combine periods, divide the sums over
        ``spend_date`` rather than averaging the shares:
        ``split["future"].sum("spend_date")`` over
        ``(split["current"] + split["future"]).sum("spend_date")``.  With the
        default ``skipna`` both sums run over the complete periods only, because
        ``future`` is ``NaN`` on the others.

        ``current + future`` is each period's incremental contribution, so the
        caveat of :meth:`split_incremental_contribution_over_time` applies:
        summed across periods it falls short of ``channel_contribution`` when
        saturation follows adstock.

        With the default dates, ``frequency="all_time"`` always reports
        ``future`` as ``NaN``: the single period contains the last fitted date,
        whose carryover the data cannot show.  Pass an ``end_date`` at least
        ``effective_horizon`` periods before the last fitted date to get a
        complete all-time split.

        With ``method="closed_form"``, spend on date :math:`s` puts
        :math:`V_s W\,C(m)` into current and the rest of :math:`V_s W` into
        future.  :math:`V_s` is the change in the saturated spend,
        :math:`W` the kernel's total weight and :math:`C(m)` the share of the
        kernel within the :math:`m` lags that count, as
        :meth:`~pymc_marketing.mmm.components.adstock.AdstockTransformation.cumulative_weights`
        returns it.  At ``frequency="original"`` :math:`m` is ``horizon`` for
        every date; at an aggregated frequency it is the number of data periods
        left in the reporting period.  A period's value is the sum over its
        dates.

        See Also
        --------
        split_incremental_contribution_over_time : The per-date increments this
            reduces.

        Examples
        --------
        .. code-block:: python

            split = mmm.incrementality.split_incremental_contribution_current_future(
                frequency="monthly", num_samples=500, random_state=0
            )
            # Share of each month's value that lands after the month, on the
            # months whose carryover the data fully shows:
            split["future_share"].where(split["complete"])
        """
        if method not in ("pipeline", "closed_form"):
            raise ValueError(
                f"method must be 'pipeline' or 'closed_form', got {method!r}"
            )

        mode = self.model.adstock.mode
        if mode != ConvMode.After:
            raise ValueError(
                "split_incremental_contribution_current_future needs "
                f"adstock.mode=ConvMode.After, got {mode!s}.  Under a leading "
                "kernel spend moves dates before its own period, which is "
                "neither current nor future value.  Use "
                "split_incremental_contribution_over_time to inspect where the "
                "effect lands."
            )

        lags = _validate_horizon(horizon, frequency)

        if method == "closed_form":
            _refuse_unsupported_closed_form(self)

            return _current_future_closed_form(
                self,
                frequency=frequency,
                start_date=start_date,
                end_date=end_date,
                lags=lags,
                num_samples=num_samples,
                random_state=random_state,
                counterfactual_spend_factor=counterfactual_spend_factor,
                central_tendency=central_tendency,
            )

        increments = _compute_increments(
            self,
            scope="per_channel",
            frequency=frequency,
            start_date=start_date,
            end_date=end_date,
            include_carryover=True,
            num_samples=num_samples,
            random_state=random_state,
            counterfactual_spend_factor=counterfactual_spend_factor,
            central_tendency=central_tendency,
            readout=PeriodCurrentFuture(lags),
            # Checked as soon as the probe has measured the reach, before the
            # periods themselves are evaluated.
            validate_reach=partial(_check_reach_supports_split, lags=lags),
        )

        windows = increments.windows.windows
        current, future, complete = zip(*increments.periods, strict=True)

        result = _stack_current_future(
            current,
            future,
            complete,
            spend_dates=pd.DatetimeIndex([window.end for window in windows]),
            period_starts=pd.DatetimeIndex([window.start for window in windows]),
            frequency=frequency,
            custom_dims=list(self.model.dims),
        )

        notes: list[str] = []
        if not all(complete):
            notes.append(INCOMPLETE_SPLIT_NOTE)

        result.attrs = _carryover_attrs(
            self,
            increments.reach,
            estimand="counterfactual",
            method="pipeline",
            frequency=frequency,
            counterfactual_spend_factor=counterfactual_spend_factor,
            notes=notes,
        )
        result.attrs["horizon"] = lags

        return result

    @cached_property
    def _data_fingerprint(self) -> tuple | None:
        """Content fingerprint of :attr:`idata`'s ``constant_data``, computed once.

        ``idata`` is fixed for the life of an ``Incrementality`` object.
        Hashing every variable on every request would only repeat the same work.
        """
        return constant_data_fingerprint(self.idata)

    def _increment(
        self,
        *,
        scope: Estimand,
        paths: PathEffect,
        frequency: Frequency,
        start_date: str | pd.Timestamp | None,
        end_date: str | pd.Timestamp | None,
        include_carryover: bool,
        num_samples: int | None,
        random_state: RandomState | Generator | None,
        counterfactual_spend_factor: float,
        central_tendency: CentralTendency,
        induced_spend: tuple[str, ...] = (),
    ) -> tuple[xr.DataArray, PeriodResults[xr.DataArray]]:
        """Compute one path of an increment, unlabelled, with what its label needs.

        The public methods compute on this and attach their own label as their
        last step, so a ratio is never labelled as the increment it was built
        from.

        Parameters
        ----------
        scope : {"per_channel", "joint"}
            Whether channels are moved one at a time or together.
        paths : {"total", "direct", "mediated"}
            The path to reduce.
        frequency, start_date, end_date, include_carryover, num_samples
            As in :meth:`compute_incremental_contribution`.
        random_state, counterfactual_spend_factor, central_tendency
            As in :meth:`compute_incremental_contribution`.
        induced_spend : tuple of str, default ()
            Spend mediators whose movement is read in the same evaluation, for
            the denominator of a ratio.

        Returns
        -------
        tuple
            The increment with dims ``(chain, draw, date, *out_dims)``, without
            ``date`` for ``"all_time"`` and without attributes, and the results
            of the evaluation it came from.

        Raises
        ------
        ValueError
            If *paths* names no path, or as in :meth:`_compute_results`.
        NotImplementedError
            As in :meth:`_compute_results`.
        """
        _validate_paths(paths)
        results = _compute_results(
            self,
            scope=scope,
            frequency=frequency,
            start_date=start_date,
            end_date=end_date,
            include_carryover=include_carryover,
            num_samples=num_samples,
            random_state=random_state,
            counterfactual_spend_factor=counterfactual_spend_factor,
            central_tendency=central_tendency,
            readout=PeriodTotal(),
            reads=PathReads(
                wanted=(paths,),
                mediators=induced_spend,
                induced_into="ratio" if induced_spend else None,
            ),
        )
        increment = _stack_period_arrays(results.responses[paths], frequency)
        return increment, results

    def contribution_over_spend(
        self,
        frequency: Frequency,
        start_date: str | pd.Timestamp | None = None,
        end_date: str | pd.Timestamp | None = None,
        include_carryover: bool = True,
        num_samples: int | None = None,
        random_state: RandomState | Generator | None = None,
        central_tendency: CentralTendency = "median",
        *,
        paths: PathEffect = "total",
        induced_spend: Sequence[str] | None = None,
    ) -> xr.DataArray:
        """Compute incremental contribution per unit of spend.

        Wraps :meth:`compute_incremental_contribution` (with
        ``counterfactual_spend_factor=0``) and divides by total spend.
        The interpretation depends on the model's target variable --
        e.g. **ROAS** when the target is revenue, **customers per dollar**
        when the target is acquisitions.

        Parameters
        ----------
        frequency : {"original", "weekly", "monthly", "quarterly", "yearly", "all_time"}
            Time aggregation frequency.
        start_date, end_date : str or pd.Timestamp, optional
            Date range for computation.
        include_carryover : bool, default=True
            Include adstock carryover effects.
        num_samples : int or None, optional
            Number of posterior samples to use. If None, all samples are used.
            Rounded up to a multiple of the number of chains; see
            :meth:`compute_incremental_contribution`.
        random_state : RandomState or Generator or None, optional
            Random state for reproducible subsampling.
        central_tendency : {"median", "mean"}, default="median"
            Central tendency of the counterfactual predictions.  Only
            meaningful for non-linear links; see
            :meth:`compute_incremental_contribution`.
        paths : {"total", "direct", "mediated"}, default="total"
            Which paths from spend to the response the numerator follows, as in
            :meth:`compute_incremental_contribution`.  The denominator is the
            channel's spend for every path.
        induced_spend : sequence of str, optional
            Names of declared mediators with ``is_spend=True``.  Their movement
            under the counterfactual is added to the denominator, so the ratio
            is the return per unit of all the spend the channel accounts for:
            its own, and the spend it induces downstream.  It is computed in
            the same evaluation and on the same draws as the numerator.

            Only with ``paths="total"``.  Each named mediator has to feed a
            term of the linear predictor, be declared in the same units as the
            others and have the model's own dimensions; see
            :attr:`mediators` for what a model declares.  Two things cannot be
            checked and are the caller's claim: that the named mediators are
            disjoint pots of money, and that they are in the currency of
            channel spend.

        Returns
        -------
        xr.DataArray
            Contribution per unit spend with dimensions
            ``(chain, draw, date, channel, *custom_dims)``.
            Zero spend results in NaN for that channel/period.  The result
            carries its
            :class:`~pymc_marketing.mmm.estimand_label.EstimandLabel`.

            With ``induced_spend``, a draw whose denominator is not positive
            is NaN, with a warning, and the result has a boolean ``complete``
            coordinate that is false for the periods whose carryover runs past
            the dates the period sums; see :meth:`compute_incremental_mediator`.

        Raises
        ------
        ValueError
            If ``frequency`` is invalid, the requested dates fall outside the
            fitted data range, or ``central_tendency`` is not ``"median"`` or
            ``"mean"``; or, at compute time, if a ``mu_effect``'s declared
            reach is narrower than what was measured, or a post-fit mutation
            of an auxiliary input (e.g.
            ``MMM.sample_posterior_predictive(..., clone_model=False)``) is
            detected; or if the model produces non-finite predictions.  See
            :mod:`~pymc_marketing.mmm.spend_reach` for the full story on each.
        NotImplementedError
            If the model's link function has no :class:`~pymc_marketing.mmm.incrementality.reducers.IncrementalReducer`,
            if a channel-dependent ``mu_effect`` has not opted in via
            :meth:`~pymc_marketing.mmm.additive_effect.MuEffect.incrementality_spec`,
            if a path from spend to the linear predictor passes through a
            variable the posterior holds fixed, or if the accounted nodes do
            not reproduce the full move in the linear predictor.

        Warns
        -----
        UserWarning
            If a spend counterfactual's reach could not be measured (no
            interior date could be probed), the evaluation falls back to the
            full date axis, which is correct but slower than a window, and
            the completeness check above is skipped for lack of anything to
            compare.  See
            :meth:`~pymc_marketing.mmm.spend_reach.SpendProbe.measure`.

        Examples
        --------
        >>> roas = mmm.incrementality.contribution_over_spend(
        ...     frequency="quarterly",
        ...     start_date="2024-01-01",
        ...     end_date="2024-12-31",
        ... )
        """
        ratio, results = self._contribution_over_spend(
            paths=paths,
            frequency=frequency,
            start_date=start_date,
            end_date=end_date,
            include_carryover=include_carryover,
            num_samples=num_samples,
            random_state=random_state,
            central_tendency=central_tendency,
            induced_spend=induced_spend,
        )
        return _label(
            results,
            quantity="contribution_over_spend",
            scope="per_channel",
            frequency=frequency,
            counterfactual_spend_factor=0.0,
            include_carryover=include_carryover,
            central_tendency=central_tendency,
            paths=paths,
            induced=results.mediators,
        ).attach(ratio)

    def _contribution_over_spend(
        self,
        *,
        paths: PathEffect,
        frequency: Frequency,
        start_date: str | pd.Timestamp | None,
        end_date: str | pd.Timestamp | None,
        include_carryover: bool,
        num_samples: int | None,
        random_state: RandomState | Generator | None,
        central_tendency: CentralTendency,
        induced_spend: Sequence[str] | None = None,
    ) -> tuple[xr.DataArray, PeriodResults[xr.DataArray]]:
        """Compute contribution over spend, unlabelled, with what its label needs.

        Shared by :meth:`contribution_over_spend` and its reciprocal, which
        each attach their own label.

        Parameters
        ----------
        paths, frequency, start_date, end_date, include_carryover
            As in :meth:`contribution_over_spend`.
        num_samples, random_state, central_tendency, induced_spend
            As in :meth:`contribution_over_spend`.

        Returns
        -------
        tuple
            The ratio, without attributes, and the results of the evaluation
            its numerator came from.
        """
        incremental, results = self._increment(
            scope="per_channel",
            paths=paths,
            frequency=frequency,
            start_date=start_date,
            end_date=end_date,
            include_carryover=include_carryover,
            num_samples=num_samples,
            random_state=random_state,
            counterfactual_spend_factor=0.0,
            central_tendency=central_tendency,
            induced_spend=_induced_names(induced_spend, paths),
        )

        spend = _aggregate_spend(self, frequency, start_date, end_date)
        if results.mediators:
            # Marked before the division.  A period that holds no fitted date
            # has no spend to divide by, and leaves the ratio with its mark.
            marked = _mark_complete(incremental, results.complete, frequency)
            return (
                marked / _spend_with_induced(spend, results, frequency),
                results,
            )
        spend_safe = xr.where(spend == 0, np.nan, spend)

        return incremental / spend_safe, results

    def spend_over_contribution(
        self,
        frequency: Frequency,
        start_date: str | pd.Timestamp | None = None,
        end_date: str | pd.Timestamp | None = None,
        include_carryover: bool = True,
        num_samples: int | None = None,
        random_state: RandomState | Generator | None = None,
        central_tendency: CentralTendency = "median",
        *,
        paths: PathEffect = "total",
        induced_spend: Sequence[str] | None = None,
    ) -> xr.DataArray:
        """Compute spend per unit of incremental contribution.

        Reciprocal of :meth:`contribution_over_spend`.  The interpretation
        depends on the model's target variable -- e.g. **CAC** (Customer
        Acquisition Cost) when the target is customer count.

        Parameters
        ----------
        frequency : {"original", "weekly", "monthly", "quarterly", "yearly", "all_time"}
            Time aggregation frequency.
        start_date, end_date : str or pd.Timestamp, optional
            Date range for computation.
        include_carryover : bool, default=True
            Include adstock carryover effects.
        num_samples : int or None, optional
            Number of posterior samples to use. If None, all samples are used.
            Rounded up to a multiple of the number of chains; see
            :meth:`compute_incremental_contribution`.
        random_state : RandomState or Generator or None, optional
            Random state for reproducible subsampling.
        central_tendency : {"median", "mean"}, default="median"
            Central tendency of the counterfactual predictions.  Only
            meaningful for non-linear links; see
            :meth:`compute_incremental_contribution`.
        paths : {"total", "direct"}, default="total"
            Which paths the contribution follows, as in
            :meth:`compute_incremental_contribution`.  ``"mediated"`` is
            refused: the mediated part of an increment can be zero, and for a
            model without a mediator it always is, so its reciprocal is not a
            cost.
        induced_spend : sequence of str, optional
            Spend mediators whose induced movement is added to the spend, as in
            :meth:`contribution_over_spend`.

        Returns
        -------
        xr.DataArray
            Spend per unit contribution with dimensions
            ``(chain, draw, date, channel, *custom_dims)``.
            Zero contribution results in Inf; zero spend results in NaN.  The
            result carries its
            :class:`~pymc_marketing.mmm.estimand_label.EstimandLabel`.

        Raises
        ------
        ValueError, NotImplementedError
            If ``paths="mediated"``; otherwise delegates to
            :meth:`contribution_over_spend`, see there for the full list.

        Warns
        -----
        UserWarning
            Delegates to :meth:`contribution_over_spend`; see there for the
            full-axis fallback warning.

        Examples
        --------
        >>> cac = mmm.incrementality.spend_over_contribution(
        ...     frequency="monthly",
        ... )
        """
        _validate_paths(paths)
        if paths == "mediated":
            raise ValueError(
                "spend_over_contribution does not take paths='mediated': the "
                "mediated part of an increment can be zero, and for a model "
                "without a mediator it always is, so spend over it is not a "
                "cost.  Use contribution_over_spend(paths='mediated')."
            )
        ratio, results = self._contribution_over_spend(
            paths=paths,
            frequency=frequency,
            start_date=start_date,
            end_date=end_date,
            include_carryover=include_carryover,
            num_samples=num_samples,
            random_state=random_state,
            central_tendency=central_tendency,
            induced_spend=induced_spend,
        )

        return _label(
            results,
            quantity="spend_over_contribution",
            scope="per_channel",
            frequency=frequency,
            counterfactual_spend_factor=0.0,
            include_carryover=include_carryover,
            central_tendency=central_tendency,
            paths=paths,
            induced=results.mediators,
        ).attach(1.0 / ratio)

    def marginal_contribution_over_spend(
        self,
        frequency: Frequency,
        start_date: str | pd.Timestamp | None = None,
        end_date: str | pd.Timestamp | None = None,
        include_carryover: bool = True,
        num_samples: int | None = None,
        random_state: RandomState | Generator | None = None,
        spend_increase_pct: float = 0.01,
        central_tendency: CentralTendency = "median",
        *,
        paths: PathEffect = "total",
        induced_spend: Sequence[str] | None = None,
    ) -> xr.DataArray:
        """Compute marginal contribution per additional unit of spend.

        Unlike :meth:`contribution_over_spend` which measures **total**
        efficiency (zero-out counterfactual), this method measures the
        **marginal** efficiency at the current spend level -- i.e. the slope
        of the response curve at the current operating point.  This captures
        diminishing returns: a heavily invested channel may have a low
        marginal efficiency even if its total efficiency is high.  See the
        :mod:`module docstring <pymc_marketing.mmm.incrementality>` for the
        marginal incrementality formula.

        Parameters
        ----------
        frequency : {"original", "weekly", "monthly", "quarterly", "yearly", "all_time"}
            Time aggregation frequency.
        start_date, end_date : str or pd.Timestamp, optional
            Date range for computation.
        include_carryover : bool, default=True
            Include adstock carryover effects.
        num_samples : int or None, optional
            Number of posterior samples to use. If None, all samples are used.
            Rounded up to a multiple of the number of chains; see
            :meth:`compute_incremental_contribution`.
        random_state : RandomState or Generator or None, optional
            Random state for reproducible subsampling.
        spend_increase_pct : float, default=0.01
            Fractional spend increase for the perturbation (default 1 %).
            Must be > 0.  Smaller values give a closer approximation to the
            true derivative but may suffer from numerical noise.
        central_tendency : {"median", "mean"}, default="median"
            Central tendency of the counterfactual predictions.  Only
            meaningful for non-linear links; see
            :meth:`compute_incremental_contribution`.
        paths : {"total", "direct", "mediated"}, default="total"
            Which paths from spend to the response the numerator follows, as in
            :meth:`compute_incremental_contribution`.
        induced_spend : sequence of str, optional
            Spend mediators whose induced movement is added to the incremental
            spend, as in :meth:`contribution_over_spend`.

        Returns
        -------
        xr.DataArray
            Marginal contribution per unit spend with dimensions
            ``(chain, draw, date, channel, *custom_dims)``.
            Zero spend results in NaN for that channel/period.  The result
            carries its
            :class:`~pymc_marketing.mmm.estimand_label.EstimandLabel`.

        Raises
        ------
        ValueError
            If ``spend_increase_pct <= 0``, or is too small to change spend in
            floating point; or, at compute time, the same
            declaration-reconciliation and mutation-guard ``ValueError``
            cases documented on :meth:`compute_incremental_contribution`.
        NotImplementedError
            If the model's link function has no :class:`~pymc_marketing.mmm.incrementality.reducers.IncrementalReducer`,
            a channel-dependent ``mu_effect`` has not opted in, the posterior
            holds a spend path fixed, or the accounted nodes do not reproduce
            the full move in the linear predictor; see
            :meth:`compute_incremental_contribution`.

        Warns
        -----
        UserWarning
            If a spend counterfactual's reach could not be measured, the
            evaluation falls back to the full date axis and the completeness
            check is skipped; see
            :meth:`~pymc_marketing.mmm.spend_reach.SpendProbe.measure`.

        Examples
        --------
        >>> mroas = mmm.incrementality.marginal_contribution_over_spend(
        ...     frequency="quarterly",
        ...     start_date="2024-01-01",
        ...     end_date="2024-12-31",
        ... )
        """
        if spend_increase_pct <= 0:
            raise ValueError(
                f"spend_increase_pct must be > 0, got {spend_increase_pct}"
            )

        factor = 1.0 + spend_increase_pct
        # The scenarios are built in the dtype of the channel data, so that is
        # where the increase has to survive (as a float, should it be integer).
        spend_dtype = np.result_type(
            self.model.model[Var.CHANNEL_DATA].dtype, np.float32
        )
        if spend_dtype.type(factor) == 1.0:
            raise ValueError(
                f"spend_increase_pct={spend_increase_pct} is too small to change "
                "spend: 1.0 + spend_increase_pct equals 1.0 in the "
                f"{spend_dtype} of the channel data."
            )

        marginal_contribution, results = self._increment(
            scope="per_channel",
            paths=paths,
            frequency=frequency,
            start_date=start_date,
            end_date=end_date,
            include_carryover=include_carryover,
            num_samples=num_samples,
            random_state=random_state,
            counterfactual_spend_factor=factor,
            central_tendency=central_tendency,
            induced_spend=_induced_names(induced_spend, paths),
        )

        spend = _aggregate_spend(self, frequency, start_date, end_date)

        # Denominator is the *incremental* spend: pct * total_spend
        incremental_spend = spend_increase_pct * spend
        if results.mediators:
            ratio = _mark_complete(
                marginal_contribution, results.complete, frequency
            ) / _spend_with_induced(incremental_spend, results, frequency)
        else:
            incremental_spend_safe = xr.where(
                incremental_spend == 0, np.nan, incremental_spend
            )
            ratio = marginal_contribution / incremental_spend_safe

        return _label(
            results,
            quantity="marginal_contribution_over_spend",
            scope="per_channel",
            frequency=frequency,
            counterfactual_spend_factor=factor,
            include_carryover=include_carryover,
            central_tendency=central_tendency,
            paths=paths,
            induced=results.mediators,
        ).attach(ratio)
