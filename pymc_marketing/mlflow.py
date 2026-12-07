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
"""MLflow logging utilities for PyMC models.

This module provides utilities to log various aspects of PyMC models to MLflow
which is then extended to PyMC-Marketing models.

Autologging is supported for PyMC models and PyMC-Marketing models. This including
logging of sampler diagnostics, model information, data used in the model, and
DataTree objects.

The autologging can be enabled by calling the `autolog` function. The following functions
are patched:

- `pymc.sample`:

    - :func:`log_versions`: Log the versions of PyMC-Marketing, PyMC, ArviZ, xarray and the idata backends to MLflow.
    - :func:`log_model_derived_info`: Log types of parameters, coords, model graph, etc.
    - :func:`log_sample_diagnostics`: Log information derived from the DataTree object.
    - :func:`log_arviz_summary`: Log table of summary statistics about estimated parameters
    - :func:`log_metadata`: Log the metadata of the data used in the model.
    - :func:`log_error`: Log the traceback and exception if an error occurs during sampling.
    - Stamp the active MLflow run id on ``idata.attrs["mlflow_run_id"]``.

- `pymc.find_MAP`:

    - :func:`log_model_derived_info`: Log types of parameters, coords, model graph, etc.

- `MMM.fit`:

    - All parameters, metrics, and artifacts from `pymc.sample`
    - :func:`log_mmm_configuration`: Log the configuration of the MMM model.
    - Stamp the active MLflow run id on ``idata.attrs["mlflow_run_id"]``.
    - :func:`log_inference_data`: Log the DataTree as ``idata.nc`` or, with
      ``autolog(idata_format="zarr")``, as ``idata.zarr``.

- `CLVModel.fit`:

    - Information dependent on fit method used (MCMC or MAP)
    - Model type and fit method
    - Stamp the active MLflow run id on ``idata.attrs["mlflow_run_id"]``.
    - :func:`log_inference_data`: Log the DataTree as ``idata.nc`` or, with
      ``autolog(idata_format="zarr")``, as ``idata.zarr``.

- `BassModel.fit`:

    - All parameters, metrics, and artifacts from `pymc.sample`
    - :func:`log_bass_configuration`: Log the configuration of the Bass model.
    - Stamp the active MLflow run id on ``idata.attrs["mlflow_run_id"]``.
    - :func:`log_inference_data`: Log the DataTree as ``idata.nc`` or, with
      ``autolog(idata_format="zarr")``, as ``idata.zarr``.

Live tracking during sampling
-----------------------------
Metrics can be written while the sampler runs rather than only afterwards.

- :func:`create_log_callback` is passed to ``pm.sample(callback=...)`` and is
  invoked once per draw, for the "pymc" sampler only. It can log parameter
  values as well as stats. Every metric is a write to the tracking store, so
  ``take_every`` (default 100 draws) is what bounds the cost.

- :func:`create_nutpie_log_callback` is passed to
  ``nutpie.sample(progress_callback=...)``. nutpie reports progress
  periodically, per chain, from a background thread of its own, so it logs
  stats only (no parameter values) and at a coarser resolution. The
  callback slot already exists for nutpie's progress bar, so sampling
  throughput is unaffected, though a slow callback can delay the return of
  ``nutpie.sample``, which waits for the in-flight and final callbacks.
  ``pm.sample`` cannot forward it. See
  https://github.com/pymc-devs/pymc/issues/8292.

Both log the cumulative ``divergences`` counter rather than the per-draw
``diverging`` indicator, which makes bursts visible at ``take_every=100``.

Examples
--------
Autologging for a PyMC model:

.. code-block:: python

    import mlflow

    import pymc as pm

    import pymc_marketing.mlflow

    pymc_marketing.mlflow.autolog()

    # Usual PyMC model code
    with pm.Model() as model:
        mu = pm.Normal("mu", mu=0, sigma=1)
        obs = pm.Normal("obs", mu=mu, sigma=1, observed=[1, 2, 3])

    # Incorporate into MLflow workflow
    mlflow.set_experiment("PyMC Experiment")

    with mlflow.start_run():
        idata = pm.sample(model=model)

Autologging for a PyMC-Marketing MMM:

.. code-block:: python

    import pandas as pd

    import mlflow

    from pymc_marketing.mmm import (
        GeometricAdstock,
        LogisticSaturation,
        MMM,
    )
    from pymc_marketing.paths import data_dir
    import pymc_marketing.mlflow

    pymc_marketing.mlflow.autolog(log_mmm=True)
    # autolog(log_mmm=True, idata_format="zarr") logs idata.zarr instead of idata.nc

    # Usual PyMC-Marketing model code

    file_path = data_dir / "mmm_example.csv"
    data = pd.read_csv(file_path, parse_dates=["date_week"])

    X = data.drop("y", axis=1)
    y = data["y"]

    mmm = MMM(
        adstock=GeometricAdstock(l_max=8),
        saturation=LogisticSaturation(),
        date_column="date_week",
        channel_columns=["x1", "x2"],
        control_columns=[
            "event_1",
            "event_2",
            "t",
        ],
        yearly_seasonality=2,
    )

    # Incorporate into MLflow workflow

    mlflow.set_experiment("MMM Experiment")

    with mlflow.start_run():
        idata = mmm.fit(X, y)

        # Additional specific logging
        fig, _ = mmm.plot.contributions_over_time(var=["channel_contribution"])
        mlflow.log_figure(fig, "components.png")

Autologging for a PyMC-Marketing CLV model:

.. code-block:: python

    import pandas as pd

    import mlflow

    from pymc_marketing.clv import BetaGeoModel
    from pymc_marketing.paths import data_dir

    import pymc_marketing.mlflow

    pymc_marketing.mlflow.autolog(log_clv=True)

    mlflow.set_experiment("CLV Experiment")

    file_path = data_dir / "clv_quickstart.csv"
    data = pd.read_csv(file_path)
    data["customer_id"] = data.index

    model = BetaGeoModel()

    with mlflow.start_run():
        model.fit(data=data)

Autologging for a PyMC-Marketing Bass model:

.. code-block:: python

    import numpy as np

    import mlflow

    from pymc_extras.prior import Prior

    from pymc_marketing.bass import BassModel

    import pymc_marketing.mlflow

    pymc_marketing.mlflow.autolog(log_bass=True)

    mlflow.set_experiment("Bass Experiment")

    adoption = np.array([10, 25, 50, 80, 100, 90, 60, 35, 20, 10])

    # Positive prior on the market size m keeps the Poisson rate valid
    model_config = {
        "m": Prior("Normal", mu=500, sigma=100),
    }

    model = BassModel(model_config=model_config)

    with mlflow.start_run():
        idata = model.fit(data=adoption)

"""

import datetime
import hashlib
import inspect
import json
import logging
import os
import tempfile
import threading
import time
import traceback
import warnings
import weakref
from collections.abc import Callable, Mapping, Sequence
from functools import wraps
from importlib import metadata
from pathlib import Path
from typing import Any, Literal
from urllib.parse import urlparse

import arviz as az
import numpy as np
import numpy.typing as npt
import pandas as pd
import pymc as pm
import pytensor.scalar as ps
import xarray as xr
from pymc.model.core import Model

try:
    import mlflow
except ImportError:  # pragma: no cover
    msg = "This module requires mlflow. Install using `pip install mlflow`"
    raise ImportError(msg)

from mlflow.data.dataset import Dataset
from mlflow.data.dataset_source import DatasetSource
from mlflow.entities import Metric
from mlflow.types.schema import Schema, TensorSpec
from mlflow.utils.autologging_utils import (
    autologging_integration,
    autologging_is_disabled,
)
from packaging import version

from pymc_marketing.bass import BassModel
from pymc_marketing.clv.models.basic import CLVModel
from pymc_marketing.data.idata.io import (
    IdataFormat,
    check_zarr_writer,
    remove_idata,
    save_idata,
)
from pymc_marketing.mmm import MMM
from pymc_marketing.mmm.evaluation import compute_summary_metrics
from pymc_marketing.names.mmm import Attr
from pymc_marketing.version import __version__

logger = logging.getLogger(__name__)

# MLflow 3.0.0+ deprecated artifact_path in favor of name
_MLFLOW_SUPPORTS_NAME_PARAM = version.parse(mlflow.__version__) >= version.parse(
    "3.0.0"
)

# Before MLflow 3.18.0, downloads through a proxied artifact server skip a file named like
# its directory (mlflow/mlflow#27189), such as the Zarr chunk ``c/0/0``.
_MLFLOW_PROXY_DROPS_ZARR_CHUNKS = version.parse(mlflow.__version__) < version.parse(
    "3.18.0"
)
_PROXIED_ARTIFACT_SCHEMES = frozenset({"mlflow-artifacts", "http", "https"})

FLAVOR_NAME = "pymc"

# Wrappers installed by autolog, so a later call can strip them and leave other wrappers alone.
_AUTOLOG_WRAPPERS: weakref.WeakSet[Callable] = weakref.WeakSet()


def _exclude_tuning(func):
    def callback(trace, draw):
        if draw.tuning:
            return

        return func(trace, draw)

    return callback


def _recorded_point(trace, draw) -> Mapping[str, Any]:
    """Return the values PyMC recorded for ``draw``.

    PyMC records each draw in ``trace`` before calling the callback, and the
    default ``NDArray`` trace stores the free variables on their constrained
    scale (``sigma``), next to the sampler's value variables (``sigma_log__``)
    and the deterministics. ``draw.point`` holds only the value variables.

    Traces that do not expose recorded draws, such as ``ZarrChain``, raise
    ``NotImplementedError``; those fall back to ``draw.point``, so no zarr
    read happens here.
    """
    try:
        return trace.point(len(trace) - 1)
    except NotImplementedError:
        return draw.point


def create_log_callback(
    stats: list[str] | None = None,
    parameters: list[str] | None = None,
    exclude_tuning: bool = True,
    take_every: int = 100,
    rebase_steps: bool = False,
) -> Callable[[Any, Any], None]:
    """Create callback function to log sample stats and parameter values to MLflow during sampling.

    This callback only works for the "pymc" sampler.

    Parameters
    ----------
    stats : list of str, optional
        List of sample statistics to log from the Draw. Prefer the
        cumulative ``divergences`` over the per-draw ``diverging`` indicator:
        a counter makes divergence bursts visible as changes in slope,
        whereas a ``0/1`` that is only sampled every ``take_every`` draws
        usually misses the rare events it exists to catch.
    parameters : list of str, optional
        Names of variables to log from the draw PyMC has just recorded. A
        model-level name such as ``sigma`` is logged on its constrained scale,
        a value variable name such as ``sigma_log__`` on the sampler's
        unconstrained scale. Deterministics can be logged too. Each value must
        be a scalar, since ``mlflow.log_metrics`` only accepts scalars.
    exclude_tuning : bool, optional
        Whether to exclude tuning steps from logging. Defaults to True.
    take_every : int, optional
        Specifies the interval at which to log values, counted on the logged
        step. Defaults to 100. Each logged metric is a write to the tracking
        store, so the number of writes is bounded by the interval rather
        than by the number of draws. With ``rebase_steps=True`` the grid
        sits on the rebased axis, so step 0 is logged first.
    rebase_steps : bool, optional
        Log post-tuning draws starting at step 0 instead of at their position
        in the full ``tune + draws`` sequence. Defaults to False, which keeps
        the raw ``draw_idx`` axis. Requires ``exclude_tuning=True``.

    Notes
    -----
    In pymc 6, the default ``nuts_sampler`` is nutpie, and pymc only selects
    it when no callback is given, so passing this callback switches sampling
    to the "pymc" sampler. Keep nutpie either by passing
    ``nuts_sampler="nutpie"`` explicitly, or better, log the same numbers
    live with :func:`create_nutpie_log_callback` through ``nutpie.sample``.

    Returns
    -------
    callback : Callable
        The callback function to log sample stats and parameter values to MLflow during sampling

    Examples
    --------
    Create example model:

    .. code-block:: python

        import pymc as pm

        with pm.Model() as model:
            mu = pm.Normal("mu")
            sigma = pm.HalfNormal("sigma")
            obs = pm.Normal("obs", mu=mu, sigma=sigma, observed=[1, 2, 3])

    Log off divergences and logp every 100th draw:

    .. code-block:: python

        import mlflow

        from pymc_marketing.mlflow import create_log_callback

        callback = create_log_callback(
            stats=["divergences", "model_logp"],
            take_every=100,
        )

        mlflow.set_experiment("Live Tracking Stats")

        with mlflow.start_run():
            idata = pm.sample(model=model, callback=callback)

    Log the running number of divergences instead of a per-draw ``0/1``.
    PyMC's HMC samplers never count divergences during tuning, so the
    counter is zero throughout warmup whatever ``exclude_tuning`` is:

    .. code-block:: python

        from pymc_marketing.mlflow import create_log_callback

        callback = create_log_callback(
            stats=["divergences"],
            take_every=100,
        )

    Log the parameters `mu` and `sigma` every 100th draw. PyMC samples
    `sigma` on the unconstrained scale as `sigma_log__`; the callback logs
    `sigma` itself, read from the draw PyMC just recorded. Pass
    `sigma_log__` to log the unconstrained value instead:

    .. code-block:: python

        import mlflow

        from pymc_marketing.mlflow import create_log_callback

        callback = create_log_callback(
            parameters=["mu", "sigma"],
            take_every=100,
        )

        mlflow.set_experiment("Live Tracking Parameters")

        with mlflow.start_run():
            idata = pm.sample(model=model, callback=callback)

    """
    if not stats and not parameters:
        raise ValueError("At least one of `stats` or `parameters` must be provided.")

    if rebase_steps and not exclude_tuning:
        raise ValueError("`rebase_steps=True` requires `exclude_tuning=True`.")

    offsets: dict[int, int] = {}

    def _step(chain: int, draw_idx: int) -> int:
        if not rebase_steps:
            return draw_idx

        # First draw of a chain after tuning is where its axis starts.
        return draw_idx - offsets.setdefault(chain, draw_idx)

    def callback(trace, draw):
        chain, draw_idx = draw.chain, draw.draw_idx
        prefix = f"chain_{chain}"
        step = _step(chain, draw_idx)
        # The interval sits on the logged step, so with rebasing the grid is
        # 0, 100, 200 ... and step 0 itself is logged.
        if take_every and step % take_every != 0:
            return

        metrics = {
            f"{prefix}/{stat}": value
            for stat, value in ((s, draw.stats[0][s]) for s in stats or [])
        }

        if not parameters:
            if metrics:
                mlflow.log_metrics(metrics, step=step)
            return

        point = _recorded_point(trace, draw)
        for parameter in parameters:
            if parameter not in point:
                raise KeyError(
                    f"Parameter {parameter!r} not found in the recorded draw. "
                    f"Available keys: {sorted(point)}."
                )
            # `mlflow.log_metrics` is scalar-only. Vector-valued parameters
            # (Dirichlet, Ordered, ZeroSumNormal, ...) raise `MlflowException`
            # here. Expanding them into per-component metrics is left to a
            # follow-up PR.
            metrics[f"{prefix}/{parameter}"] = point[parameter]

        mlflow.log_metrics(metrics, step=step)

    if exclude_tuning:
        callback = _exclude_tuning(callback)

    return callback


# ChainProgress exposes aggregate progress only, and the names differ from
# pymc's sample_stats. `divergences` is the one to chart: like pymc's
# `divergences` it is a running total (over recorded draws only; warmup is
# not counted), so divergence bursts show up as a change in slope instead
# of a spike that `take_every` may miss. `divergences_new` is not a
# ChainProgress field; the callback derives it as a delta since the last
# poll.
NUTPIE_CHAIN_STATS: Mapping[str, Callable[[Any], float]] = {
    "divergences": lambda chain: chain.divergences,
    "step_size": lambda chain: chain.step_size,
    "num_steps": lambda chain: chain.latest_num_steps,
    "total_num_steps": lambda chain: chain.total_num_steps,
    "progress_fraction": lambda chain: chain.finished_draws / chain.total_draws,
    "runtime_seconds": lambda chain: chain.runtime_ms / 1000,
}


def create_nutpie_log_callback(
    stats: list[str] | None = None,
    exclude_tuning: bool = True,
    take_every: int | None = None,
    min_interval: float = 1000.0,
    run_id: str | None = None,
) -> Callable[[list[Any]], None]:
    """Create a ``progress_callback`` that logs nutpie progress to MLflow.

    Unlike :func:`create_log_callback`, which pymc invokes once per draw,
    nutpie invokes this periodically (every ``progress_rate`` ms) from a
    background thread of its own with the progress of *all* chains. Three
    consequences are handled here:

    - **The run must be addressed explicitly.** MLflow keeps the active run
      in a thread-local, so ``mlflow.log_metric`` called from the sampler
      thread does not reach the run started in the main thread; it starts a
      new run of its own. The run id is therefore captured now, while we
      are still on the calling thread, and metrics are logged through
      ``MlflowClient``.
    - **Writes are batched and throttled.** Each poll becomes a single
      ``log_batch`` call, and ``min_interval`` keeps those to one round per
      interval, which is what makes it safe to leave this on for a long
      run. The last poll of the run, where every chain has finished, is
      always logged, so each chain's end state lands even under a coarse
      ``min_interval``.
    - **State is single-use.** The callback tracks per-chain counters, so
      pass a fresh callback to each ``nutpie.sample`` call; a reused one
      would log negative ``divergences_new`` deltas and stale steps.

    Parameters
    ----------
    stats : list of str, optional
        Chain-level statistics to log, from :data:`NUTPIE_CHAIN_STATS`.
        Defaults to ``["divergences", "step_size"]``. ``divergences_new``
        is also accepted and logs the delta since the previous poll, so a
        burst is visible as a spike rather than only a change in slope.
    exclude_tuning : bool, optional
        Whether to skip chains that are still tuning. Defaults to True.
    take_every : int, optional
        Log a chain's stat at most once per this many draws, mirroring
        :func:`create_log_callback`. This bounds the number of write rounds
        to roughly ``total_draws / take_every`` per chain and stat, rather
        than to the poll rate, which depends on how fast the sampler happens
        to be running. Defaults to None, i.e. ``min_interval`` alone bounds
        the writes. ``divergences_new`` ignores this, so a burst is never
        throttled away.
    min_interval : float, optional
        Minimum number of milliseconds between rounds of writes. Defaults to
        1000.0 (one second). Matches the units of ``progress_rate`` on
        ``nutpie.sample``.
        Polls that write nothing, such as when every chain is still tuning,
        do not spend it. A failed write round does spend it, so a dead
        tracking server is retried at the poll rate but bounded to once per
        interval.
    run_id : str, optional
        Run to log to. Defaults to the active run in the calling thread.

    Returns
    -------
    callback : Callable
        A function suitable for ``nutpie.sample(progress_callback=...)``.

    Notes
    -----
    ``pm.sample`` cannot be used to pass this through: it sets
    ``progress_callback`` itself for the progress bar, and raises if a
    ``callback`` is given with ``nuts_sampler="nutpie"``. Call
    ``nutpie.sample`` directly. See https://github.com/pymc-devs/pymc/issues/8292.

    Logged steps are ``finished_draws`` counts, including tuning draws, so
    they cannot be compared one-to-one with the 0-based ``draw_idx`` steps
    the :func:`create_log_callback` writes under the same metric keys.

    Pass at least one tuning draw: nuts-rs asserts ``early_end < num_tune``
    and panics on ``tune=0``. ``pm.sample`` works around this by raising a
    zero tune to one, but a direct call to ``nutpie.sample`` does not.

    Examples
    --------
    .. code-block:: python

        import mlflow
        import nutpie

        from pymc_marketing.mlflow import create_nutpie_log_callback

        compiled = nutpie.compile_pymc_model(model)

        # The callback has to be built inside the run: it captures the run id
        # now, because it will be called from a thread that cannot see it.
        with mlflow.start_run():
            callback = create_nutpie_log_callback(stats=["divergences"])
            idata = nutpie.sample(compiled, progress_callback=callback)

    """
    if stats is None:
        stats = ["divergences", "step_size"]
    elif not stats:
        raise ValueError("At least one stat must be provided.")
    stats = list(stats)

    known_stats = [*sorted(NUTPIE_CHAIN_STATS), "divergences_new"]
    if unknown := sorted(set(stats) - set(known_stats)):
        raise ValueError(f"Unknown stats {unknown}. Available: {known_stats}.")

    resolved_run_id = run_id
    if resolved_run_id is None:
        active_run = mlflow.active_run()
        if active_run is not None:
            resolved_run_id = active_run.info.run_id
    if resolved_run_id is None:
        raise ValueError(
            "No active run found in the calling thread. Pass `run_id` "
            "explicitly, or create the callback inside `mlflow.start_run()`."
        )

    client = mlflow.tracking.MlflowClient()
    lock = threading.Lock()
    # Step of the last write per (chain, stat), for the `take_every` grid.
    logged: dict[tuple[int, str], int] = {}
    # Running divergence count per chain, for the `divergences_new` delta.
    divergences: dict[int, int] = {}
    last_write = 0.0
    errored = False

    def callback(chains: list[Any]) -> None:
        nonlocal last_write, errored
        try:
            with lock:
                # The rate check and the writes share one lock. nutpie
                # documents a background thread, and several callbacks may
                # still land at the same instant, so the check-then-act has
                # to be atomic.
                now = time.monotonic()
                finished = all(
                    chain.finished_draws == chain.total_draws for chain in chains
                )
                # The final poll of the run is always logged: without this a
                # coarse `min_interval` would drop each chain's end state.
                if not finished and (now - last_write) * 1000 < min_interval:
                    return

                items: list[tuple[tuple[int, str], float, Any, str]] = []
                pending_divergences: dict[int, int] = {}
                for chain_id, chain in enumerate(chains):
                    if exclude_tuning and chain.tuning:
                        continue
                    # nutpie reports `finished_draws` as a count of draws,
                    # tuning included.
                    step = chain.finished_draws
                    for stat in stats:
                        if stat == "divergences_new":
                            # `divergences` is cumulative, so the delta since
                            # the previous poll is what marks a burst. Chains
                            # are identified by position: nutpie hands out a
                            # fresh object per poll, so `id()` is no use.
                            previous = divergences.get(chain_id, 0)
                            value = float(chain.divergences - previous)
                            if value == 0:
                                # Only the bursts are interesting;
                                # `divergences` already carries the total.
                                continue
                            pending_divergences[chain_id] = chain.divergences
                        else:
                            value = float(NUTPIE_CHAIN_STATS[stat](chain))

                        key = (chain_id, stat)
                        last_step = logged.get(key)
                        if (
                            take_every
                            and stat != "divergences_new"
                            and last_step is not None
                            and chain.finished_draws - last_step < take_every
                        ):
                            continue
                        items.append((key, value, step, f"chain_{chain_id}/{stat}"))

                if not items:
                    # A poll during warmup writes nothing, and counting it
                    # would spend the whole interval before the first real
                    # metric.
                    return

                client.log_batch(
                    resolved_run_id,
                    metrics=[
                        Metric(key, value, int(time.time() * 1000), step)
                        for _, value, step, key in items
                    ],
                )
                # Only commit the state for numbers that reached the store,
                # so a failed write does not eat a `divergences_new` delta.
                for (chain_id, stat), _, step, _ in items:
                    logged[(chain_id, stat)] = step
                divergences.update(pending_divergences)
                last_write = now
        except Exception:
            # nutpie prints callback exceptions and carries on, so without
            # this a broken callback would look like a silent no-op. A
            # failed round spends the interval, and only the first failure
            # logs a full traceback.
            last_write = now
            if errored:
                logger.debug("Failed to log nutpie progress to MLflow.")
            else:
                logger.exception("Failed to log nutpie progress to MLflow.")
                errored = True

    return callback


def _idata_artifact_name(idata_format: IdataFormat | str) -> str:
    """Artifact name under which ``autolog`` stores the inference data."""
    return f"idata{IdataFormat(idata_format).suffix}"


def _warn_if_zarr_download_may_drop_chunks(run_id: str, artifact: str) -> None:
    """Warn when an affected MLflow would download a Zarr store through a proxied server."""
    if not (
        _MLFLOW_PROXY_DROPS_ZARR_CHUNKS and artifact.endswith(IdataFormat.ZARR.suffix)
    ):
        return
    scheme = urlparse(mlflow.get_run(run_id).info.artifact_uri).scheme
    if scheme in _PROXIED_ARTIFACT_SCHEMES:
        warnings.warn(
            f"MLflow {mlflow.__version__} can silently skip Zarr chunks when downloading "
            f"through a proxied artifact server ({scheme}:), so the loaded inference data "
            "may hold NaN in place of the missing values. Upgrade to mlflow>=3.18.0 "
            "(mlflow/mlflow#27189).",
            UserWarning,
            skip_file_prefixes=(os.path.dirname(__file__) + os.sep,),
        )


def _download_and_load_mmm(
    run_id: str, artifact: str, dst_path: str, keep_idata: bool
) -> MMM:
    """Download ``artifact`` of ``run_id`` into ``dst_path`` and load the MMM from it.

    Unless ``keep_idata`` is True, the download is removed afterwards, also when loading fails.
    """
    # MLflow downloads file by file and never clears the target, so a stale
    # Zarr store from an earlier keep_idata=True load would be merged into the new one.
    remove_idata(Path(dst_path) / artifact)
    _warn_if_zarr_download_may_drop_chunks(run_id, artifact)
    idata_path = mlflow.artifacts.download_artifacts(
        run_id=run_id, artifact_path=artifact, dst_path=dst_path
    )
    try:
        model = MMM.load(idata_path)
        if not keep_idata:
            _force_load_idata_groups(model.idata)
            model.idata.close()
    finally:
        if not keep_idata:
            try:
                remove_idata(idata_path)
            except OSError:
                warnings.warn(
                    f"Could not remove {idata_path}. You may want to remove it manually.",
                    UserWarning,
                    skip_file_prefixes=(os.path.dirname(__file__) + os.sep,),
                )
    return model


def load_mmm_from_run(
    run_id: str,
    *,
    keep_idata: bool = False,
    dst_path: str | None = None,
    artifact: str | None = None,
) -> MMM:
    """Download the inference data of an MLflow run and load the MMM from it.

    Parameters
    ----------
    run_id : str
        The MLflow run ID that holds the inference-data artifact.
    keep_idata : bool, default=False
        If True, keep the downloaded inference data on disk.
    dst_path : str | None, default=None
        Directory for the download. With ``keep_idata=True`` it defaults to
        ``idata_{run_id}`` in the working directory; otherwise to a temporary
        directory that is deleted after loading. A directory you pass is kept and
        only the downloaded artifact is removed; an existing copy of the artifact
        in it is replaced.
    artifact : str | None, default=None
        Name of an artifact at the root of the run, not a local path. ``None``
        detects ``idata.nc`` or ``idata.zarr``; pass the file name given to
        ``log_inference_data(idata, save_file=...)`` to load data logged under
        another name.

    Returns
    -------
    MMM
        The loaded model; the download is removed unless ``keep_idata`` is True,
        also when loading fails.

    Raises
    ------
    FileNotFoundError
        If ``artifact`` is ``None`` and the run holds neither ``idata.nc`` nor ``idata.zarr``,
        or if the run has no artifact named ``artifact`` at its root.
    ValueError
        If ``artifact`` is ``None`` and the run holds both, or if ``artifact``
        is not a plain name.

    See Also
    --------
    load_mmm : Also loads the lighter ``PyFuncModel`` logged with :func:`log_mmm`.

    Examples
    --------
    .. code-block:: python

        from pymc_marketing.mlflow import load_mmm_from_run

        mmm = load_mmm_from_run("your_run_id")
        mmm = load_mmm_from_run("your_run_id", artifact="my_model.nc", keep_idata=True)
    """
    if artifact is None:
        artifact = _find_idata_artifact(run_id)
    elif str(artifact) in ("", ".", "..") or Path(artifact).name != str(artifact):
        # The download and its cleanup assume the artifact lands at dst_path/artifact,
        # which holds only for a plain name; anything else could delete local files.
        raise ValueError(
            "artifact must be a plain name at the root of the run, "
            f"such as 'idata.nc'; got {artifact!r}. For an artifact in a subdirectory, "
            "download it with mlflow.artifacts.download_artifacts and call MMM.load on it."
        )
    elif str(artifact) not in _root_artifact_names(run_id):
        # Checked before the stale-copy removal below, so a wrong name or run id
        # does not delete a same-named local file.
        raise FileNotFoundError(
            f"Run {run_id} has no artifact {str(artifact)!r} at its root."
        )
    if dst_path is None and not keep_idata:
        # A fresh directory is the only one this call owns; idata_{run_id} in the
        # working directory may hold files from an earlier keep_idata=True load.
        with tempfile.TemporaryDirectory(
            dir=".", prefix=f".idata_{run_id}_", ignore_cleanup_errors=True
        ) as tmp:
            return _download_and_load_mmm(run_id, artifact, tmp, keep_idata=False)
    return _download_and_load_mmm(
        run_id, artifact, dst_path or f"idata_{run_id}", keep_idata
    )


def _root_artifact_names(run_id: str) -> set[str]:
    """Names of the artifacts at the root of ``run_id``."""
    # MlflowClient.list_artifacts exists since mlflow 2.0; mlflow.artifacts.list_artifacts only since 2.13.
    return {info.path for info in mlflow.MlflowClient().list_artifacts(run_id)}


def _find_idata_artifact(run_id: str) -> str:
    """Return the name of the inference-data artifact logged on ``run_id``.

    Parameters
    ----------
    run_id : str
        MLflow run id.

    Returns
    -------
    str
        ``"idata.nc"`` or ``"idata.zarr"``.

    Raises
    ------
    FileNotFoundError
        If the run holds no inference-data artifact.
    ValueError
        If the run holds more than one.
    """
    logged = _root_artifact_names(run_id)
    candidates = [_idata_artifact_name(fmt) for fmt in IdataFormat]
    found = [name for name in candidates if name in logged]
    if not found:
        raise FileNotFoundError(
            f"Run {run_id} has no inference-data artifact; expected one of {candidates}. "
            "Was it logged with autolog() or log_inference_data()?"
        )
    if len(found) > 1:
        raise ValueError(
            f"Run {run_id} has several inference-data artifacts {found}; "
            "download the one you want and call MMM.load on it."
        )
    return found[0]


def _autolog_wrapper(wrapper: Callable) -> Callable:
    """Register ``wrapper`` as one that ``autolog`` installed."""
    _AUTOLOG_WRAPPERS.add(wrapper)
    return wrapper


def _without_autolog_wrappers(func: Callable) -> Callable:
    """Strip the wrappers ``autolog`` installed on ``func``. Other wrappers stay in place."""
    return inspect.unwrap(func, stop=lambda f: f not in _AUTOLOG_WRAPPERS)


def _check_idata_format(idata_format: IdataFormat | str, *, preflight: bool) -> None:
    """Reject an unknown format and, when ``preflight`` is set, prove the Zarr writer works."""
    try:
        fmt = IdataFormat(idata_format)
    except ValueError:
        allowed = [member.value for member in IdataFormat]
        raise ValueError(
            f"idata_format must be one of {allowed}, got {idata_format!r}."
        ) from None
    if preflight and fmt is IdataFormat.ZARR:
        check_zarr_writer()


def _check_arguments_first(autolog_fn: Callable) -> Callable:
    """Run the argument checks before mlflow stores the call as the integration's config.

    mlflow records every call, ``disable=False`` included, before the body runs,
    so an error raised inside the body would re-enable patches that an earlier
    ``autolog(disable=True)`` switched off.
    """
    signature = inspect.signature(autolog_fn)

    @wraps(autolog_fn)
    def checked(*args: Any, **kwargs: Any) -> None:
        bound = signature.bind(*args, **kwargs)
        bound.apply_defaults()
        _check_idata_format(
            bound.arguments["idata_format"], preflight=not bound.arguments["disable"]
        )
        autolog_fn(*args, **kwargs)

    return checked


def _force_load_idata_groups(idata: xr.DataTree) -> None:
    """Force load all groups into memory since the store is read lazily.

    netCDF/Zarr-backed ``DataTree`` objects load their groups lazily, so we
    materialize every group in the tree before logging to MLflow.

    Parameters
    ----------
    idata : xr.DataTree
        The DataTree object to force load.
    """
    # ``DataTree.groups`` yields ``/``-prefixed paths (e.g. ``"/posterior"``),
    # which are not attribute names, so iterate the nodes directly and load
    # each group's dataset in place.
    for node in idata.subtree:
        node.dataset.load()


def _attach_run_id(idata: xr.DataTree) -> None:
    """Stamp the active MLflow run id onto ``idata.attrs``.

    No-op when no MLflow run is active.

    Parameters
    ----------
    idata : xr.DataTree
        The DataTree object to stamp.
    """
    run = mlflow.active_run()
    if run is None:
        return
    idata.attrs["mlflow_run_id"] = run.info.run_id


def _artifact_file_name(path: str | Path) -> str:
    """Return the file name in ``path``, which a logger uses as the artifact name."""
    name = Path(path).name
    if name in ("", "..") or str(path).endswith(("/", os.sep)):
        raise ValueError(f"path must end in a file name; got {str(path)!r}.")
    return name


def log_arviz_summary(
    idata: xr.DataTree,
    path: str | Path,
    var_names: list[str] | None = None,
    **summary_kwargs,
) -> None:
    """Log the ArviZ summary as an artifact on MLflow.

    The HTML file is written to a temporary directory that is removed afterwards,
    also when the upload fails, so nothing is left in the working directory.

    Parameters
    ----------
    idata : xr.DataTree
        The DataTree object returned by the sampling method.
    path : str | Path
        File name of the logged artifact, such as ``"summary.html"``. Any directory
        part is ignored.
    var_names : list[str], optional
        The names of the variables to include in the summary. Default is
        all the variables in the DataTree object.
    summary_kwargs : dict
        Additional keyword arguments to pass to `az.summary`.

    Raises
    ------
    ValueError
        If ``path`` does not end in a file name.

    """
    name = _artifact_file_name(path)
    df_summary = az.summary(idata, var_names=var_names, **summary_kwargs)
    with tempfile.TemporaryDirectory() as tmp_dir:
        tmp_path = Path(tmp_dir) / name
        df_summary.to_html(tmp_path)
        mlflow.log_artifact(str(tmp_path))


class _PyMCDataDatasetSource(DatasetSource):
    """Marker source for datasets holding data from a PyMC model's ``idata``."""

    @staticmethod
    def _get_source_type() -> str:
        return "pymc"

    def load(self) -> None:
        return None

    @staticmethod
    def _can_resolve(raw_source: Any) -> bool:
        return False

    @classmethod
    def _resolve(cls, raw_source: Any) -> "_PyMCDataDatasetSource":
        raise NotImplementedError(
            "_PyMCDataDatasetSource cannot be resolved from a raw source"
        )

    def to_dict(self) -> dict[str, str]:
        return {}

    @staticmethod
    def from_dict(source_dict: dict[str, str]) -> "_PyMCDataDatasetSource":
        return _PyMCDataDatasetSource()


MAX_COORD_LABELS = 64
"""Max number of coordinate labels to log in full before summarizing to a count."""


def _summarize_coords(dataset: xr.Dataset) -> dict[str, Any]:
    """Summarize the coordinates of a dataset, bounded to stay small.

    Ordered (numeric, datetime) dimensions become ``min``/``max``/``n``; small
    categoricals become the full label list; anything bigger or higher-dimensional
    becomes just ``n``.
    """
    summaries: dict[str, Any] = {}
    for name, coord in dataset.coords.items():
        values = coord.to_numpy()
        if values.ndim != 1 or values.size == 0:
            summaries[name] = {"n": int(values.size)}
        elif values.dtype.kind in ("M", "m", "biuf"):
            summaries[name] = {
                "min": _coord_value(values.min()),
                "max": _coord_value(values.max()),
                "n": int(values.size),
            }
        elif values.size <= MAX_COORD_LABELS:
            summaries[name] = {"values": [_coord_value(v) for v in values.tolist()]}
        else:
            summaries[name] = {"n": int(values.size)}
    return summaries


def _summarize_values(dataset: xr.Dataset) -> dict[str, dict[str, Any]]:
    """Summarize numeric ranges of each variable, e.g. the scale of the data.

    Only numeric variables are summarized; string and object arrays are
    skipped. Non-finite values are excluded from the range and reported
    through ``n_nan``.
    """
    summaries: dict[str, dict[str, Any]] = {}
    for name, variable in dataset.data_vars.items():
        values = variable.to_numpy()
        if values.size == 0 or values.dtype.kind not in "biufM":
            continue
        finite = values[np.isfinite(values)] if values.dtype.kind == "f" else values
        entry: dict[str, Any] = {}
        if finite.size:
            entry["min"] = _coord_value(finite.min())
            entry["max"] = _coord_value(finite.max())
        if values.dtype.kind == "f":
            n_nan = int(np.isnan(values).sum())
            if n_nan:
                entry["n_nan"] = n_nan
        summaries[name] = entry
    return summaries


def _coord_value(value: Any) -> Any:
    """Convert a scalar into a JSON-serializable value.

    Handles numpy scalars, pandas timestamps, and datetime objects, which all
    appear depending on how the coordinates were constructed.
    """
    if isinstance(value, np.datetime64):
        return pd.Timestamp(value).isoformat()
    if isinstance(value, np.timedelta64):
        return str(value)
    if isinstance(value, datetime.timedelta):
        return str(value)
    if isinstance(value, datetime.datetime | datetime.date):
        return value.isoformat()
    if isinstance(value, np.generic):
        return value.item()
    return value


DEFAULT_DATA_GROUPS = ("constant_data", "observed_data")
"""The ``idata`` groups that describe the data a model was fit with."""


def _schema_dtype(dtype: np.dtype) -> np.dtype:
    """Map an array dtype to a dtype ``TensorSpec`` accepts.

    ``TensorSpec`` rejects sized flexible string and bytes dtypes (``<U``, ``S``),
    so they are logged as ``object`` instead.
    """
    if dtype.char in "US":
        return np.dtype(object)
    return dtype


class DataTreeDataset(Dataset):
    """A dataset wrapping an ``xr.DataTree`` of PyMC model data.

    Unlike ``mlflow.data.from_numpy``, the schema is built explicitly, so scalars
    (0-d arrays) are represented truthfully and no inference is attempted. One
    tensor spec is created per variable of the selected groups, named
    ``"<group>/<var>"`` with the variable's original shape.

    The profile carries the variables' shapes (``vars``), a bounded summary of
    each group's coordinates (``coords``), e.g. the date range and channel
    labels of MMM data, and numeric ranges of the variables (``stats``), e.g.
    the scale of the target and channels.
    """

    def __init__(
        self,
        name: str,
        tree: xr.DataTree,
        groups: Sequence[str] = DEFAULT_DATA_GROUPS,
    ) -> None:
        self._tree = tree
        self._groups = tuple(group for group in groups if group in tree)
        specs = [
            TensorSpec(_schema_dtype(array.dtype), array.shape, f"{group}/{var_name}")
            for group in self._groups
            for var_name, array in tree[group].data_vars.items()
        ]
        if not specs:
            msg = f"No variables found in the selected groups: {groups}"
            raise ValueError(msg)
        self._schema = Schema(specs)
        super().__init__(source=_PyMCDataDatasetSource(), name=name)

    def _compute_digest(self) -> str:
        hasher = hashlib.sha256()
        for group in self._groups:
            for var_name, array in self._tree[group].data_vars.items():
                hasher.update(f"{group}/{var_name}".encode())
                hasher.update(np.ascontiguousarray(array.to_numpy()).tobytes())
        return hasher.hexdigest()[:8]

    def to_dict(self) -> dict[str, str]:
        """Serialize the dataset, including its schema and profile."""
        return {
            **super().to_dict(),
            "schema": str(self._schema),
            "profile": json.dumps(self.profile),
        }

    @staticmethod
    def from_dict(dataset_dict: dict[str, str]) -> "DataTreeDataset":
        """Raise, since reconstruction from a dict is not supported."""
        raise NotImplementedError("DataTreeDataset cannot be reconstructed from a dict")

    @property
    def schema(self) -> Schema:
        """The explicit schema, one tensor spec per model-data variable."""
        return self._schema

    @property
    def profile(self) -> dict[str, Any]:
        """Variable shapes, coordinate summaries, and numeric ranges, keyed by group."""
        return {
            "vars": {
                group: {
                    var_name: list(array.shape)
                    for var_name, array in self._tree[group].data_vars.items()
                }
                for group in self._groups
            },
            "coords": {
                group: _summarize_coords(self._tree[group])
                for group in self._groups
                if self._tree[group].coords
            },
            "stats": {
                group: _summarize_values(self._tree[group])
                for group in self._groups
                if _summarize_values(self._tree[group])
            },
        }


def log_metadata(
    model: Model | None,
    idata: xr.DataTree,
    groups: Sequence[str] = DEFAULT_DATA_GROUPS,
) -> None:
    """Log the metadata of the data used in the model to MLflow.

    The given ``idata`` groups are logged as a single :class:`DataTreeDataset`
    with an explicit schema of the original shapes, so scalars stay 0-d.

    Parameters
    ----------
    model : Model, optional
        The PyMC model object. Unused; kept for call-site compatibility.
    idata : xr.DataTree
        The DataTree object returned by the sampling method.
    groups : Sequence[str]
        The ``idata`` groups to include in the dataset record. Defaults to the
        data groups; predictive groups such as ``prior_predictive`` or
        ``posterior_predictive`` can be added. Keep ``posterior`` out of the
        default use, since the digest would then fingerprint the fit instead
        of the data.

    """
    if not any(group in idata and len(idata[group].data_vars) for group in groups):
        return

    mlflow.log_input(DataTreeDataset("inference_data", idata, groups), context="sample")


def log_model_graph(model: Model, path: str | Path) -> None:
    """Log the model graph PDF as artifact on MLflow.

    The graph is rendered in a temporary directory that is removed afterwards, also
    when rendering or the upload fails, so nothing is left in the working directory.

    Parameters
    ----------
    model : Model, optional
        The PyMC model object. Unused; kept for call-site compatibility.
    path : str | Path
        Name of the logged artifact without the ``.pdf`` extension, which Graphviz
        appends: ``"model_graph"`` is logged as ``model_graph.pdf``. Any directory
        part is ignored.

    Raises
    ------
    ValueError
        If ``path`` does not end in a file name.

    """
    name = _artifact_file_name(path)
    try:
        graph = pm.model_to_graphviz(model)
    except ImportError as e:
        msg = (
            "Unable to render the model graph. Please install the graphviz package. "
            f"{e}"
        )
        logger.info(msg)

        return None
    except Exception as e:
        msg = f"Unable to render the model graph. {e}"
        logger.info(msg)
        return None

    # `graph.render` writes the DOT source before it invokes `dot`, so a render
    # that raises would leave the source file behind. Rendering in a temporary
    # directory avoids that, for both the source and the PDF.
    with tempfile.TemporaryDirectory() as tmp_dir:
        try:
            saved_path = graph.render(Path(tmp_dir) / name)
        except Exception as e:
            msg = f"Unable to render the model graph. {e}"
            logger.info(msg)
            return None
        mlflow.log_artifact(saved_path)


def _get_random_variable_name(rv) -> str:
    op = rv.owner.op

    # `pymc.dims` builds a censored variable as `clip(rv, lower, upper)` rather
    # than as the `CensoredRV` `pm.Censored` gives, so the op carries no name to
    # report. This function only ever sees observed variables, where a clipped
    # RV is a censored likelihood.
    if getattr(op, "scalar_op", None) is ps.clip:
        return "Censored"

    # A `pymc.dims` variable wraps the real RV in a generic `XRV`, which would
    # otherwise be reported as "X". The distribution is on the wrapped op.
    op = getattr(op, "core_op", op)
    symbol = op.__class__.__name__

    if symbol.endswith("RV"):
        symbol = symbol[:-2]

    return symbol


def log_types_of_parameters(model: Model) -> None:
    """Log the types of parameters in a PyMC model to MLflow.

    Parameters
    ----------
    model : Model, optional
        The PyMC model object. Unused; kept for call-site compatibility.

    """
    mlflow.log_param("n_free_RVs", len(model.free_RVs))
    mlflow.log_param("n_observed_RVs", len(model.observed_RVs))
    mlflow.log_param("n_deterministics", len(model.deterministics))
    mlflow.log_param("n_potentials", len(model.potentials))


def log_likelihood_type(model: Model) -> None:
    """Save the likelihood type of the model to MLflow.

    Parameters
    ----------
    model : Model, optional
        The PyMC model object. Unused; kept for call-site compatibility.

    """
    observed_RVs_types = [_get_random_variable_name(rv) for rv in model.observed_RVs]
    if len(observed_RVs_types) == 1:
        mlflow.log_param("likelihood", observed_RVs_types[0])
    elif len(observed_RVs_types) > 1:
        mlflow.log_param("observed_RVs_types", observed_RVs_types)


def log_model_derived_info(model: Model) -> None:
    """Log various model derived information to MLflow.

    Includes:

    - The types of parameters in the model.
    - The likelihood type of the model.
    - The model representation (str).
    - The model coordinates (coords.json).

    Parameters
    ----------
    model : Model, optional
        The PyMC model object. Unused; kept for call-site compatibility.

    """
    log_types_of_parameters(model)

    mlflow.log_text(model.str_repr(), "model_repr.txt")

    if model.coords:
        mlflow.log_dict(model.coords, "coords.json")

    log_model_graph(model, "model_graph")
    log_likelihood_type(model)


def log_sample_diagnostics(
    idata: xr.DataTree,
    tune: int | None = None,
) -> None:
    """Log sample diagnostics to MLflow.

    Includes:

    - The total number of divergences
    - The total sampling time in seconds (if available)
    - The time per draw in seconds (if available)
    - The number of tuning steps (if available)
    - The number of draws
    - The number of chains
    - The inference library used
    - The version of the inference library
    - The version of ArviZ

    Parameters
    ----------
    idata : xr.DataTree
        The DataTree object returned by the sampling method.
    tune : int, optional
        The number of tuning steps used in sampling. Derived from the
        inference data if not provided.

    """
    if "posterior" not in idata:
        raise KeyError("DataTree object does not contain the group posterior.")

    if "sample_stats" not in idata:
        raise KeyError("DataTree object does not contain the group sample_stats.")

    posterior = idata["posterior"]
    sample_stats = idata["sample_stats"]

    diverging = sample_stats["diverging"]

    chains = posterior.sizes["chain"]
    draws = posterior.sizes["draw"]
    posterior_samples = chains * draws

    # External NUTS samplers stamp these on `posterior` rather than
    # `sample_stats` (see `pymc.backends.arviz.patch_nutpie_idata`), so look in
    # both before falling back to the caller-supplied `tune`.
    attrs = {**posterior.attrs, **sample_stats.attrs}
    tuning_step = attrs.get("tuning_steps", tune)
    if tuning_step is not None:
        tuning_samples = tuning_step * chains
        mlflow.log_param("tuning_steps", tuning_step)
        mlflow.log_param("tuning_samples", tuning_samples)

    total_divergences = diverging.sum().item()
    mlflow.log_metric("total_divergences", total_divergences)
    if sampling_time := attrs.get("sampling_time"):
        mlflow.log_metric("sampling_time", sampling_time)
        mlflow.log_metric(
            "time_per_draw",
            sampling_time / posterior_samples,
        )

    mlflow.log_param("draws", draws)
    mlflow.log_param("chains", chains)
    mlflow.log_param("posterior_samples", posterior_samples)

    if inference_library := posterior.attrs.get("inference_library"):
        mlflow.log_param("inference_library", inference_library)
        mlflow.log_param(
            "inference_library_version",
            posterior.attrs["inference_library_version"],
        )


def log_inference_data(
    idata: xr.DataTree,
    save_file: str | Path = "idata.nc",
) -> None:
    """Log the DataTree to MLflow as netCDF or Zarr.

    The data is written to a temporary directory inside the parent of
    ``save_file`` and removed after upload. If the removal fails, for example
    because another process still holds a file open on Windows, the directory
    is left behind rather than failing a fit whose artifact is already logged.

    Parameters
    ----------
    idata : xr.DataTree
        The DataTree object returned by the sampling method.
    save_file : str or Path
        Path whose file name becomes the artifact name and whose suffix picks
        the format (``.zarr`` for a Zarr directory store, anything else for
        netCDF). Its parent directory must exist.

    Raises
    ------
    FileNotFoundError
        If the parent directory of ``save_file`` does not exist.

    """
    save_file = Path(save_file)
    if not save_file.parent.is_dir():
        raise FileNotFoundError(f"Parent directory of {save_file} does not exist.")
    with tempfile.TemporaryDirectory(
        dir=save_file.parent,
        prefix=".pymc_marketing_idata_",
        ignore_cleanup_errors=True,
    ) as tmp:
        local = save_idata(idata, Path(tmp) / save_file.name)
        # log_artifact uploads a directory recursively (mlflow >= 2.0).
        mlflow.log_artifact(str(local))


def log_mmm_evaluation_metrics(
    y_true: npt.NDArray | pd.Series,
    y_pred: npt.NDArray | xr.DataArray,
    metrics_to_calculate: list[str] | None = None,
    hdi_prob: float = 0.94,
    prefix: str = "",
) -> None:
    """Log evaluation metrics produced by `pymc_marketing.mmm.evaluation.compute_summary_metrics()` to MLflow.

    Parameters
    ----------
    y_true : npt.NDArray | pd.Series
        The true values of the target variable.
    y_pred : npt.NDArray | xr.DataArray
        The predicted values of the target variable.
    metrics_to_calculate : list of str or None, optional
        List of metrics to calculate. If None, all available metrics will be calculated.
        Options include:

        * ``r_squared``: Bayesian R-squared.
        * ``rmse``: Root Mean Squared Error.
        * ``nrmse``: Normalized Root Mean Squared Error.
        * ``mae``: Mean Absolute Error.
        * ``nmae``: Normalized Mean Absolute Error.
        * ``mape``: Mean Absolute Percentage Error.
    hdi_prob : float, optional
        The probability mass of the highest density interval. Defaults to 0.94.
    prefix : str, optional
        Prefix to add to the metric names. Defaults to "".

    Examples
    --------
    Log in-sample evaluation metrics for a PyMC-Marketing MMM model:

    .. code-block:: python

        import mlflow

        from pymc_marketing.mmm import MMM

        mmm = MMM(...)
        mmm.fit(X, y)

        predictions = mmm.sample_posterior_predictive(X)

        with mlflow.start_run():
            log_mmm_evaluation_metrics(y, predictions["y"])

    """
    metric_summaries = compute_summary_metrics(
        y_true=y_true,
        y_pred=y_pred,
        metrics_to_calculate=metrics_to_calculate,
        hdi_prob=hdi_prob,
    )

    if prefix and not prefix.endswith("_"):
        prefix = f"{prefix}_"

    for metric, stats in metric_summaries.items():
        for stat, value in stats.items():
            # mlflow doesn't support % in metric names
            mlflow.log_metric(f"{prefix}{metric}_{stat.replace('%', '')}", value)


class MMMWrapper(mlflow.pyfunc.PythonModel):
    """A class to prepare a PyMC-Marketing Mix Model (MMM) for logging and registering in MLflow.

    This class extends MLflow's PythonModel to handle prediction tasks using a PyMC-based MMM.
    It supports several prediction methods, including point-prediction, posterior and prior predictive sampling.

    Parameters
    ----------
    model : pymc_marketing.mmm.MMM
        The marketing mix model to be registered and used for predictions.
    predict_method : str, optional, default="predict"
        The default prediction method to use, such as "predict",
        "sample_posterior_predictive", or "sample_prior_predictive".
    extend_idata : bool, default=False
        Boolean determining whether the predictions should be added to inference data object. Defaults to False.
    combined : bool, default=True
        Combine chain and draw dims into sample. Won't work if a dim named sample already exists. Defaults to True.
    include_last_observations : bool, default=False
        Boolean determining whether to include the last observations of the training data in order to carry over
        costs with the adstock transformation. Assumes that X are the next predictions following the
        training data. Defaults to False.
    original_scale : bool, default=True
        Boolean determining whether to return the predictions in the original scale of the target variable.
    var_names : list of str, optional, default=None
        The variable names to include in the predictions.
    sample_kwargs : dict, optional
        Additional keyword arguments to pass to the selected sampling methods.

    """

    def __init__(
        self,
        model: MMM,
        predict_method: Literal[
            "predict", "sample_posterior_predictive", "sample_prior_predictive"
        ] = "predict",
        extend_idata: bool = False,
        combined: bool = True,
        include_last_observations: bool = False,
        original_scale: bool = True,
        var_names: list[str] | None = None,
        **sample_kwargs: dict,
    ):
        self.model = model
        self.predict_method = predict_method
        self.extend_idata = extend_idata
        self.combined = combined
        self.include_last_observations = include_last_observations
        self.original_scale = original_scale
        self.var_names = (
            var_names if var_names is not None else [model.output_var]
        )  # Initialize if not provided
        self.sample_kwargs = sample_kwargs

    def predict(
        self,
        context: Any,
        model_input: pd.DataFrame,
        params: dict[str, Any] | None = None,
    ) -> Any:
        """Perform predictions or sampling using the specified prediction method.

        Parameters
        ----------
        context : Any
            The context in which the model is running. Isn't specified by users but is passed by MLflow.
        model_input : pd.DataFrame, shape (n_pred, n_features)
            The input data used for prediction.
        params : dict, optional
            A dictionary of parameters to specify the prediction method.

        Returns
        -------
        ndarray or DataTree
            The predictions or samples generated by the model.

        Raises
        ------
        ValueError
            If an unsupported prediction method is specified.

        """
        # Use the class-level predict_method if params is not provided or doesn't contain 'predict_method'
        params = params or {"predict_method": "predict"}
        predict_method = params.get("predict_method", self.predict_method)

        if predict_method == "predict":
            return self.model.predict(
                model_input,
                extend_idata=self.extend_idata,
                include_last_observations=self.include_last_observations,
                original_scale=self.original_scale,
                var_names=self.var_names,
                **self.sample_kwargs,  # type: ignore[arg-type]
            )
        elif predict_method == "sample_posterior_predictive":
            return self.model.sample_posterior_predictive(
                model_input,
                extend_idata=self.extend_idata,
                combined=self.combined,
                include_last_observations=self.include_last_observations,
                original_scale=self.original_scale,
                var_names=self.var_names,
                **self.sample_kwargs,  # type: ignore[arg-type]
            )
        elif predict_method == "sample_prior_predictive":
            return self.model.sample_prior_predictive(
                model_input,
                extend_idata=self.extend_idata,
                combined=self.combined,
                var_names=self.var_names,
                **self.sample_kwargs,  # type: ignore[arg-type]
            )
        else:
            raise ValueError(
                f"The prediction method '{predict_method}' is not supported."
            )


def log_mmm(
    mmm: MMM,
    artifact_path: str = "model",
    registered_model_name: str | None = None,
    extend_idata: bool = False,
    combined: bool = True,
    include_last_observations: bool = False,
    original_scale: bool = True,
) -> None:
    """Log a PyMC-Marketing MMM as a native MLflow model for the current run.

    Parameters
    ----------
    mmm : MMM
        The MMM to be logged.
    artifact_path : str, optional
        The path to the artifact to be logged. Defaults to "model".
    registered_model_name : str, optional
        The name of the registered model to be logged. Defaults to None.
        If specified, the model will be registered under this name, otherwise it will not be registered.
    extend_idata : bool, optional
        Whether to extend the inference data with predictions. Used for all prediction methods.
        Defaults to False.
    combined : bool, optional
        Whether to combine chain and draw dims into sample. Won't work if a dim named sample
        already exists. Used for posterior/prior predictive sampling. Defaults to True.
    include_last_observations : bool, optional
        Whether to include the last observations of training data for adstock transformation.
        Assumes X are next predictions following training data. Used for all prediction
        methods. Defaults to False.
    original_scale : bool, optional
        Whether to return predictions in original scale of target variable. Used for all
        prediction methods. Defaults to True.

    Notes
    -----
    This function logs the model as a native MLflow model, this is different to the full model object,
    which includes the DataTree. Doing this allows for the model to be stored in the MLFlow registry,
    helping with model versioning and deployment.

    Examples
    --------
    MLFlow Registering for a PyMC-Marketing MMM:

    .. code-block:: python

        import pandas as pd

        import mlflow

        from pymc_marketing.mmm import (
            GeometricAdstock,
            LogisticSaturation,
            MMM,
        )
        from pymc_marketing.paths import data_dir
        import pymc_marketing.mlflow
        from pymc_marketing.mlflow import log_mmm

        pymc_marketing.mlflow.autolog(log_mmm=True)

        # Usual PyMC-Marketing model code

        file_path = data_dir / "mmm_example.csv"
        data = pd.read_csv(file_path, parse_dates=["date_week"])

        X = data.drop("y", axis=1)
        y = data["y"]

        mmm = MMM(
            adstock=GeometricAdstock(l_max=8),
            saturation=LogisticSaturation(),
            date_column="date_week",
            channel_columns=["x1", "x2"],
            control_columns=[
                "event_1",
                "event_2",
                "t",
            ],
            yearly_seasonality=2,
        )

        mlflow.set_experiment("MMM Experiment")

        with mlflow.start_run():
            idata = mmm.fit(X, y)

            # Additional specific logging
            fig, _ = mmm.plot.contributions_over_time(var=["channel_contribution"])
            mlflow.log_figure(fig, "components.png")

            model_info = log_mmm(
                mmm=mmm,
                registered_model_name="my_amazing_mmm",
                include_last_observations=True,
                original_scale=False,
            )
    """
    # Incorporate MMM into MLflow workflow
    mlflow_mmm = MMMWrapper(
        model=mmm,
        extend_idata=extend_idata,
        combined=combined,
        include_last_observations=include_last_observations,
        original_scale=original_scale,
    )

    # MLflow 3.0.0+ uses 'name' parameter, older versions use 'artifact_path'
    log_model_kwargs: dict[str, Any] = {"python_model": mlflow_mmm}
    if _MLFLOW_SUPPORTS_NAME_PARAM:
        log_model_kwargs["name"] = artifact_path
    else:
        log_model_kwargs["artifact_path"] = artifact_path

    mlflow.pyfunc.log_model(**log_model_kwargs)
    run_id = mlflow.active_run().info.run_id
    model_uri = f"runs:/{run_id}/{artifact_path}"

    if registered_model_name:
        mlflow.register_model(model_uri, registered_model_name)


def load_mmm(
    run_id: str,
    full_model: bool = False,
    keep_idata: bool = False,
    artifact_path: str = "model",
    dst_path: str | None = None,
) -> mlflow.pyfunc.PyFuncModel | MMM:
    """
    Load a PyMC-Marketing MMM model from MLflow.

    Can either load the full model including the DataTree, or just the lighter PyFuncModel version.
    With ``full_model=True`` the inference-data artifact (``idata.nc`` or ``idata.zarr``) is
    detected from the run.

    Parameters
    ----------
    run_id : str
        The MLflow run ID from which to load the model.
    full_model : bool, default=False
        If True, load the full MMM model including the DataTree.
    keep_idata : bool, default=False
        If True, keep the downloaded inference data on disk.
    artifact_path : str, default="model"
        The artifact path within the run where the model is stored.
    dst_path : str | None, default=None
        Directory for the download. With ``keep_idata=True`` it defaults to
        ``idata_{run_id}`` in the working directory; otherwise to a temporary
        directory that is deleted after loading. A directory you pass is kept and
        only the downloaded artifact is removed; an existing ``idata.nc`` or
        ``idata.zarr`` in it is replaced.

    Returns
    -------
    model : mlflow.pyfunc.PyFuncModel | MMM
        The loaded MLflow PyFuncModel or MMM model.

    Raises
    ------
    FileNotFoundError
        If the run holds neither ``idata.nc`` nor ``idata.zarr``.
    ValueError
        If the run holds both.

    See Also
    --------
    load_mmm_from_run : Load the MMM only, with a custom artifact name.

    Examples
    --------
    .. code-block:: python

        # Load model using run_id
        model = load_mmm(run_id="your_run_id", full_model=True, keep_idata=True)
    """
    model_uri = f"runs:/{run_id}/{artifact_path}"

    if not full_model:
        return mlflow.pyfunc.load_model(model_uri)

    return load_mmm_from_run(run_id, keep_idata=keep_idata, dst_path=dst_path)


_IDATA_BACKENDS = ("zarr", "netCDF4", "h5netcdf")


def log_versions() -> None:
    """Log the versions of PyMC-Marketing, PyMC, ArviZ, xarray and the idata backends to MLflow.

    The backends are the packages xarray can write inference data with: ``zarr``, ``netCDF4`` and ``h5netcdf``.
    A backend that is not installed is skipped, so ``zarr_version``, ``netcdf4_version`` and ``h5netcdf_version``
    are logged only when present. Versions come from package metadata, so no backend is imported.
    """
    mlflow.log_param("pymc_marketing_version", __version__)
    mlflow.log_param("pymc_version", pm.__version__)
    mlflow.log_param("arviz_version", az.__version__)
    mlflow.log_param("xarray_version", xr.__version__)
    for package in _IDATA_BACKENDS:
        try:
            package_version = metadata.version(package)
        except metadata.PackageNotFoundError:
            continue
        mlflow.log_param(f"{package.lower()}_version", package_version)


def log_mmm_configuration(mmm: MMM) -> None:
    """Log the configuration of the MMM model to MLflow."""
    attrs = mmm.create_idata_attrs()
    calibrations = {
        name: attrs.pop(name, None)
        for name in (Attr.LIFT_TEST_CALIBRATIONS, Attr.COST_PER_TARGET_CALIBRATIONS)
    }
    mlflow.log_params(attrs)
    for name, records in calibrations.items():
        if records not in (None, "[]"):
            mlflow.log_text(records, f"{name}.json")

    adstock_name = type(mmm.adstock).__name__.removesuffix("Adstock")
    saturation_name = type(mmm.saturation).__name__.removesuffix("Saturation")
    mlflow.log_param("adstock_name", adstock_name)
    mlflow.log_param("saturation_name", saturation_name)


def log_bass_configuration(model: BassModel) -> None:
    """Log the configuration of the Bass model to MLflow.

    Logs the model's idata attributes: id, model type, version,
    sampler config, and the prior configuration
    (``m``, ``p``, ``q``, ``likelihood``).
    """
    attrs = model.create_idata_attrs()
    mlflow.log_params(attrs)


def log_error(func: Callable, file_name: str):
    """Log arbitrary caught error and traceback to MLflow.

    .. note::

        The error will still be raised with the program. It is just logged
        to MLflow

    Parameters
    ----------
    func : Callable
        Arbitrary function
    file_name : str
        The name of the MLflow artifact

    Examples
    --------

    .. code-block:: python

        import mlflow

        from pymc_marketing.mlflow import log_error


        def raising_function():
            raise NotImplementedError("Sorry. Not implemented")


        func = log_error(raising_function, file_name="raising-function")

        with mlflow.start_run():
            func()

    """

    @wraps(func)
    def wrapped(*args, **kwargs):
        try:
            return func(*args, **kwargs)
        except Exception as e:
            with tempfile.TemporaryDirectory() as tmp_dir:
                path = Path(tmp_dir) / file_name
                with path.open("w") as f:
                    traceback.print_exc(file=f)

                mlflow.log_artifact(str(path))
            raise e

    return wrapped


@_check_arguments_first
@autologging_integration(FLAVOR_NAME)
def autolog(
    log_sampler_info: bool = True,
    log_metadata_info: bool = True,
    log_model_info: bool = True,
    sample_error_file: str | None = "sample-error.txt",
    summary_var_names: list[str] | None = None,
    arviz_summary_kwargs: dict | None = None,
    log_mmm: bool = True,
    log_clv: bool = True,
    log_bass: bool = True,
    idata_format: IdataFormat | str = IdataFormat.NETCDF,
    disable: bool = False,
    silent: bool = False,
) -> None:
    """Autologging support for PyMC models and PyMC-Marketing models.

    Includes logging of sampler diagnostics, model information, data used in the
    model, and DataTree objects upon sampling the models.

    For more information about MLflow, see
    https://mlflow.org/docs/latest/python_api/mlflow.html

    Parameters
    ----------
    log_sampler_info : bool, optional
        Whether to log sampler diagnostics. Default is True.
    log_metadata_info : bool, optional
        Whether to log the metadata of inputs used in the model. Default is True.
    log_model_info : bool, optional
        Whether to log model information. Default is True.
    sample_error_file : str, optional
        The name of the file to log the error if an error occurs during sampling. If
        None, the error will not be logged. Default is "sample-error.txt".
    summary_var_names : list[str], optional
        The names of the variables to include in the ArviZ summary. Default is
        all the variables in the DataTree object.
    arviz_summary_kwargs : dict, optional
        Additional keyword arguments to pass to `az.summary`.
    log_mmm : bool, optional
        Whether to log PyMC-Marketing MMM models. Default is True.
    log_clv : bool, optional
        Whether to log PyMC-Marketing CLV models. Default is True.
    log_bass : bool, optional
        Whether to log PyMC-Marketing Bass models. Default is True.
    idata_format : {"netcdf", "zarr"}, optional
        Format of the inference-data artifact logged by the ``fit`` patches:
        ``"netcdf"`` writes ``idata.nc``, ``"zarr"`` writes the directory
        ``idata.zarr``. Default is ``"netcdf"``.
    disable : bool, optional
        Whether to disable autologging. Default is False.
    silent : bool, optional
        Whether to suppress all warnings. Default is False.

    Notes
    -----
    ``idata_format="zarr"`` requires the ``zarr`` extra:
    ``pip install 'pymc-marketing[zarr]'``. A Zarr store is a directory with
    several files per variable, so remote artifact stores pay per file on
    upload and download, whereas netCDF is a single file. Names that differ
    only by letter case (``T`` and ``t``) cannot share a Zarr directory store
    on a case-insensitive filesystem (macOS and Windows defaults). zarr-python 3
    writes string coordinates with an encoding that is not yet in the Zarr
    specification, so stores with string coordinates may need re-encoding for a
    later zarr-python release.

    Reading a Zarr store back through a proxied artifact server
    (``mlflow-artifacts:``, ``http:`` or ``https:`` artifact URIs) needs
    ``mlflow>=3.18.0`` on the reading side. Older releases silently skip chunks
    such as ``c/0/0`` on download (mlflow/mlflow#27189), so the loaded inference
    data holds NaN in their place. :func:`load_mmm` and :func:`load_mmm_from_run`
    warn about this; other downloads, such as
    ``mlflow.artifacts.download_artifacts``, do not. Logging is not affected.

    Calling ``autolog`` again replaces its earlier patches instead of stacking
    them, so the last call decides what is logged, and ``autolog(disable=True)``
    switches the patches off until the next call. A wrapper that other code
    installs on top of an ``autolog`` patch is left in place together with the
    patch beneath it, so a later ``autolog`` call adds a second patch above it
    and each fit is logged twice. The argument checks run before mlflow records
    the call, so a rejected call leaves the previous state in place, including
    ``disable=True``; with ``idata_format="zarr"`` they write a tiny probe store
    to the temporary directory.

    Raises
    ------
    ValueError
        If ``idata_format`` is not ``"netcdf"`` or ``"zarr"``.
    ImportError
        If ``idata_format="zarr"`` and ``zarr`` is missing or xarray is older
        than the floor of the ``zarr`` extra.
    RuntimeError
        If ``idata_format="zarr"`` and the installed xarray, zarr and pandas
        cannot write a Zarr store; see :func:`pymc_marketing.data.idata.io.check_zarr_writer`.

    Examples
    --------
    Autologging for a PyMC model:

    .. code-block:: python

        import mlflow

        import pymc as pm

        import pymc_marketing.mlflow

        pymc_marketing.mlflow.autolog()

        # Usual PyMC model code
        with pm.Model() as model:
            mu = pm.Normal("mu", mu=0, sigma=1)
            obs = pm.Normal("obs", mu=mu, sigma=1, observed=[1, 2, 3])

        # Incorporate into MLflow workflow
        mlflow.set_experiment("PyMC Experiment")

        with mlflow.start_run():
            idata = pm.sample(model=model)

    Autologging for a PyMC-Marketing MMM:

    .. code-block:: python

        import pandas as pd

        import mlflow

        from pymc_marketing.mmm import (
            GeometricAdstock,
            LogisticSaturation,
            MMM,
        )
        from pymc_marketing.paths import data_dir
        import pymc_marketing.mlflow

        pymc_marketing.mlflow.autolog(log_mmm=True)

        # Usual PyMC-Marketing model code

        file_path = data_dir / "mmm_example.csv"
        data = pd.read_csv(file_path, parse_dates=["date_week"])

        X = data.drop("y", axis=1)
        y = data["y"]

        mmm = MMM(
            adstock=GeometricAdstock(l_max=8),
            saturation=LogisticSaturation(),
            date_column="date_week",
            channel_columns=["x1", "x2"],
            control_columns=[
                "event_1",
                "event_2",
                "t",
            ],
            yearly_seasonality=2,
        )

        # Incorporate into MLflow workflow

        mlflow.set_experiment("MMM Experiment")

        with mlflow.start_run():
            idata = mmm.fit(X, y)
            posterior_preds = mmm.sample_posterior_predictive(X)

            # Additional specific logging
            fig, _ = mmm.plot.contributions_over_time(var=["channel_contribution"])
            mlflow.log_figure(fig, "components.png")

    Autologging for a PyMC-Marketing CLV model:

    .. code-block:: python

        import pandas as pd

        import mlflow

        from pymc_marketing.clv import BetaGeoModel
        from pymc_marketing.paths import data_dir

        import pymc_marketing.mlflow

        pymc_marketing.mlflow.autolog(log_clv=True)

        mlflow.set_experiment("CLV Experiment")

        file_path = data_dir / "clv_quickstart.csv"
        data = pd.read_csv(file_path)
        data["customer_id"] = data.index

        model = BetaGeoModel()

        with mlflow.start_run():
            model.fit(data=data)

        with mlflow.start_run():
            model.fit(data=data, method="map")

    Autologging for a PyMC-Marketing Bass model:

    .. code-block:: python

        import numpy as np

        import mlflow

        from pymc_extras.prior import Prior

        from pymc_marketing.bass import BassModel

        import pymc_marketing.mlflow

        pymc_marketing.mlflow.autolog(log_bass=True)

        mlflow.set_experiment("Bass Experiment")

        adoption = np.array([10, 25, 50, 80, 100, 90, 60, 35, 20, 10])

        # Positive prior on the market size m keeps the Poisson rate valid
        model_config = {
            "m": Prior("Normal", mu=500, sigma=100),
        }

        model = BassModel(model_config=model_config)

        with mlflow.start_run():
            idata = model.fit(data=adoption)

    """
    idata_artifact = _idata_artifact_name(idata_format)
    arviz_summary_kwargs = arviz_summary_kwargs or {}

    def patch_sample(sample: Callable) -> Callable:
        @wraps(sample)
        def new_sample(*args, **kwargs):
            log_versions()

            model = pm.modelcontext(kwargs.get("model"))

            mlflow.log_param("nuts_sampler", kwargs.get("nuts_sampler", "pymc"))

            if log_model_info:
                log_model_derived_info(model)

            idata = sample(*args, **kwargs)
            _attach_run_id(idata)

            # Align with the default values in pymc.sample
            tune = kwargs.get("tune", 1000)

            if log_sampler_info:
                log_sample_diagnostics(idata, tune=tune)
                log_arviz_summary(
                    idata,
                    "summary.html",
                    var_names=summary_var_names,
                    **arviz_summary_kwargs,
                )

            if log_metadata_info:
                log_metadata(model=model, idata=idata)

            return idata

        logged: Callable = new_sample
        if sample_error_file:
            logged = log_error(logged, sample_error_file)

        @wraps(sample)
        def dispatch(*args, **kwargs):
            # Outermost layer, so a disabled integration skips error logging too.
            if autologging_is_disabled(FLAVOR_NAME):
                return sample(*args, **kwargs)
            return logged(*args, **kwargs)

        return _autolog_wrapper(dispatch)

    pm.sample = patch_sample(_without_autolog_wrappers(pm.sample))

    def patch_find_MAP(find_MAP):
        @wraps(find_MAP)
        def new_find_MAP(*args, **kwargs):
            if autologging_is_disabled(FLAVOR_NAME):
                return find_MAP(*args, **kwargs)
            model = pm.modelcontext(kwargs.get("model"))

            if log_model_info:
                log_model_derived_info(model)

            return find_MAP(*args, **kwargs)

        return _autolog_wrapper(new_find_MAP)

    pm.find_MAP = patch_find_MAP(_without_autolog_wrappers(pm.find_MAP))

    def patch_mmm_fit(fit: Callable) -> Callable:
        @wraps(fit)
        def new_fit(self, *args, **kwargs):
            if autologging_is_disabled(FLAVOR_NAME):
                return fit(self, *args, **kwargs)
            log_mmm_configuration(self)

            idata = fit(self, *args, **kwargs)
            _attach_run_id(idata)

            log_inference_data(idata, save_file=idata_artifact)

            return idata

        return _autolog_wrapper(new_fit)

    # Unwrap even when not re-patching, so autolog(log_mmm=False) removes an earlier patch.
    MMM.fit = _without_autolog_wrappers(MMM.fit)
    if log_mmm:
        MMM.fit = patch_mmm_fit(MMM.fit)

    def patch_clv_fit(fit):
        @wraps(fit)
        def new_fit(self, data=None, method: str = "mcmc", **kwargs):
            if autologging_is_disabled(FLAVOR_NAME):
                return fit(self, data=data, method=method, **kwargs)
            mlflow.log_param("model_type", self._model_type)
            mlflow.log_param(
                "fit_method",
                method,
            )
            idata = fit(self, data=data, method=method, **kwargs)
            mlflow.log_params(
                idata.attrs,
            )
            _attach_run_id(idata)
            log_inference_data(idata, save_file=idata_artifact)

            return idata

        return _autolog_wrapper(new_fit)

    CLVModel.fit = _without_autolog_wrappers(CLVModel.fit)
    if log_clv:
        CLVModel.fit = patch_clv_fit(CLVModel.fit)

    def patch_bass_fit(fit: Callable) -> Callable:
        @wraps(fit)
        def new_fit(self, *args, **kwargs):
            if autologging_is_disabled(FLAVOR_NAME):
                return fit(self, *args, **kwargs)
            log_bass_configuration(self)

            idata = fit(self, *args, **kwargs)
            _attach_run_id(idata)

            log_inference_data(idata, save_file=idata_artifact)

            return idata

        return _autolog_wrapper(new_fit)

    BassModel.fit = _without_autolog_wrappers(BassModel.fit)  # type: ignore[method-assign]
    if log_bass:
        BassModel.fit = patch_bass_fit(BassModel.fit)  # type: ignore[method-assign]
