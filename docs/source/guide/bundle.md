# Model persistence

Save a `pm.Model` to a bundle and get it back. This covers `pymc_marketing.bundle`,
which stores the Model as built; for a builder class such as `MMM`, use
`ModelIO.save` / `ModelIO.load`, which call your class again.

A bundle is a directory holding `manifest.json` (version pins, a fingerprint,
a reference logp, free-form metadata) and `model.cloudpickle` (the Model),
plus an optional data file when you embed inference data:

```text
model/
  manifest.json       version pins, fingerprint, reference logp, metadata
  model.cloudpickle   the Model itself, pickled
  data.zarr           only if you embedded data, and only the groups named
```

```python
from pymc_marketing.bundle import audit, load, load_model, save_model

report = audit(model)  # dry run, writes nothing
if report.ok:
    path = save_model(model, "runs/42/model")

model = load_model(path)
bundle = load(path)
bundle.validate()  # recompiles logp and compares against the recorded value
```

The manifest is plain JSON, readable without importing anything, and its key
set is a contract: adding a key is minor, removing or renaming one requires a
`schema_version` bump.

## Writing it anywhere else

`save_model` writes a local directory, which is the common case. The two steps
are public, so the same bundle can be written anywhere without giving up `load`
or `validate`:

```python
import json
import fsspec  # your dependency, not ours

from pymc_marketing.bundle import ModelBundle, build_manifest, serialize_model

fs = fsspec.filesystem("s3")  # needs s3fs, also yours

manifest = build_manifest(model, idata="s3://bucket/runs/42/run.zarr")
blob = serialize_model(model)

fs.pipe_file(
    "s3://bucket/runs/42/model/manifest.json", json.dumps(manifest).encode()
)
fs.pipe_file("s3://bucket/runs/42/model/model.cloudpickle", blob)

# and back, from wherever you keep it
bundle = ModelBundle.from_parts(
    json.loads(fs.cat("s3://bucket/runs/42/model/manifest.json")),
    fs.cat("s3://bucket/runs/42/model/model.cloudpickle"),
)
bundle.validate()
```

Any object with the methods you need will do, not just fsspec: a database
cursor, an HTTP client, a `tarfile`.

## Serving: compile the prediction function once at startup

You often want the prediction function rather than the model. A bundle stores
the model, so compile it once on load. `pm.sample`'s posterior predictive
already does this through `pymc.sampling.compile_forward_sampling_function`,
which is public, and reusing it keeps your graph identical to the one you
validated:

```python
from pymc.sampling import compile_forward_sampling_function
from pymc.util import point_wrapper

# it returns (function, volatile_rvs), so unpack before wrapping
core, _volatile = compile_forward_sampling_function(
    outputs=[model["y"]],  # symbolic, not pm.draw(...)
    vars_in_trace=["a"],  # the names you supply per call
    basic_rvs=model.basic_RVs,
    model=model,
    random_seed=1,
)
predict = point_wrapper(core)
predict(a=draws)
```

**Call it once at startup, not on the request path.** The first call is much
more expensive than the ones after it, and by how much depends on your backend
and whether its on-disk cache is warm. Unpickling and compiling are cheap next
to that first predict: it is the call that fills the cache, and it is seconds
cold against milliseconds warm, while every request after it is a fraction of a
millisecond. The startup cost moves with the backend; the steady-state cost does
not. Measure the startup cost for your own model rather than trusting anyone's
numbers, including these.

What does *not* vary is that the cost is paid once, not per bundle. A second
model compiled in the same process reuses the warm caches, so a service holding
several bundles pays the startup cost once at boot rather than once per model.

You *can* pickle the compiled function instead, and it round-trips across
processes. It is still the wrong thing to persist here, for three reasons. It
ties the artifact to the pytensor that linked it rather than merely imported it.
Its pickled `Generator` is its own, so the draw sequence does not continue
from the model's. And you get back a callable, not a `pm.Model`, so you cannot
refit or change the predictive. Persisting the model costs one recompile and
keeps all of that.
