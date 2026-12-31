# Guidelines for Contributing

PyMC-Marketing welcomes contributions from interested individuals or groups. These guidelines are provided to give potential contributors information to make their contribution compliant with the conventions of the PyMC-Marketing project, and maximize the probability of such contributions to be merged as quickly and efficiently as possible. Contributors need not be experts, but should be interested in the project, willing to learn, and share knowledge.

There are 4 main ways of contributing to the PyMC-Marketing project (in ascending order of difficulty or scope):

1. Submitting issues related to bugs or desired enhancements.
2. Contributing or improving the documentation (docs) or examples.
3. Fixing outstanding issues (bugs) with the existing codebase. They range from low-level software bugs to higher-level design problems.
4. Adding new or improved functionality to the existing codebase.

Items 2-4 require setting up a local development environment, see [Local development steps](#Contributing-code-via-pull-requests) for more information. A first pull request also needs a maintainer assignment. See [First pull requests](#first-pull-requests).

## Opening issues
We appreciate being notified of problems with the existing PyMC-Marketing code. We prefer that issues be filed the on [Github Issue Tracker](https://github.com/pymc-labs/pymc-marketing/issues), rather than on social media or by direct email to the developers.

Please verify that your issue is not being currently addressed by other issues or pull requests by using the GitHub search tool to look for key words in the project issue tracker.

## Contributing code via pull requests

Anyone may open an issue. A pull request is a review obligation, so we accept a first pull request for review when a maintainer has assigned that author to an issue in this repository that the pull request fixes. The automatic check labels other first pull requests; it does not close them. See [First pull requests](#first-pull-requests).

Commenting "I will take this" is not an assignment. Opening an issue and a pull request together is not an assignment. Organization members, collaborators, owners, and authors who already have a merged pull request here are not gated by that automatic check. The preferred workflow is still to fork the repository, clone it, and develop on a feature branch.

For more instructions see the [Pull request checklist](#pull-request-checklist).

### First pull requests

This is the policy enforced by [`.github/workflows/first-pr-assignment.yml`](./.github/workflows/first-pr-assignment.yml). It applies when the pull request API reports `author_association` as `FIRST_TIMER`, `FIRST_TIME_CONTRIBUTOR`, or `NONE`: no commit of theirs has been merged to this repository yet. A member token sees the first two values for a new author. The workflow token sees `NONE` for those authors, and it still sees `MEMBER`, `OWNER`, `COLLABORATOR`, or `CONTRIBUTOR` for everyone else. The check uses the value that token gets. It is an automation hook, not a judgment of the person or the change.

- Anyone may open an issue.
- A first pull request is in good standing only when its author is an assignee of an issue in this repository that the pull request fixes. Being the issue author, or having commented, is not an assignment. Comment on the issue you want to work on, and wait for a maintainer to assign you. GitHub allows assigning anyone who has commented on the issue.
- "Fixes" means a GitHub closing reference, not a bare `#123`. Use a closing keyword in the pull request description or in a commit message: `close`, `closes`, `closed`, `fix`, `fixes`, `fixed`, `resolve`, `resolves`, or `resolved`, followed by an issue reference such as `Fixes #123`. A keyword in the title alone does not count. A bare `#123` does not count. An issue in another repository does not count.
- The check passes if any closing issue in this repository lists the pull request author as an assignee. The login comparison is case-insensitive.
- The check does not apply to organization members, collaborators, owners, existing contributors, or bots. After one merged pull request, GitHub records the author as `CONTRIBUTOR` and this automatic check stops. That is a known limit. Later unsolicited pull requests are still not the desired path: comment on the issue and wait for an assignment.
- The check does not close the pull request. A real fix can arrive without the assignment. The pull request is labeled `spam?`. That label is a triage flag, not a rejection and not a claim that the author or the change is spam. A maintainer may still review it, and removes the label by hand. The workflow does not remove the label when an assignment is added later.

The rule exists to keep maintainer time for work that was asked for, rather than a flood of unsolicited pull requests. An issue comment of "do not start" is cheap. A pull request runs CI, and closing it has a social cost. We want that decision recorded before the pull request exists.

## Local development steps

1. If you have not already done so, fork the [project repository](https://github.com/pymc-labs/pymc-marketing) by clicking on the 'Fork' button near the top right of the main repository page. This creates a copy of the code under your GitHub user account.

1. Clone your fork of the `pymc-marketing` repo from your GitHub account to your local disk, and add the base repository as a remote:

    ```bash
    git clone git@github.com:<your GitHub handle>/pymc-marketing.git
    cd pymc-marketing
    git remote add upstream git@github.com:pymc-labs/pymc-marketing.git
    ```

    Some example notebooks load a fitted model stored with [Git LFS](https://git-lfs.com). Install Git LFS and run `git lfs install` once; clones made after that download the file automatically. In a clone made before that, also run `git lfs pull`. Without Git LFS you get a small pointer file in place of `docs/source/notebooks/mmm/multidimensional_model.nc`, and the notebooks that load it fail.

1. Create a feature branch (e.g. `my-feature`) to hold your development changes:

   ```bash
   git checkout -b my-feature
   ```

   Always use a feature branch. It's good practice to never routinely work on the `main` branch of any repository.

1. Create a dedicated development environment from the file present in the repo:

    ```bash
    uv sync
    ```

    This will create a virtual environment and install the package in editable mode with all dependencies.

    Set [pre-commit hooks](https://pre-commit.com/). First install the pre-commit package (either `pip install pre-commit`, see the package's installation instructions). Alternatively you can run `make check_lint` which will install the `pre-commit` package. Then run this to set up the git hook scripts:

    ```bash
    pre-commit install
    ```

1. You can then work on your changes locally, in your feature branch. Add changed files using `git add` and then `git commit` files:

   ```bash
   git add modified_files
   git commit -m "Message summarizing commit changes"
   ```

   to record your changes locally.
   After committing, it is a good idea to sync with the base repository in case there have been any changes:

   ```bash
   git fetch upstream
   git rebase upstream/main
   ```

   Then push the changes to your GitHub account with:

   ```bash
   git push -u origin my-feature
   ```

1. [Optionally] Build the docs locally. If you have changed any of the documentation, you can build it locally to check that it looks as expected.

    ```bash
    make html
    ```

    To delete all intermediate files and cached content and build the docs from scratch, run `make cleandocs` before `make html`

1. Before you submit a Pull request, follow the [Pull request checklist](#pull-request-checklist).

1. Finally, to submit a pull request, go to the GitHub web page of your fork of the PyMC-Marketing repo. Click the 'Pull request' button to send your changes to the project's maintainers for review. This will send an email to the committers.

## Pull request checklist

We recommend that your contribution complies with the following guidelines before you submit a pull request:

- If your pull request addresses an issue, please use the pull request title to describe the issue and mention the issue number in the pull request description. This will make sure a link back to the original issue is created.

- All public methods must have informative docstrings with sample usage when appropriate.

- To indicate a work in progress please mark the PR as `draft`. Drafts may be useful to (1) indicate you are working on something to avoid duplicated work, (2) request broad review of functionality or API, or (3) seek collaborators.

- All other tests pass when everything is rebuilt from scratch.

- When adding additional functionality, either edit an existing example, or create a new example (typically in the form of a Jupyter Notebook) in the `pymc-marketing/docs/source/mmm` or `pymc-marketing/docs/source/clv` folders. Have a look at other examples for reference. Examples should demonstrate why the new functionality is useful in practice.

- Documentation and high-coverage tests are necessary for enhancements to be accepted.

- Documentation follows [NumPy style guide](https://numpydoc.readthedocs.io/en/latest/format.html)

- Names that more than one place in the library has to agree on are `Final` constants in the `pymc_marketing/names/` package: `__init__.py` for the names all models share, and `mmm.py`, `clv.py`, `customer_choice.py`, `bass.py` and `conversion.py` for each model package. This covers model variables, dimensions, fixed DataFrame columns, InferenceData groups, `idata.attrs` keys and serialization keys such as `__type__`, when one place creates the name and another reads it back, or when several modules create it. Add such a name to the names module and use the constant instead of the string literal, so that `mypy` catches a typo. A name stays a literal when a single place uses it, when the user chooses it (including the default of such a parameter), when it is a `model_config` key or a math-symbol parameter, or when it is an `idata.attrs` copy of an `__init__` parameter that only the model's own `create_idata_attrs` and `attrs_to_init_kwargs` use. The `validate-names` pre-commit hook checks these rules: a value from a names module that is typed by hand fails unless `scripts/validate_names.py` lists it for that file in `ALLOWED` with a reason and the number of such literals in the file, and so does a names constant in a function without type annotations. The shared names (`id`, `version`, `model_type`, `model_config`, `sampler_config`, `fit_data`, `__type__` and the other values in `names/__init__.py`) are checked in every file of the package, so a literal with one of these strings needs an `ALLOWED` entry even when it means something else there. Tests keep the literal strings, and `tests/test_names.py` pins every value: a changed value fails there and shows the breaking change.

- Run any of the pre-existing examples in `pymc-marketing/docs/source/*` that contain analyses that would be affected by your changes to ensure that nothing breaks. This is a useful opportunity to not only check your work for bugs that might not be revealed by unit test, but also to show how your contribution improves PyMC-Marketing for end users.

- Your code passes linting tests. Run the line below to check linting errors:

  ```bash
  make check_lint
  ```
- If you want to fix linting errors automatically, run

  ```bash
  make lint
  ```

- To run tests:

    ```bash
    make test
    ```

- To check code style:

    ```bash
    make check_format
    ```

- To fix code style automatically:

    ```bash
    make format
    ```

## AI-assisted documentation

When creating or editing documentation, use the [docs skill](.agents/skills/docs/SKILL.md), including its code and output visibility policy for new and edited notebooks.
The skill is stored once in `.agents/skills/`, which Codex and Cursor discover directly; `.claude/skills/docs` is a relative symlink to the same directory for Claude Code.
Update the canonical skill when changing this policy so all three agents use the same instructions.
Existing unrelated skills keep their current locations.

## Dependency drift

A dependency can remove an API at any time, breaking every released version whose ranges admit it, with nothing in the repo's own CI to notice: the test suite runs in the locked environment. [`.github/workflows/dependency-drift.yml`](.github/workflows/dependency-drift.yml) reproduces the user scenario on a daily schedule: a fresh venv installs the latest PyPI release with dependencies resolved against today's index and imports it. A failure opens (or comments on) the drift issue; the fix lands on main, then ships in the next release. Keep dependency ranges loose and react with narrow exclusions (`!=`) only once a broken version is known.

## Releasing

Release cuts are maintainer work. The PyPI publish is fully automated from the GitHub release; the manual parts are the version bump and making sure the generated release notes classify each merged pull request correctly.

### 1. Audit pull request labels for the notes

Release notes are generated from pull request labels, using the categories configured in [`.github/release.yml`](.github/release.yml) (`major`, `deprecation`, `enhancement`, `bug`, `docs`, everything else under Maintenance; `no releasenotes` is excluded). Labels are read at generation time, so merged pull requests can still be relabeled before a release is cut.

Before cutting:

1. List the pull requests merged since the previous tag, for example from `git log --oneline <previous-tag>..origin/main`.
2. Fix clear misclassifications: `feat` titles without `enhancement`, `fix` titles without `bug`, `docs` titles without `docs`. A pull request with labels from several categories appears under the first matching category in `.github/release.yml`, so check that landing spot is the intended one.
3. Keep `no releasenotes` for dependency bumps, CI and other maintenance pull requests that should not appear in the notes. User-facing features and documentation should not carry it.

### 2. Open the version bump pull request

Branch from `main` as `bump-version-X.Y.Z`, for example `bump-version-1.6.0`. It changes exactly two files:

- `pymc_marketing/version.py`: set `__version__` to the new version. This is the only place the version is defined; the build reads it dynamically, so the bump alone does not change `uv.lock`.
- `uv.lock`: relock with `uv lock --upgrade` so the lockfile pins the latest versions compatible with `pyproject.toml`, then confirm `uv lock --check` passes. Use a current `uv` (for example `uvx uv@latest lock --upgrade`): an older `uv` can generate different resolution markers in the lockfile than CI resolves with.

The pull request is titled `Bump version to X.Y.Z` and its body lists the dependency changes from the relock (package, previous version, new version), collapsed in a `<details>` block when the list is long. Label it `no releasenotes` plus `bump-minor` or `bump-patch`, matching the bump. Because the relock moves dependencies, let the full CI run, notebooks included, before merging.

### 3. Dry run the release notes

Preview the generated notes without creating anything, pointing `tag_name` at the next version and `target_commitish` at the current `main`:

```bash
gh api repos/pymc-labs/pymc-marketing/releases/generate-notes \
  -f tag_name=1.6.0 \
  -f previous_tag_name=1.5.0 \
  -f target_commitish="$(git rev-parse origin/main)"
```

Check the category counts and that the pull requests you relabeled land where intended. Fix labels and repeat if needed. The `target_commitish` can be the bump commit: the bump pull request itself is excluded by its `no releasenotes` label, so the preview matches what the real release will contain.

### 4. Create the release

Verify `origin/main` is at the bump commit and the new tag does not exist yet, then create the release, tagged at that commit:

```bash
gh release create 1.6.0 \
  --target "$(git rev-parse origin/main)" \
  --title "1.6.0" \
  --generate-notes \
  --notes-start-tag 1.5.0
```

Diff the created release body against the dry run (`gh release view 1.6.0 --json body`) to confirm they match. Publishing the release triggers [`.github/workflows/pypi.yml`](.github/workflows/pypi.yml): it builds the source distribution and wheel, checks that both install and import with the tag's version number, uploads to test PyPI, verifies the install from there, and then publishes to PyPI from the `release` environment. Watch that workflow run to completion and confirm the new version on [PyPI](https://pypi.org/project/pymc-marketing/).

The final `upload release to PyPI` job always pauses in `waiting` until a manual approval: the `release` environment lists a set of required reviewers (currently williambdean, ricardoV94, twiecki, maresb and juanitorduz; self-review allowed), and any one of them approving the deployment lets the upload proceed. In the run page the approval appears under the job as a review-deployments prompt; from the CLI it is a `POST /repos/pymc-labs/pymc-marketing/actions/runs/<run-id>/pending_deployments` call with the environment id and `state=approved`. The run is not stuck when you see `waiting` there; it is the documented gate.

### Conda-forge packages

Conda users do not get packages from this repository. Two conda-forge feedstocks track the PyPI releases instead:

- [`conda-forge/pymc-marketing-feedstock`](https://github.com/conda-forge/pymc-marketing-feedstock): packages `pymc-marketing` from the PyPI sdist (single noarch output, core run requirements only; the `dag`, `pie`, `var` and `zarr` extras are not packaged).
- [`conda-forge/pymc-feedstock`](https://github.com/conda-forge/pymc-feedstock): packages PyMC itself as `pymc-base` plus a `pymc` metapackage, and is a dependency of the marketing recipe, so its version constrains what conda can solve.

Neither feedstock needs action at PyPI release time. The conda-forge bot polls PyPI for new releases matching each recipe's source, and opens a version-update pull request that bumps the version and source hash, resets the build number to 0, and proposes updated run requirements (via grayskull). A feedstock maintainer reviews those pins, hand-syncs any drift on the bot branch, and merges; the package uploads to the channel a few minutes after the merge.

```mermaid
flowchart LR
    A[GitHub release published] --> B[PyPI sdist and wheel]
    B --> C[Autotick bot detects the new version]
    C --> D[Bot PR on the feedstock]
    D --> E[Maintainer reviews and syncs pins]
    E --> F{CI green?}
    F -->|no| E
    F -->|yes| G[Merge feedstock PR]
    G --> H[conda-forge upload]
    H --> I["conda install"]
```

Observed timeline (pymc-marketing 1.x on conda-forge; see the feedstock pull request history for the raw timestamps):

| Stage | Typical | Range observed |
|---|---|---|
| PyPI release to bot PR | a few hours | 0.9h to 10h (1.0.0 took 19h) |
| Bot PR to merge | same day, when a maintainer is watching | 39 minutes to 13 days; this is almost all of the variance |
| Merge to channel upload | minutes | 2 to 8 minutes |
| PyPI release to `conda install` | roughly half a day to two days | 4h49m (1.4.0) to 13 days (1.3.0); 1.6.0 took 12h30m end to end |

Build time is never the bottleneck: both recipes are noarch, a single CI job produces the package for every platform, and it passes in about two minutes. If a bot pull request has not appeared within about 48 hours of a PyPI release, check the [conda-forge status page](https://conda-forge.org/status/) and the feedstock's open pull requests (the bot stops opening version PRs at three or more open ones), or open a "@conda-forge-admin, please update version" issue on the feedstock, which usually produces the pull request within the hour. One more maintainer check after merging: version caps in `requires_dist` can silently exclude same-week upstream releases from conda solves. For example, 1.6.0 caps `pymc >=6.4.0,<6.5.0`, so conda paired it with pymc 6.4.x even though pymc 6.5.0 was already on the channel.

## Translations

### For translators
To kick off translations for the website we are going to start without any cloud-based
collaborative translation service. This means translating will be similar to
code contributions, people will open a PR adding the translations to the `.po` files
inside `/locales/es/LC_MESSAGES`. PO files can be edited as raw text or with an
editor designed for translating like [Poedit](https://poedit.net/).


### For language coordinators/release managers
To keep the workflow simple, we will only update the translatable sources every now and then.
One option is to do that with every release, another option is doing it every now and then
on a different cadence.

The steps to follow to update the translatable sources are:

1. Generate the updated translatable messages with Sphinx. This is similar to building
   the website (also take more or less as long) but it generates a different kind of
   output: `.pot` files which are a template for the language specific `.po` files
   we'll generate later.

   ```bash
   sphinx-build docs/source docs/gettext -b gettext
   ```
1. Update the Spanish `.po` files

   ```bash
   sphinx-intl update -p docs/gettext -l es --locale-dir locales
   ```

### Translated build preview

To build the docs in a different language:

```bash
sphinx-build docs/source docs/build -b html -D language=es
```

## Overview of the MMM codebase

Packages

![](docs/source/uml/packages_mmm.png)

Classes

![](docs/source/uml/classes_mmm.png)

## Overview of the CLV codebase

Packages

![](docs/source/uml/packages_clv.png)

Classes

![](docs/source/uml/classes_clv.png)

## Overview of the customer choice codebase

Packages

![](docs/source/uml/packages_customer_choice.png)

Classes

![](docs/source/uml/classes_customer_choice.png)

## 2025 CLV Roadmap

![](docs/source/_static/clv_roadmap_2025.png)

Review [task prioritization YAML](scripts/roadmaps/clv_tasks_priority.yaml) and open repo
[issues](https://github.com/pymc-labs/pymc-marketing/issues?q=is%3Aissue%20state%3Aopen%20label%3ACLV) to work on.

---

This guide takes some inspiration from the [Bambi guide to contributing](https://github.com/bambinos/bambi/blob/main/CONTRIBUTING.md)
