{# Members that should not be enumerated in either Methods or Attributes
   because they are inherited from third-party base classes whose docstrings
   trigger noisy docutils/numpydoc warnings, or because autodoc cannot
   introspect their signatures.

   - str.* methods (maketrans / translate / format / format_map etc.) leak
     in via StrEnum subclasses (ConvMode, WeibullType, CovFunc,
     PeriodicCovFunc, LinkFunction); autodoc cannot format their overloaded
     C-level signatures. Python 3.14 adds count / endswith / find / index /
     rfind / rindex / startswith to that set.
   - rv_op on PyMC Distribution subclasses is a classmethod descriptor;
     autodoc raises 'list assignment index out of range' on its signature
     and 'failed to import object' on its attribute reference.
   - pydantic.BaseModel.* methods leak in via the many Field-based config
     classes (HSGPBase, BassPriors, etc.); their pydantic-side docstrings
     have malformed RST (Definition list / Block quote without trailing
     blank line) which inflates our docs warnings ~16x via inheritance.
   - mlflow.pyfunc.model.PythonModel.* methods leak in via PyFuncModel
     wrappers in mlflow.py; same problem as pydantic.
   - pydantic.BaseModel.model_fields / model_fields_set / model_extra /
     model_computed_fields are pydantic internals; since the Attributes
     block registers a stub page per attribute (#3024) they added 136
     pages to the build for nothing. model_config stays: it is a real,
     documented attribute of every ModelBuilder subclass.
   - type attributes (e.g. ConstraintIterationInfo.type) shadow the builtin
     in bare `type[...]` annotation cross-references (#3040): Sphinx's
     Python domain resolves `type` by fuzzy-matching any local `*.type`
     target before falling back to intersphinx, and a second `type`
     attribute triggers a build-breaking ambiguity warning.

   The list is matched by name against the Methods and Attributes of every
   documented class, not only the base classes that motivated each entry: a
   future public member with one of these names is dropped from the docs with
   no warning. #}
{% set excluded_members = [
    "maketrans", "translate", "format", "format_map",
    "encode", "decode", "removeprefix", "removesuffix",
    "count", "endswith", "find", "index", "rfind", "rindex", "startswith",
    "rv_op",
    "model_construct", "model_copy", "model_dump", "model_dump_json",
    "model_validate", "model_validate_json", "model_validate_strings",
    "model_json_schema", "model_post_init", "model_rebuild",
    "model_fields", "model_fields_set", "model_extra", "model_computed_fields",
    "predict_stream", "load_context",
    "type",
] %}
{#- The name-constant classes in the ``pymc_marketing.names`` package hold only
    ``Final`` string attributes. They are listed on the class page instead of
    getting one stub page per attribute (and one for ``__init__``). #}
{% set inline_members = module == "pymc_marketing.names" or module.startswith("pymc_marketing.names.") %}
{{ name | escape | underline}}

.. currentmodule:: {{ module }}

.. autoclass:: {{ objname }}
{%- if inline_members %}
   :members:
   :undoc-members:
   :inherited-members:
{%- endif %}

   {% block methods %}
   {% if methods and not inline_members %}

   .. rubric:: Methods

   .. autosummary::
      :toctree: classmethods

   {% for item in methods %}
   {%- if item not in excluded_members %}
      {{ objname }}.{{ item }}
   {%- endif %}
   {%- endfor %}
   {% endif %}
   {% endblock %}

   {% block attributes %}
   {% if attributes and not inline_members %}
   .. rubric:: Attributes

   .. autosummary::
      :toctree: classattributes

   {% for item in attributes %}
   {%- if item not in excluded_members %}
      {{ objname }}.{{ item }}
   {%- endif %}
   {%- endfor %}
   {% endif %}
   {% endblock %}
