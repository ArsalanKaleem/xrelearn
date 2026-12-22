"""XRelearn: test whether LLM unlearning holds across languages and scripts.

Data and metrics need only numpy; scoring a model (`xrelearn.score`) needs the
`score` extra (torch, transformers):  pip install "xrelearn[score]"
"""

__version__ = "0.1.0"

from . import data, metrics, routes  # noqa: E402,F401

__all__ = ["data", "metrics", "routes", "__version__"]
