"""fm_likelihood: exact action log-likelihood for flow-matching policies.

The top-level import must work without lerobot installed. Model adapters live in
``fm_likelihood.adapters`` and import their heavy dependencies lazily.
"""

from fm_likelihood.core import likelihood_integrate, log_standard_normal
from fm_likelihood.divergence import exact_trace, hutchinson, make_probes

__version__ = "0.1.0"

__all__ = [
    "likelihood_integrate",
    "log_standard_normal",
    "hutchinson",
    "exact_trace",
    "make_probes",
    "__version__",
]
