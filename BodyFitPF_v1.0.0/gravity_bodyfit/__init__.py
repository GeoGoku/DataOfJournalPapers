"""BodyFitPF: body-fitted gravity and magnetic integral forward modeling.

Public entry points are imported lazily so command-line drivers can set numerical-library thread counts before importing NumPy.

Author: Tao Chen
Updated: 05-Dec-2026 (documentation and publication preparation).
Copyright (c) 2026 Tao Chen. Distributed under the MIT license.
"""

__version__ = "1.0.0"
__all__ = [
    "gravity",
    "magnetics",
    "magnetics_many",
    "total_field",
    "adaptive_gravity",
    "solve_magnetization",
    "demag_operator",
    "susceptibility",
]


def __getattr__(name):
    # Keep numeric libraries unloaded until an API is actually requested, so
    # command-line experiment modules can configure their thread environment.
    if name in __all__:
        from importlib import import_module

        module = "magnetization" if name in __all__[-3:] else "forward"
        value = getattr(import_module("." + module, __name__), name)
        globals()[name] = value
        return value
    raise AttributeError(name)
