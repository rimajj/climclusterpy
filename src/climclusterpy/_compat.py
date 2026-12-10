"""Former argument names that keep working for a while, with a warning naming the new one."""

from __future__ import annotations

import functools
import warnings

__all__ = ["renamed_arguments"]


def renamed_arguments(**renames: str):
    """Accept the old keyword names of ``function`` as deprecated spellings of the new ones.

    ``@renamed_arguments(features_df="features")`` lets ``f(features_df=x)`` run as
    ``f(features=x)`` with a :class:`DeprecationWarning` that names the new argument. Giving
    both names is a :class:`TypeError`. Positional calls are not affected (the position of a
    renamed argument does not change). The mapping is kept on the wrapper as
    ``__renamed_arguments__`` so that tests and the documentation can list it.
    """

    def decorate(function):
        name = function.__name__

        @functools.wraps(function)
        def wrapper(*args, **kwargs):
            for old, new in renames.items():
                if old not in kwargs:
                    continue
                if new in kwargs:
                    raise TypeError(
                        f"{name}() got both {new}= and its deprecated former name {old}=; "
                        f"pass {new}= only."
                    )
                warnings.warn(
                    f"{name}({old}=...) is deprecated and will be removed in a later release; "
                    f"use {new}=... (same meaning).",
                    DeprecationWarning,
                    stacklevel=2,
                )
                kwargs[new] = kwargs.pop(old)
            return function(*args, **kwargs)

        wrapper.__renamed_arguments__ = {
            **getattr(function, "__renamed_arguments__", {}),
            **renames,
        }
        return wrapper

    return decorate
