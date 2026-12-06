"""The load of an engine provider from its reference in the configuration file (DESIGN, section 5.2).

The section engines of the configuration file gives the provider of each engine name. The code
uses no engine name.
"""
from __future__ import annotations

import importlib

from gustaw_audio_service.worker.engine import EngineProvider

# The separator of the module and the class in a reference: "<module>:<class>".
REFERENCE_SEPARATOR: str = ":"


class ProviderError(Exception):
    """A provider reference does not give a subclass of EngineProvider."""


def load_provider(reference: str) -> type[EngineProvider]:
    """Import the module of the reference "<module>:<class>" and return the class.

    Raise ProviderError for a reference with no separator, a module that does not import, a
    missing class, or a class that is not a concrete subclass of EngineProvider.
    """
    module_name, separator, class_name = reference.partition(REFERENCE_SEPARATOR)
    if not separator or not module_name or not class_name:
        raise ProviderError(f"{reference!r}: expected <module>{REFERENCE_SEPARATOR}<class>")
    try:
        module = importlib.import_module(module_name)
    except ImportError as error:
        raise ProviderError(f"{reference!r}: the module does not import: {error}") from error
    value: object = getattr(module, class_name, None)
    if not isinstance(value, type) or not issubclass(value, EngineProvider):
        raise ProviderError(f"{reference!r}: not a subclass of EngineProvider")
    if getattr(value, "__abstractmethods__", None):
        raise ProviderError(f"{reference!r}: an abstract class")
    return value
