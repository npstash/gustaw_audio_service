"""The engine providers by the engine name of the configuration (DESIGN, section 5.2)."""
from __future__ import annotations

from collections.abc import Mapping

from gustaw_audio_service.worker.engine import EngineFactory
from gustaw_audio_service.worker.parakeet import ParakeetProvider
from gustaw_audio_service.worker.whisper import WhisperProvider

# Add a provider here with its engine name of config.ENGINES.
ENGINE_PROVIDERS: Mapping[str, EngineFactory] = {
    "whisper": WhisperProvider,
    "parakeet": ParakeetProvider,
}


class UnknownEngineError(Exception):
    """No engine provider has the engine name."""


def engine_factory(engine: str, registry: Mapping[str, EngineFactory] = ENGINE_PROVIDERS) -> EngineFactory:
    """Return the factory of the engine provider with the name engine."""
    factory = registry.get(engine)
    if factory is None:
        raise UnknownEngineError(f"no engine provider for the engine {engine!r}; known: {sorted(registry)}")
    return factory
