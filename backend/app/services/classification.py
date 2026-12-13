"""Adapter around the frozen engine; heavyweight imports occur only at startup."""
from typing import Protocol

from ai_engine.inference.schemas import Prediction
from backend.app.core.settings import Settings

MAX_UPLOAD_BYTES = 20 * 1024 * 1024


class InvalidUpload(ValueError):
    """Client input rejected by the inference engine."""


class Classifier(Protocol):
    def predict(self, data: bytes, explain: bool = False) -> Prediction: ...


def load_classifier(settings: Settings) -> Classifier:
    from ai_engine.inference.engine import InferenceEngine, InvalidDocument

    engine = InferenceEngine.from_artifacts(settings.artifacts, settings.device)

    class EngineAdapter:
        def predict(self, data: bytes, explain: bool = False) -> Prediction:
            try:
                return engine.predict(data, explain=explain)
            except InvalidDocument as exc:
                raise InvalidUpload(str(exc)) from exc

    return EngineAdapter()
