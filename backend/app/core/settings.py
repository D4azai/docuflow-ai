"""Local development settings. Classification is disabled unless explicitly enabled."""
import os
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Settings:
    inference_enabled: bool = False
    artifacts: Path = Path("artifacts")
    device: str = "auto"
    allowed_origins: tuple[str, ...] = ("http://localhost:3000",)

    @classmethod
    def from_env(cls):
        return cls(
            inference_enabled=os.getenv("DOCUFLOW_ENABLE_INFERENCE", "0") == "1",
            artifacts=Path(os.getenv("DOCUFLOW_ARTIFACTS_DIR", "artifacts")),
            device=os.getenv("DOCUFLOW_DEVICE", "auto"),
            allowed_origins=tuple(
                origin.strip()
                for origin in os.getenv("DOCUFLOW_ALLOWED_ORIGINS", "http://localhost:3000").split(",")
                if origin.strip()
            ),
        )
