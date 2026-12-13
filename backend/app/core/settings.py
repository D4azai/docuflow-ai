"""Local development settings. Classification is disabled unless explicitly enabled."""
import os
from dataclasses import dataclass, field
from pathlib import Path


@dataclass(frozen=True)
class Settings:
    inference_enabled: bool = False
    artifacts: Path = Path("artifacts")
    device: str = "auto"
    allowed_origins: tuple[str, ...] = ("http://localhost:3000",)

    supabase_enabled: bool = False
    supabase_url: str = ""
    supabase_publishable_key: str = field(default="", repr=False)
    supabase_secret_key: str = field(default="", repr=False)

    @classmethod
    def from_env(cls):
        return cls(
            supabase_enabled=os.getenv("DOCUFLOW_ENABLE_SUPABASE", "0") == "1",
            supabase_url=os.getenv("SUPABASE_URL", ""),
            supabase_publishable_key=os.getenv("SUPABASE_PUBLISHABLE_KEY", ""),
            supabase_secret_key=os.getenv("SUPABASE_SECRET_KEY", ""),
            inference_enabled=os.getenv("DOCUFLOW_ENABLE_INFERENCE", "0") == "1",
            artifacts=Path(os.getenv("DOCUFLOW_ARTIFACTS_DIR", "artifacts")),
            device=os.getenv("DOCUFLOW_DEVICE", "auto"),
            allowed_origins=tuple(
                origin.strip()
                for origin in os.getenv("DOCUFLOW_ALLOWED_ORIGINS", "http://localhost:3000").split(",")
                if origin.strip()
            ),
        )
