"""Settings: OS environment first, then a local .env, then the defaults below."""

from collections.abc import Mapping
from dataclasses import dataclass, field, fields
from pathlib import Path


@dataclass(frozen=True)
class Config:
    # Each field is read from the env var of the same name in upper case.
    api_key: str = field(default="ollama", repr=False)  # cloud APIs need a real one
    base_url: str = "http://localhost:11434/v1"
    model: str = "qwen3:4b"
    context_window: int = 32768
    reply_reserve: int = 4096
    compact_threshold: float = 0.80
    max_model_calls: int = 15  # per user turn (ADR 0021)
    max_tool_calls: int = 30
    max_wall_seconds: float = 300.0
    llm_timeout: float = 120.0
    docker_image: str = "python:3.11-slim"


def load_config(env: Mapping[str, str], dotenv: Path) -> Config:
    settings = {**read_dotenv(dotenv), **env}
    values = {}
    for f in fields(Config):
        name = f.name.upper()
        if name in settings:
            try:
                values[f.name] = f.type(settings[name])
            except ValueError:
                raise ValueError(
                    f"{name}={settings[name]!r} is not a valid {f.type.__name__}"
                ) from None
    return Config(**values)


def read_dotenv(path: Path) -> dict[str, str]:
    """KEY=VALUE lines; blank lines and # comments skipped, surrounding quotes removed."""
    if not path.is_file():
        return {}
    pairs = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        pairs[key.strip()] = value.strip().strip("\"'")
    return pairs
