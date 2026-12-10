"""Centralized configuration, privacy boundaries, and provider settings for SWI."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

from dotenv import dotenv_values
from pydantic import BaseModel, Field
from pydantic_settings import BaseSettings, SettingsConfigDict

ProviderName = str
TaskType = Literal["semantic_enrichment", "qa_synthesis", "consistency_check", "explain_report", "embeddings"]
EXPLAIN_MODEL_CHOICES: tuple[str, ...] = ("gemini-3.5-flash-lite", "gemini-3.8-flash")


DEFAULT_IGNORED_DIRS: tuple[str, ...] = (
    ".git",
    ".hg",
    ".svn",
    "node_modules",
    ".venv",
    "venv",
    "env",
    "__pycache__",
    ".pytest_cache",
    ".mypy_cache",
    ".ruff_cache",
    "dist",
    "build",
    "out",
    "target",
    ".next",
    ".nuxt",
    ".tox",
    ".idea",
    ".vscode",
    ".swi",
)

DEFAULT_SECRET_EXACT_NAMES: tuple[str, ...] = (
    ".env",
    ".npmrc",
    ".pypirc",
    ".netrc",
    ".htpasswd",
    "credentials.json",
    "service-account.json",
    "secrets.json",
    "secrets.yaml",
    "secrets.yml",
)

DEFAULT_SECRET_GLOBS: tuple[str, ...] = (
    ".env.*",
    "*.pem",
    "*.key",
    "*.p12",
    "*.pfx",
    "*.jks",
    "*.keystore",
    "id_rsa*",
    "id_ed25519*",
    "id_ecdsa*",
    "*_secret*",
    "*.secret",
    "*credentials*",
)

ALLOWED_ENV_TEMPLATE_NAMES: tuple[str, ...] = (
    ".env.example",
    ".env.template",
    ".env.sample",
)


class PrivacyBoundaryConfig(BaseModel):
    """Defines what SWI is forbidden from reading or transmitting externally."""

    ignored_dirs: list[str] = Field(default_factory=lambda: list(DEFAULT_IGNORED_DIRS))
    secret_exact_names: list[str] = Field(default_factory=lambda: list(DEFAULT_SECRET_EXACT_NAMES))
    secret_globs: list[str] = Field(default_factory=lambda: list(DEFAULT_SECRET_GLOBS))
    allowed_env_templates: list[str] = Field(default_factory=lambda: list(ALLOWED_ENV_TEMPLATE_NAMES))
    custom_exclude_globs: list[str] = Field(default_factory=list)
    max_text_file_bytes: int = 2 * 1024 * 1024  # 2 MiB
    max_binary_doc_bytes: int = 25 * 1024 * 1024  # 25 MiB
    max_llm_context_chars: int = 24_000
    allow_external_llm_transmission: bool = True


class TaskModelSpec(BaseModel):
    """Provider + model choice for a specific reasoning or embedding task."""

    provider: ProviderName = ""
    model: str = ""
    temperature: float = 0.1
    max_tokens: int = 2048


class ModelProviderConfig(BaseModel):
    """Centralized provider configuration; secrets stay in environment or runtime memory."""

    default_provider: ProviderName = "gemini"
    openai_base_url: str = "https://api.openai.com/v1"
    openai_compatible_base_url: str = "http://127.0.0.1:8000/v1"
    anthropic_base_url: str = "https://api.anthropic.com/v1"
    gemini_base_url: str = "https://generativelanguage.googleapis.com"
    ollama_base_url: str = "http://127.0.0.1:11434"
    gemini_thinking_level: Literal["minimal", "low", "medium", "high"] = "low"
    gemini_embedding_model: str = "gemini-embedding-001"
    ollama_embedding_model: str = "nomic-embed-text"
    request_timeout_seconds: float = 60.0
    max_retries: int = 2
    tasks: dict[TaskType, TaskModelSpec] = Field(
        default_factory=lambda: {
            "semantic_enrichment": TaskModelSpec(provider="", model="gemini-3.8-flash"),
            "qa_synthesis": TaskModelSpec(provider="", model="gemini-3.8-flash"),
            "consistency_check": TaskModelSpec(provider="", model="gemini-3.8-flash"),
            "explain_report": TaskModelSpec(provider="gemini", model="gemini-3.5-flash-lite"),
            "embeddings": TaskModelSpec(provider="none", model=""),
        }
    )

    @staticmethod
    def default_model_for(provider: ProviderName, task: TaskType = "qa_synthesis") -> str:
        if task == "embeddings":
            emb_defaults: dict[ProviderName, str] = {
                "none": "",
                "gemini": "gemini-embedding-001",
                "ollama": "nomic-embed-text",
                "openai": "text-embedding-3-small",
            }
            return emb_defaults.get(provider, "")
        if task == "explain_report" and provider == "gemini":
            return "gemini-3.5-flash-lite"
        default_models: dict[ProviderName, str] = {
            "none": "",
            "gemini": "gemini-3.8-flash",
            "openai": "gpt-4o-mini",
            "openai_compatible": "gpt-4o-mini",
            "anthropic": "claude-3-5-haiku-latest",
            "ollama": "qwen3:4b",
        }
        return default_models.get(provider, provider)

    def resolve_task(self, task: TaskType) -> TaskModelSpec:
        spec = self.tasks.get(task)
        if task == "embeddings":
            # Dedicated embedding provider stays separate from reasoning default_provider.
            if spec and spec.provider and spec.provider != "none":
                model = spec.model.strip() or self.default_model_for(spec.provider, task="embeddings")
                return TaskModelSpec(
                    provider=spec.provider,
                    model=model,
                    temperature=spec.temperature,
                    max_tokens=spec.max_tokens,
                )
            return TaskModelSpec(provider="none", model="")

        if task == "explain_report":
            # Explain Mode configuration remains independent from qa_synthesis and semantic_enrichment.
            exp_provider = spec.provider.strip() if spec else "gemini"
            if not exp_provider or exp_provider == "none":
                return TaskModelSpec(provider="none", model="") if exp_provider == "none" else TaskModelSpec(
                    provider="gemini",
                    model=self.default_model_for("gemini", task="explain_report"),
                    temperature=spec.temperature if spec else 0.1,
                    max_tokens=spec.max_tokens if spec else 2048,
                )
            exp_model = (spec.model.strip() if spec else "") or self.default_model_for(exp_provider, task="explain_report")
            return TaskModelSpec(
                provider=exp_provider,
                model=exp_model,
                temperature=spec.temperature if spec else 0.1,
                max_tokens=spec.max_tokens if spec else 2048,
            )

        explicit_provider = spec.provider.strip() if spec else ""
        effective_provider = explicit_provider if explicit_provider else self.default_provider
        if effective_provider == "none":
            return TaskModelSpec(provider="none", model="")

        explicit_model = spec.model.strip() if spec else ""
        # Only reuse spec.model if provider wasn't switched away from Gemini default
        if explicit_model and (explicit_provider or effective_provider == "gemini"):
            model = explicit_model
        else:
            model = self.default_model_for(effective_provider, task=task)

        return TaskModelSpec(
            provider=effective_provider,
            model=model,
            temperature=spec.temperature if spec else 0.1,
            max_tokens=spec.max_tokens if spec else 2048,
        )


class SWISettings(BaseSettings):
    """Top-level SWI application settings loaded from env and defaults."""

    model_config = SettingsConfigDict(env_prefix="SWI_", env_file=".env", extra="ignore")

    data_dir: Path = Field(default_factory=lambda: Path.home() / ".swi")
    db_path: Path | None = None
    host: str = "127.0.0.1"
    port: int = 8420
    background_enrichment_enabled: bool = True
    background_batch_size: int = 12
    privacy: PrivacyBoundaryConfig = Field(default_factory=PrivacyBoundaryConfig)
    providers: ModelProviderConfig = Field(default_factory=ModelProviderConfig)

    def resolved_db_path(self) -> Path:
        if self.db_path is not None:
            return Path(self.db_path)
        return Path(self.data_dir) / "swi.db"


@dataclass
class RuntimeKeyStore:
    """In-memory + env-var secret resolver so API keys are never persisted to SQLite."""

    _overrides: dict[str, str] = field(default_factory=dict)

    ENV_MAP: dict[ProviderName, str] = field(
        default_factory=lambda: {
            "openai": "OPENAI_API_KEY",
            "openai_compatible": "SWI_OPENAI_COMPAT_API_KEY",
            "anthropic": "ANTHROPIC_API_KEY",
            "gemini": "GEMINI_API_KEY",
            "ollama": "OLLAMA_API_KEY",
        }
    )

    def set_key(self, provider: ProviderName, api_key: str) -> None:
        cleaned = api_key.strip()
        if cleaned:
            self._overrides[provider] = cleaned
        else:
            self._overrides.pop(provider, None)

    def _dotenv_lookup(self, var_name: str) -> str | None:
        for candidate in (Path(".env"), Path.home() / ".swi" / ".env", Path.home() / ".env"):
            try:
                if candidate.is_file():
                    vals = dotenv_values(candidate)
                    val = vals.get(var_name)
                    if val and val.strip():
                        return val.strip()
            except OSError:
                continue
        return None

    def get_key(self, provider: ProviderName) -> str | None:
        if provider == "none":
            return None
        if provider in self._overrides:
            return self._overrides[provider]
        env_var = self.ENV_MAP.get(provider)
        if env_var:
            val = os.environ.get(env_var) or self._dotenv_lookup(env_var)
            if val:
                return val.strip()
        if provider == "gemini":
            gval = os.environ.get("GOOGLE_API_KEY") or self._dotenv_lookup("GOOGLE_API_KEY")
            if gval:
                return gval.strip()
        if provider == "openai_compatible":
            oval = os.environ.get("OPENAI_API_KEY") or self._dotenv_lookup("OPENAI_API_KEY")
            if oval:
                return oval.strip()
        return None

    def masked_status(self) -> dict[str, dict[str, str | bool]]:
        status: dict[str, dict[str, str | bool]] = {}
        for provider, env_var in self.ENV_MAP.items():
            val = self.get_key(provider)
            masked = ""
            if val:
                masked = f"{val[:4]}...{val[-4:]}" if len(val) > 10 else "****"
            status[provider] = {
                "configured": bool(val),
                "env_var": env_var,
                "masked": masked,
                "source": "runtime" if provider in self._overrides else ("env" if val else "unset"),
            }
        return status
