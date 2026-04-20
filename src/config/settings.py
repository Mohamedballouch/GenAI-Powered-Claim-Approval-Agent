"""Application configuration loaded from environment variables."""

from pathlib import Path

from pydantic_settings import BaseSettings


class Settings(BaseSettings):
    app_env: str = "local"

    # LLM provider: openai | bedrock | groq | openrouter | anthropic | gemini | azure_openai | ollama
    llm_provider: str = "groq"

    # OpenAI
    openai_api_key: str = ""
    openai_model: str = "gpt-4o-mini"

    # AWS Bedrock
    bedrock_region: str = "us-east-1"
    bedrock_model: str = "anthropic.claude-3-haiku-20240307-v1:0"

    # Groq — supports comma-separated keys for automatic rotation on 429
    groq_api_keys: str = ""   # "key1,key2,key3"
    groq_api_key: str = ""    # single-key fallback
    groq_model: str = "llama-3.3-70b-versatile"

    # OpenRouter
    openrouter_api_key: str = ""
    openrouter_model: str = "meta-llama/llama-3.3-70b-instruct"

    # Anthropic
    anthropic_api_key: str = ""
    anthropic_model: str = "claude-3-5-sonnet-20241022"

    # Google Gemini
    gemini_api_key: str = ""
    google_api_key: str = ""   # alias used by Google SDKs
    gemini_model: str = "gemini-2.0-flash"

    # Azure OpenAI
    azure_openai_api_key: str = ""
    azure_openai_endpoint: str = ""
    azure_openai_model: str = "gpt-4o-mini"
    azure_openai_api_version: str = "2024-06-01"

    # Ollama (local)
    ollama_host: str = "http://localhost:11434"
    ollama_model: str = "llama3.2"

    model_artifact_path: str = "artifacts/model/model.joblib"
    vectorizer_artifact_path: str = "artifacts/model/vectorizer.joblib"
    feature_names_path: str = "artifacts/model/feature_names.json"
    data_path: str = "claim_use_case_dataset.xlsx"

    # Langfuse observability (optional — tracing disabled when keys are absent)
    langfuse_public_key: str = ""
    langfuse_secret_key: str = ""
    langfuse_host: str = "https://cloud.langfuse.com"

    project_root: Path = Path(__file__).resolve().parent.parent.parent

    model_config = {"env_file": ".env", "env_file_encoding": "utf-8"}

    @property
    def groq_key_list(self) -> list[str]:
        """Return all Groq keys as a list (for rotation)."""
        if self.groq_api_keys:
            return [k.strip() for k in self.groq_api_keys.split(",") if k.strip()]
        if self.groq_api_key:
            return [self.groq_api_key]
        return []

    @property
    def effective_gemini_key(self) -> str:
        """Resolve Gemini key from either field name."""
        return self.gemini_api_key or self.google_api_key

    @property
    def llm_api_key(self) -> str:
        """Return the API key for the active LLM provider."""
        return {
            "openai": self.openai_api_key,
            "groq": self.groq_key_list[0] if self.groq_key_list else "",
            "openrouter": self.openrouter_api_key,
            "anthropic": self.anthropic_api_key,
            "gemini": self.effective_gemini_key,
            "azure_openai": self.azure_openai_api_key,
            "ollama": "ollama",  # dummy — no auth needed
            "bedrock": "",       # uses IAM credentials
        }.get(self.llm_provider, "")

    @property
    def llm_model(self) -> str:
        """Return the model name for the active LLM provider."""
        return {
            "openai": self.openai_model,
            "bedrock": self.bedrock_model,
            "groq": self.groq_model,
            "openrouter": self.openrouter_model,
            "anthropic": self.anthropic_model,
            "gemini": self.gemini_model,
            "azure_openai": self.azure_openai_model,
            "ollama": self.ollama_model,
        }.get(self.llm_provider, self.openai_model)


settings = Settings()
