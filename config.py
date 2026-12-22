from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Application settings loaded from environment variables or .env file."""

    whatsapp_access_token: str = ""
    whatsapp_phone_number_id: str = ""
    whatsapp_verify_token: str = "qwen_whatsapp_verify"
    whatsapp_app_secret: str = ""
    whatsapp_api_version: str = "v21.0"
    whatsapp_admin_allowlist: str = ""  # comma-separated wa_ids; empty = allow all (local POC)

    qwen_api_key: str = ""
    qwen_model: str = "qwen-vl-plus"
    qwen_base_url: str = "https://dashscope-intl.aliyuncs.com/compatible-mode/v1"

    bookstore_api_base_url: str = "http://localhost:8080"
    bookstore_admin_jwt: str = ""
    bookstore_context_path: str = "BOOKSTORE_SYSTEM_CONTEXT.md"

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    def is_admin_allowed(self, wa_id: str) -> bool:
        if not self.whatsapp_admin_allowlist.strip():
            return True
        allowed = {x.strip() for x in self.whatsapp_admin_allowlist.split(",") if x.strip()}
        return wa_id.strip() in allowed


settings = Settings()
