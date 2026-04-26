from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", populate_by_name=True)

    openai_api_key: str = Field(alias="OPENAI_API_KEY")
    serper_api_key: str = Field(default="", alias="SERPER_API_KEY")

    grpc_host: str = Field(default="localhost", alias="GRPC_HOST")
    grpc_port: int = Field(default=50051, alias="GRPC_PORT")

    director_model: str = Field(default="gpt-4o", alias="DIRECTOR_MODEL")
    researcher_model: str = Field(default="gpt-4o-mini", alias="RESEARCHER_MODEL")
    synthesizer_model: str = Field(default="gpt-4o", alias="SYNTHESIZER_MODEL")

    max_specialists: int = Field(default=4, alias="MAX_SPECIALISTS")
    research_depth: str = Field(default="medium", alias="RESEARCH_DEPTH")
    use_mcp: bool = Field(default=False, alias="USE_MCP")
    output_dir: str = Field(default="output", alias="OUTPUT_DIR")

    @property
    def grpc_address(self) -> str:
        return f"{self.grpc_host}:{self.grpc_port}"


settings = Settings()
