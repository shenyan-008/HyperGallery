# PURPOSE: Verify LLM environment loading, authentication, and public documentation.
# WHEN: Run after changing LLM configuration or deployment templates.
# MAINTAIN: Assert portable English configuration guidance and security-sensitive fields.
# DO NOT: Read private .env files or require a live LLM provider.
import os
from pathlib import Path


def test_env_file_loader_does_not_override_existing_env(tmp_path, monkeypatch):
    import config

    env_file = tmp_path / ".env"
    env_file.write_text(
        "AISMART_LLM_API_BASE=https://example.test/v1\n"
        "AISMART_LLM_API_KEY='from-file'\n"
        "AISMART_LLM_MODEL=\"model-from-file\"\n",
        encoding="utf-8",
    )

    monkeypatch.setenv("AISMART_LLM_API_KEY", "from-real-env")
    monkeypatch.delenv("AISMART_LLM_API_BASE", raising=False)
    monkeypatch.delenv("AISMART_LLM_MODEL", raising=False)

    config._load_env_file(str(env_file))

    assert os.environ["AISMART_LLM_API_BASE"] == "https://example.test/v1"
    assert os.environ["AISMART_LLM_MODEL"] == "model-from-file"
    assert os.environ["AISMART_LLM_API_KEY"] == "from-real-env"


def test_llm_headers_include_bearer_key(monkeypatch):
    import services.llm_description as llm_description

    monkeypatch.setattr(llm_description, "LLM_API_KEY", "sk-test")

    assert llm_description._llm_headers() == {"Authorization": "Bearer sk-test"}


def test_llm_env_example_documents_openai_compatible_settings():
    text = Path(".env.example").read_text(encoding="utf-8")

    for expected in [
        "How to use:",
        "Security:",
        "Authorization: Bearer <AISMART_LLM_API_KEY>",
        "Maximum generated output tokens per request",
        "Number of concurrent image-description requests",
        "AISMART_LLM_API_BASE=",
        "AISMART_LLM_API_KEY=",
        "AISMART_LLM_MODEL=",
        "AISMART_LLM_MAX_TOKENS=",
        "AISMART_LLM_CONCURRENCY=",
    ]:
        assert expected in text


def test_readme_documents_llm_env_variables():
    text = Path("README.md").read_text(encoding="utf-8")

    for expected in [
        "LLM environment variables /",
        "LLM 环境变量",
        "| Variable | English | 中文 |",
        "| --- | --- | --- |",
        "`AISMART_LLM_API_BASE`",
        "`AISMART_LLM_API_KEY`",
        "`AISMART_LLM_MODEL`",
        "`AISMART_LLM_MAX_TOKENS`",
        "`AISMART_LLM_CONCURRENCY`",
        "Authorization: Bearer <key>",
        "OpenAI 兼容 API 根地址",
        "图片描述并发请求数",
    ]:
        assert expected in text
