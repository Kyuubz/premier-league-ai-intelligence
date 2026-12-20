import re
from pathlib import Path


def test_dockerfile():
    dockerfile = Path("Dockerfile").read_text(encoding="utf-8")
    assert "USER appuser" in dockerfile
    assert "HEALTHCHECK" in dockerfile
    assert '"src.api.main:app"' in dockerfile
    assert "COPY static/" in dockerfile


def test_ci():
    ci = Path(".github/workflows/ci.yml").read_text(encoding="utf-8")
    assert "pgvector/pgvector:pg17" in ci
    assert "ruff check" in ci
    assert "alembic upgrade head" in ci
    assert "pytest -v" in ci
    assert "Container smoke test" in ci
    assert "http://localhost:8000/healthz" in ci
    assert "http://localhost:8000/" in ci
    assert "terraform fmt -check" in ci
    assert "terraform validate" in ci


def test_foundry_terraform():
    tf_dir = Path("infra/terraform")
    combined = "\n".join(p.read_text(encoding="utf-8") for p in sorted(tf_dir.glob("*.tf")))
    assert 'resource "azurerm_cognitive_account" "foundry"' in combined
    assert 'kind                       = "AIServices"' in combined or 'kind = "AIServices"' in combined
    assert re.search(r"local_auth_enabled\s*=\s*false", combined)
    assert "custom_subdomain_name" in combined
    assert 'resource "azurerm_cognitive_account_project" "project"' in combined
    assert 'resource "azurerm_cognitive_deployment" "chat"' in combined
    assert 'resource "azurerm_cognitive_deployment" "embed"' in combined
    assert "53ca6127-db72-4b80-b1b0-d745d6d5456d" in combined
    assert "FOUNDRY_PROJECT_ENDPOINT" in combined
    assert "urlencode(var.postgres_admin_password)" in combined
    assert "openai_api_key" not in combined
    assert "00000000-0000-0000-0000-000000000000" not in combined
    assert combined.count('name  = "FOUNDRY_PROJECT_ENDPOINT"') == 2
