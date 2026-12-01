from pathlib import Path

import yaml


def test_dockerfile_hardening_and_healthcheck():
    dockerfile = Path("Dockerfile").read_text(encoding="utf-8")
    assert "AS builder" in dockerfile
    assert "USER appuser" in dockerfile
    assert "HEALTHCHECK" in dockerfile
    assert "src.api.main:app" in dockerfile


def test_terraform_provisions_fifo_sessions_and_pgvector():
    tf = Path("infra/terraform/main.tf").read_text(encoding="utf-8")
    assert "azurerm_servicebus_queue" in tf
    assert "requires_session                     = true" in tf
    assert "azurerm_postgresql_flexible_server" in tf
    assert 'value     = "VECTOR"' in tf
    assert "azurerm_container_app_environment" in tf
    assert "azurerm_container_app" in tf
    assert "azure-servicebus" in tf


def test_github_actions_ci_runs_pgvector_ruff_alembic_and_pytest():
    ci = yaml.safe_load(Path(".github/workflows/ci.yml").read_text(encoding="utf-8"))
    job = ci["jobs"]["lint-test-build"]
    assert job["services"]["postgres"]["image"] == "pgvector/pgvector:pg17"
    step_cmds = "\n".join(s.get("run", "") for s in job["steps"])
    assert "ruff check" in step_cmds
    assert "alembic upgrade head" in step_cmds
    assert "pytest" in step_cmds


