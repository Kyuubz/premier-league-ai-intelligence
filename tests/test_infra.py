import re
import os
import shutil
import subprocess
import time
import urllib.request
from pathlib import Path

import pytest


def test_dockerfile():
    dockerfile = Path("Dockerfile").read_text(encoding="utf-8")
    assert "USER appuser" in dockerfile
    assert "HEALTHCHECK" in dockerfile
    assert '"src.api.main:app"' in dockerfile
    assert re.search(r"COPY\s+static/\s+\./static/", dockerfile)


@pytest.mark.skipif(
    os.getenv("RUN_CONTAINER_SMOKE") != "1" or shutil.which("docker") is None,
    reason="Set RUN_CONTAINER_SMOKE=1 with Docker running to execute container-level smoke test.",
)
def test_container_smoke_healthz_and_dashboard():
    image_tag = "tactical-engine:pytest-smoke"
    container_name = "tactical-engine-pytest-smoke"
    db_url = os.getenv(
        "CONTAINER_SMOKE_DATABASE_URL",
        "postgresql+asyncpg://tactical_user:tactical_dev_password@host.docker.internal:5432/tactical_ai",
    )

    daemon = subprocess.run(
        ["docker", "info"],
        check=False,
        capture_output=True,
        text=True,
    )
    if daemon.returncode != 0:
        pytest.skip("Docker daemon is not running locally.")

    subprocess.run(["docker", "rm", "-f", container_name], check=False, capture_output=True)
    subprocess.run(["docker", "build", "-t", image_tag, "."], check=True)

    run_cmd = [
        "docker",
        "run",
        "-d",
        "--name",
        container_name,
        "--add-host=host.docker.internal:host-gateway",
        "-p",
        "18080:8000",
        "-e",
        f"DATABASE_URL={db_url}",
        image_tag,
    ]
    subprocess.run(run_cmd, check=True)
    try:
        deadline = time.monotonic() + 20.0
        health_body = ""
        while time.monotonic() < deadline:
            try:
                with urllib.request.urlopen("http://127.0.0.1:18080/healthz", timeout=2) as resp:
                    if resp.status == 200:
                        health_body = resp.read().decode("utf-8")
                        break
            except Exception:
                time.sleep(0.5)

        assert '"healthy"' in health_body, f"/healthz did not become healthy: {health_body}"

        with urllib.request.urlopen("http://127.0.0.1:18080/", timeout=5) as dash_resp:
            assert dash_resp.status == 200
            assert "text/html" in dash_resp.headers.get("Content-Type", "")
            html = dash_resp.read().decode("utf-8")
            assert "Inside the Game" in html
    finally:
        subprocess.run(["docker", "rm", "-f", container_name], check=False, capture_output=True)


def test_ci():
    ci = Path(".github/workflows/ci.yml").read_text(encoding="utf-8")
    assert "pgvector/pgvector:pg17" in ci
    assert "ruff check" in ci
    assert "alembic upgrade head" in ci
    assert "pytest -v" in ci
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
