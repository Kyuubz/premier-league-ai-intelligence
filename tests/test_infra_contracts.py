from pathlib import Path


def test_dockerfile_hardening():
    dockerfile = Path("Dockerfile").read_text(encoding="utf-8")
    assert "USER appuser" in dockerfile
    assert "HEALTHCHECK" in dockerfile
    assert '"src.api.main:app"' in dockerfile


def test_ci_workflow_steps():
    ci = Path(".github/workflows/ci.yml").read_text(encoding="utf-8")
    assert "pgvector/pgvector:pg17" in ci
    assert "ruff check" in ci
    assert "alembic upgrade head" in ci
    assert "pytest -v" in ci
    assert "terraform fmt -check" in ci
    assert "terraform validate" in ci