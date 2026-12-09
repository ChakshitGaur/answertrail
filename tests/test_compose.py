"""docker-compose.yml must hand the model settings to the container: the image never contains .env."""

import json
import os
import re
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parent.parent
_VARIABLE = re.compile(r"\$\{(\w+)(?::([-?])([^}]*))?\}")


def web_environment(shell: dict) -> dict:
    """The container's environment as Compose would fill it in from `shell`."""
    compose = yaml.safe_load((ROOT / "docker-compose.yml").read_text(encoding="utf-8"))

    def fill(match):
        name, operator, rest = match.groups()
        return shell.get(name) or (rest if operator == "-" else "")

    return {key: _VARIABLE.sub(fill, str(value)) for key, value in compose["services"]["web"]["environment"].items()}


def test_every_model_setting_the_app_reads_is_passed_through():
    source = (ROOT / "config" / "settings.py").read_text(encoding="utf-8")
    wanted = set(re.findall(r'environ\.get\("(LLM_\w+)"', source)) | {"ANTHROPIC_API_KEY", "RERANK", "DJANGO_SECURE"}
    shell = {name: f"value-of-{name}" for name in wanted}

    environment = web_environment(shell)

    assert {name: environment.get(name) for name in wanted} == shell


@pytest.mark.parametrize("shell, configured", [
    ({}, False),
    ({"LLM_BASE_URL": "http://model.invalid/v1", "LLM_API_KEY": "dummy", "LLM_MODEL": "m"}, True),
])
def test_the_app_starts_with_what_compose_passes(shell, configured):
    """Unset variables arrive as empty strings, which must not break the number and switch settings."""
    environment = web_environment({"DJANGO_SECRET_KEY": "test-only-secret-" + "x" * 40, **shell})
    environment.pop("DATABASE_URL")  # the database is another container
    code = (
        "import json; from config import settings as s; "
        "print(json.dumps([bool(s.LLM_BASE_URL or s.ANTHROPIC_API_KEY), s.LLM_MODEL, s.RERANK, s.LLM_HEDGE_SECONDS]))"
    )

    done = subprocess.run(
        [sys.executable, "-c", code], cwd=ROOT, env={**os.environ, **environment}, capture_output=True, text=True,
        timeout=60,
    )

    assert done.returncode == 0, done.stderr
    if not (ROOT / ".env").exists() or configured:  # a developer's .env would fill settings Compose leaves empty
        assert json.loads(done.stdout) == [configured, shell.get("LLM_MODEL", ""), True, 6.0]
