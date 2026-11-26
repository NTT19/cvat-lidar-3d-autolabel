"""Subprocess isolation runner for modules requiring separate Python virtual environments."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path
from typing import Any, Dict, Optional

from app.core.exceptions import ConfigurationError, InferenceError


class IsolatedWorkerRunner:
    """Executes inference inside an isolated Python environment via JSON over stdin/stdout."""

    def __init__(
        self,
        python_executable: Path | str,
        worker_script: Path | str,
        *,
        timeout_s: float = 120.0,
    ) -> None:
        self.python_executable = Path(python_executable)
        self.worker_script = Path(worker_script)
        self.timeout_s = float(timeout_s)

    def validate_paths(self) -> None:
        """Ensure both the worker Python interpreter and entrypoint script exist."""
        if not self.python_executable.is_file():
            raise ConfigurationError(
                f"Isolated worker interpreter not found: {self.python_executable}"
            )
        if not self.worker_script.is_file():
            raise ConfigurationError(
                f"Isolated worker script not found: {self.worker_script}"
            )

    def run(
        self,
        payload: Dict[str, Any],
        *,
        timeout_s: Optional[float] = None,
    ) -> Dict[str, Any]:
        """Execute worker synchronously with JSON stdin and parse JSON stdout."""
        self.validate_paths()
        eff_timeout = self.timeout_s if timeout_s is None else float(timeout_s)
        try:
            proc = subprocess.run(
                [str(self.python_executable), str(self.worker_script)],
                input=json.dumps(payload),
                capture_output=True,
                text=True,
                timeout=eff_timeout,
                check=False,
            )
        except subprocess.TimeoutExpired as exc:
            raise InferenceError(
                f"Isolated worker timed out after {eff_timeout:.1f}s ({self.worker_script.name})."
            ) from exc
        except OSError as exc:
            raise InferenceError(
                f"Failed to start isolated worker '{self.python_executable}': {exc}"
            ) from exc

        if proc.returncode != 0:
            err_detail = proc.stderr.strip() or proc.stdout.strip() or f"exit code {proc.returncode}"
            raise InferenceError(
                f"Isolated worker failed (exit {proc.returncode}): {err_detail}"
            )

        raw_out = proc.stdout.strip()
        if not raw_out:
            raise InferenceError(
                f"Isolated worker '{self.worker_script.name}' produced empty stdout."
            )
        try:
            parsed = json.loads(raw_out)
        except json.JSONDecodeError as exc:
            raise InferenceError(
                f"Isolated worker returned invalid JSON: {exc}"
            ) from exc

        if not isinstance(parsed, dict):
            raise InferenceError(
                f"Isolated worker JSON response must be an object, got {type(parsed).__name__}."
            )
        if parsed.get("error"):
            raise InferenceError(f"Isolated worker error: {parsed['error']}")
        return parsed
