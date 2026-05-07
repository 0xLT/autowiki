from __future__ import annotations

import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Mapping


class CliModelError(RuntimeError):
    """Raised when a CLI-backed model cannot produce a response."""


@dataclass(frozen=True)
class CliModelResponse:
    content: str


class CodexCliChatModel:
    """Small LangChain-compatible wrapper around `codex exec`."""

    def __init__(self, model: str, env: Mapping[str, str], command: str | None = None) -> None:
        self.model = model
        self.env = dict(env)
        self.command = command or self.env.get("CODEX_BIN") or "codex"

    def invoke(self, prompt: str) -> CliModelResponse:
        clean_prompt = prompt.strip()
        if not clean_prompt:
            raise CliModelError("prompt must not be empty")

        with tempfile.TemporaryDirectory(prefix="deepwiki-codex-") as temp_dir:
            output_path = Path(temp_dir) / "last-message.txt"
            command = self._command(clean_prompt, output_path)
            try:
                result = subprocess.run(
                    command,
                    check=False,
                    capture_output=True,
                    text=True,
                    env=self.env,
                    cwd=temp_dir,
                )
            except FileNotFoundError as exc:
                raise CliModelError(
                    f"Codex CLI command not found: {self.command}. "
                    "Install Codex CLI or set CODEX_BIN."
                ) from exc

            if result.returncode != 0:
                detail = (result.stderr or result.stdout).strip()
                suffix = f": {detail}" if detail else ""
                raise CliModelError(
                    f"Codex CLI failed with exit code {result.returncode}{suffix}"
                )

            if output_path.exists():
                content = output_path.read_text(encoding="utf-8").strip()
            else:
                content = ""
            if not content:
                content = result.stdout.strip()
            if not content:
                raise CliModelError("Codex CLI produced an empty response")
            return CliModelResponse(content=content)

    def _command(self, prompt: str, output_path: Path) -> list[str]:
        return [
            self.command,
            "exec",
            "--skip-git-repo-check",
            "--ephemeral",
            "--ignore-rules",
            "--sandbox",
            "read-only",
            "--ask-for-approval",
            "never",
            "--color",
            "never",
            "--output-last-message",
            str(output_path),
            "-m",
            self.model,
            prompt,
        ]
