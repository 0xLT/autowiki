from __future__ import annotations

import json
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Mapping


class CliModelError(RuntimeError):
    """Raised when a CLI-backed model cannot produce a response."""


DEFAULT_CLI_TIMEOUT_SECONDS = 120


def cli_timeout_seconds(env: Mapping[str, str]) -> int:
    value = env.get("DEEPWIKI_CLI_TIMEOUT", "").strip()
    if not value:
        return DEFAULT_CLI_TIMEOUT_SECONDS
    try:
        timeout = int(value)
    except ValueError as exc:
        raise CliModelError("DEEPWIKI_CLI_TIMEOUT must be a positive integer number of seconds") from exc
    if timeout < 1:
        raise CliModelError("DEEPWIKI_CLI_TIMEOUT must be a positive integer number of seconds")
    return timeout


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
            command = self._command(output_path)
            timeout = cli_timeout_seconds(self.env)
            try:
                result = subprocess.run(
                    command,
                    check=False,
                    capture_output=True,
                    text=True,
                    input=clean_prompt,
                    env=self.env,
                    cwd=temp_dir,
                    timeout=timeout,
                )
            except FileNotFoundError as exc:
                raise CliModelError(
                    f"Codex CLI command not found: {self.command}. "
                    "Install Codex CLI or set CODEX_BIN."
                ) from exc
            except subprocess.TimeoutExpired as exc:
                raise CliModelError(f"Codex CLI timed out after {timeout} seconds") from exc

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

    def _command(self, output_path: Path) -> list[str]:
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
            "-",
        ]


class ClaudeCodeCliChatModel:
    """Small LangChain-compatible wrapper around `claude -p`."""

    def __init__(self, model: str, env: Mapping[str, str], command: str | None = None) -> None:
        self.model = model
        self.env = dict(env)
        self.command = command or self.env.get("CLAUDE_BIN") or "claude"

    def invoke(self, prompt: str) -> CliModelResponse:
        clean_prompt = prompt.strip()
        if not clean_prompt:
            raise CliModelError("prompt must not be empty")

        with tempfile.TemporaryDirectory(prefix="deepwiki-claude-") as temp_dir:
            command = self._command()
            timeout = cli_timeout_seconds(self.env)
            try:
                result = subprocess.run(
                    command,
                    check=False,
                    capture_output=True,
                    text=True,
                    input=clean_prompt,
                    env=self.env,
                    cwd=temp_dir,
                    timeout=timeout,
                )
            except FileNotFoundError as exc:
                raise CliModelError(
                    f"Claude Code CLI command not found: {self.command}. "
                    "Install Claude Code CLI or set CLAUDE_BIN."
                ) from exc
            except subprocess.TimeoutExpired as exc:
                raise CliModelError(f"Claude Code CLI timed out after {timeout} seconds") from exc

            try:
                payload = json.loads(result.stdout)
            except json.JSONDecodeError as exc:
                if result.returncode != 0:
                    detail = (result.stderr or result.stdout).strip()
                    suffix = f": {detail}" if detail else ""
                    raise CliModelError(
                        f"Claude Code CLI failed with exit code {result.returncode}{suffix}"
                    ) from exc
                raise CliModelError("Claude Code CLI produced invalid JSON output") from exc
            if not isinstance(payload, dict):
                raise CliModelError("Claude Code CLI JSON output must be an object")
            if result.returncode != 0 or payload.get("is_error"):
                message = str(
                    payload.get("result") or "Claude Code CLI returned an error"
                )
                raise CliModelError(message)
            content = str(payload.get("result") or "").strip()
            if not content:
                raise CliModelError("Claude Code CLI produced an empty response")
            return CliModelResponse(content=content)

    def _command(self) -> list[str]:
        return [
            self.command,
            "-p",
            "--output-format",
            "json",
            "--no-session-persistence",
            "--disable-slash-commands",
            "--no-chrome",
            "--tools",
            "",
            "--permission-mode",
            "dontAsk",
            "--model",
            self.model,
        ]

