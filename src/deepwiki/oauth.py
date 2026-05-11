from __future__ import annotations

import json
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Protocol

from deepwiki.cli_models import cli_timeout_seconds


class OAuthCredentialError(RuntimeError):
    """Raised when a CLI OAuth credential cache cannot provide model credentials."""


@dataclass(frozen=True)
class OAuthCredential:
    """Credentials resolved from a CLI-managed OAuth cache."""

    source: Path
    tool: str
    auth_mode: str | None = None
    access_token: str | None = None
    api_key: str | None = None


class CliOAuthProvider(Protocol):
    """Adapter interface for CLI tools that manage OAuth credentials locally."""

    name: str

    def resolve(self, env: Mapping[str, str]) -> OAuthCredential:
        """Resolve credentials from the provider's local cache."""


class CodexOAuthProvider:
    """Resolve Codex CLI OAuth login state."""

    name = "codex"

    def resolve(self, env: Mapping[str, str]) -> OAuthCredential:
        auth_path = _codex_home(env) / "auth.json"
        data = _read_json_object(auth_path, "Codex")
        auth_mode = data.get("auth_mode")
        if auth_mode != "chatgpt":
            mode = auth_mode if isinstance(auth_mode, str) else "unknown"
            raise OAuthCredentialError(
                f"Codex auth file is not a Codex ChatGPT OAuth login: {auth_path} "
                f"(auth_mode={mode!r}). Run `codex logout` and then `codex login`, "
                "or use provider.name=openai with OPENAI_API_KEY for manual API keys."
            )

        tokens = data.get("tokens")
        access_token = tokens.get("access_token") if isinstance(tokens, dict) else None
        if not isinstance(access_token, str) or not access_token.strip():
            raise OAuthCredentialError(
                f"Codex auth file does not contain a ChatGPT OAuth access token: "
                f"{auth_path}. "
                "Run `codex login` with ChatGPT sign-in."
            )

        api_key = data.get("OPENAI_API_KEY")
        return OAuthCredential(
            source=auth_path,
            tool=self.name,
            auth_mode=auth_mode,
            access_token=access_token.strip(),
            api_key=api_key.strip()
            if isinstance(api_key, str) and api_key.strip()
            else None,
        )


class ClaudeCodeOAuthProvider:
    """Resolve Claude Code CLI subscription OAuth login state."""

    name = "claude-code"
    subscription_auth_methods = {"claude.ai", "oauth_token"}

    def resolve(self, env: Mapping[str, str]) -> OAuthCredential:
        command = _claude_command(env)
        timeout = cli_timeout_seconds(env)
        try:
            result = subprocess.run(
                [command, "auth", "status", "--json"],
                check=False,
                capture_output=True,
                text=True,
                env=dict(env),
                timeout=timeout,
            )
        except FileNotFoundError as exc:
            raise OAuthCredentialError(
                f"Claude Code CLI command not found: {command}. "
                "Install Claude Code CLI or set CLAUDE_BIN."
            ) from exc
        except subprocess.TimeoutExpired as exc:
            raise OAuthCredentialError(f"Claude Code auth status timed out after {timeout} seconds") from exc

        payload = _parse_claude_status(result.stdout)
        if result.returncode != 0 and not payload:
            detail = (result.stderr or result.stdout).strip()
            suffix = f": {detail}" if detail else ""
            raise OAuthCredentialError(f"Claude Code auth status failed{suffix}")
        if not payload.get("loggedIn"):
            raise OAuthCredentialError(
                "Claude Code is not logged in. Run `claude auth login` or "
                "`claude setup-token`, or use provider.name=anthropic with "
                "ANTHROPIC_API_KEY for direct API-key access."
            )

        auth_method = payload.get("authMethod")
        if auth_method not in self.subscription_auth_methods:
            method = auth_method if isinstance(auth_method, str) else "unknown"
            raise OAuthCredentialError(
                "Claude Code auth is not a Claude subscription OAuth login "
                f"(authMethod={method!r}). Use provider.name=anthropic with "
                "ANTHROPIC_API_KEY for direct API-key access."
            )

        return OAuthCredential(
            source=Path(command),
            tool=self.name,
            auth_mode=auth_method if isinstance(auth_method, str) else None,
        )


CLI_OAUTH_PROVIDERS: dict[str, CliOAuthProvider] = {
    CodexOAuthProvider.name: CodexOAuthProvider(),
    ClaudeCodeOAuthProvider.name: ClaudeCodeOAuthProvider(),
}


def resolve_cli_oauth_credentials(tool: str, env: Mapping[str, str]) -> OAuthCredential:
    """Resolve credentials for a supported CLI OAuth provider."""

    provider = CLI_OAUTH_PROVIDERS.get(tool.lower())
    if provider is None:
        supported = ", ".join(sorted(CLI_OAUTH_PROVIDERS))
        raise OAuthCredentialError(
            f"unsupported CLI OAuth provider {tool!r}; expected one of: {supported}"
        )
    return provider.resolve(env)


def _codex_home(env: Mapping[str, str]) -> Path:
    configured = env.get("CODEX_HOME")
    if configured:
        return Path(configured).expanduser()
    home = env.get("HOME")
    if home:
        return Path(home).expanduser() / ".codex"
    return Path.home() / ".codex"


def _claude_command(env: Mapping[str, str]) -> str:
    return env.get("CLAUDE_BIN") or "claude"


def _parse_claude_status(raw_output: str) -> dict[str, Any]:
    if not raw_output.strip():
        return {}
    try:
        data = json.loads(raw_output)
    except json.JSONDecodeError as exc:
        raise OAuthCredentialError("invalid Claude Code auth status JSON") from exc
    if not isinstance(data, dict):
        raise OAuthCredentialError("invalid Claude Code auth status: expected a JSON object")
    return data


def _read_json_object(path: Path, label: str) -> dict[str, Any]:
    if not path.is_file():
        raise OAuthCredentialError(
            f"missing {label} auth file: {path}. "
            f"Run `{label.lower()} login` or set {label.upper()}_HOME."
        )
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise OAuthCredentialError(f"invalid {label} auth file JSON: {path}") from exc
    if not isinstance(data, dict):
        raise OAuthCredentialError(
            f"invalid {label} auth file: expected a JSON object at {path}"
        )
    return data
