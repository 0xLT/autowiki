import os
import shlex
from pathlib import Path

import typer

from autowiki.config import init_workspace, load_config, load_env_file, run_doctor
from autowiki.research import ResearchGraphError, run_research
from autowiki.sync import SyncError, SyncResult, render_sync_result, run_sync

app = typer.Typer(
    help="Research topics with LangChain/LangGraph and safely sync findings into a markdown wiki.",
    invoke_without_command=True,
)


@app.callback()
def main(ctx: typer.Context) -> None:
    """Research topics and sync findings into a local wiki."""
    if ctx.invoked_subcommand is None:
        typer.echo(ctx.get_help())
        raise typer.Exit(0)


@app.command()
def init(
    path: Path = typer.Argument(Path("."), help="Workspace directory to initialize."),
) -> None:
    """Initialize an autowiki workspace."""
    try:
        created, existing = init_workspace(path)
    except NotADirectoryError as exc:
        typer.echo(f"error: {exc}", err=True)
        raise typer.Exit(1) from exc
    for item in created:
        typer.echo(f"created: {item}")
    for item in existing:
        typer.echo(f"exists: {item}")
    doctor_command = _doctor_command_for_init_target(path)
    typer.echo(f"Next: run `{doctor_command}` to validate the workspace.")
    typer.echo("Demo path: set provider.name=fake and search.provider=fake for a no-key local demo.")
    typer.echo(
        "Real-provider path: copy `.env.example` to `.env`, add API keys or CLI OAuth setup, "
        f"then rerun `{doctor_command}`."
    )


@app.command()
def doctor(
    path: Path = typer.Argument(Path("."), help="Workspace directory to validate."),
) -> None:
    """Validate local configuration and provider setup."""
    result = run_doctor(path)
    for message in result.messages:
        typer.echo(message)
    if not result.ok:
        raise typer.Exit(1)


@app.command()
def research(
    topic: str = typer.Argument(..., help="Topic to research."),
    sync: bool = typer.Option(False, "--sync", help="Run sync dry-run after research."),
    apply: bool = typer.Option(False, "--apply", help="Apply sync changes after research."),
    new_pages: bool = typer.Option(False, "--new-pages", help="Allow sync to create pages for unmatched entities."),
) -> None:
    """Research a topic and write a markdown report."""
    if not topic.strip():
        raise typer.BadParameter("topic must not be empty")
    if apply and not sync:
        sync = True
    if new_pages and not sync:
        sync = True
    try:
        config = load_config(Path("config.yaml"))
        result = run_research(
            topic,
            config,
            Path("."),
            {**load_env_file(Path(".env")), **os.environ},
            progress=_echo_research_progress,
        )
    except (FileNotFoundError, ValueError, ResearchGraphError) as exc:
        typer.echo(f"error: {exc}", err=True)
        raise typer.Exit(1) from exc

    typer.echo(f"report: {result.report_path.as_posix()}")
    typer.echo(f"sources: {len(result.output.sources)}")
    typer.echo(f"findings: {len(result.output.findings)}")
    if result.output.errors:
        typer.echo(f"warnings: {len(result.output.errors)}")
    if sync:
        try:
            sync_result = run_sync(result.report_path, config.wiki_path, apply=apply, allow_new_pages=new_pages)
        except SyncError as exc:
            typer.echo(f"error: {exc}", err=True)
            raise typer.Exit(1) from exc
        typer.echo(render_sync_result(sync_result))


@app.command()
def sync(
    report: Path | None = typer.Argument(None, help="Report markdown file to sync. Defaults to all configured reports."),
    apply: bool = typer.Option(False, "--apply", help="Persist wiki changes. Defaults to dry-run."),
    new_pages: bool = typer.Option(False, "--new-pages", help="Allow creating pages for unmatched entities."),
    wiki: Path | None = typer.Option(None, "--wiki", help="Wiki directory to update."),
) -> None:
    """Preview or apply report findings to the local wiki."""
    if report is None:
        try:
            config = load_config(Path("config.yaml"))
            results = [
                run_sync(path, wiki or config.wiki_path, apply=apply, allow_new_pages=new_pages)
                for path in _report_paths(config.reports_path)
            ]
        except (FileNotFoundError, ValueError, SyncError) as exc:
            typer.echo(f"error: {exc}", err=True)
            raise typer.Exit(1) from exc
        typer.echo(render_sync_results(results))
        return

    try:
        config = load_config(Path("config.yaml"))
        result = run_sync(report, wiki or config.wiki_path, apply=apply, allow_new_pages=new_pages)
    except (FileNotFoundError, ValueError, SyncError) as exc:
        typer.echo(f"error: {exc}", err=True)
        raise typer.Exit(1) from exc
    typer.echo(render_sync_result(result))


def require_langchain_imports() -> tuple[str, str]:
    """Return installed LangChain/LangGraph package names after importing them."""
    import langchain
    import langgraph

    return langchain.__name__, langgraph.__name__


def _doctor_command_for_init_target(path: Path) -> str:
    if path == Path("."):
        return "autowiki doctor"
    return f"autowiki doctor {shlex.quote(path.as_posix())}"


def _echo_research_progress(message: str) -> None:
    typer.echo(message, err=True)


def _report_paths(reports_path: Path) -> list[Path]:
    if not reports_path.is_dir():
        raise FileNotFoundError(f"reports path is not a directory: {reports_path}")
    return sorted(path for path in reports_path.glob("*.md") if path.is_file())


def render_sync_results(results: list[SyncResult]) -> str:
    lines = [f"reports: {len(results)}"]
    if not results:
        lines.append("no reports to sync")
        return "\n".join(lines)
    for result in results:
        lines.extend(["", f"report: {result.report_path.as_posix()}", render_sync_result(result)])
    return "\n".join(lines)
