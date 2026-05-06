from pathlib import Path

import typer

from deepwiki.config import init_workspace, run_doctor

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
    """Initialize a deepwiki workspace."""
    try:
        created, existing = init_workspace(path)
    except NotADirectoryError as exc:
        typer.echo(f"error: {exc}", err=True)
        raise typer.Exit(1) from exc
    for item in created:
        typer.echo(f"created: {item}")
    for item in existing:
        typer.echo(f"exists: {item}")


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
) -> None:
    """Research a topic and write a markdown report."""
    if not topic.strip():
        raise typer.BadParameter("topic must not be empty")
    mode = "apply" if apply else "dry-run" if sync else "research-only"
    typer.echo(f"research stub: {topic} ({mode})")


@app.command()
def sync(
    report: Path = typer.Argument(..., help="Report markdown file to sync."),
    apply: bool = typer.Option(False, "--apply", help="Persist wiki changes. Defaults to dry-run."),
) -> None:
    """Preview or apply report findings to the local wiki."""
    mode = "apply" if apply else "dry-run"
    typer.echo(f"sync stub: {report} ({mode})")


def require_langchain_imports() -> tuple[str, str]:
    """Return installed LangChain/LangGraph package names after importing them."""
    import langchain
    import langgraph

    return langchain.__name__, langgraph.__name__
