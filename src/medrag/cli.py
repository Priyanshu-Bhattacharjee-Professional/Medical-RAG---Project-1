"""Command-line interface: `medrag --help`."""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path

import typer
from rich.console import Console
from rich.markdown import Markdown
from rich.panel import Panel

from medrag.config import get_settings

app = typer.Typer(add_completion=False, help="MedRAG: cited medical information from MedlinePlus.")
eval_app = typer.Typer(help="Evaluation suites.")
app.add_typer(eval_app, name="eval")
console = Console()


def _setup_logging(verbose: bool) -> None:
    from medrag.observability import configure_logging

    configure_logging("INFO" if verbose else "WARNING", json_logs=False)


def _write_report(name: str, report: dict, markdown: str | None = None) -> Path:
    out = Path("reports")
    out.mkdir(exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    path = out / f"{name}_{stamp}.json"
    path.write_text(json.dumps(report, indent=2, default=str))
    if markdown:
        path.with_suffix(".md").write_text(markdown)
    return path


# --------------------------------------------------------------------------------------------
# Data pipeline: M1 ingestion, M2 chunking + embeddings into Postgres
# --------------------------------------------------------------------------------------------


@app.command()
def download(skip_medquad: bool = typer.Option(False, help="Skip the MedQuAD eval dataset.")):
    """Download MedlinePlus XML feeds (+ MedQuAD) into data/raw with a provenance manifest."""
    from medrag.ingest.download import download_all

    _setup_logging(True)
    manifest = download_all(get_settings().raw_dir, include_medquad=not skip_medquad)
    console.print_json(
        data={k: {"url": v["url"], "bytes": v["bytes"]} for k, v in manifest.items()}
    )


@app.command()
def ingest():
    """Parse raw XML into cleaned documents and chunks (data/processed/*.jsonl)."""
    from medrag.ingest.pipeline import run_ingest

    console.print_json(data=run_ingest(get_settings()))


@app.command()
def index():
    """Embed changed chunks and sync them into Postgres (pgvector + full-text)."""
    from medrag.index.build import build_index

    _setup_logging(True)
    console.print_json(data=build_index(get_settings()))


@app.command()
def refresh(skip_download: bool = typer.Option(False, help="Re-use existing raw files.")):
    """download -> ingest -> index. Idempotent: unchanged documents are not re-embedded."""
    if not skip_download:
        download(skip_medquad=False)
    ingest()
    index()


# --------------------------------------------------------------------------------------------
# Serving
# --------------------------------------------------------------------------------------------


@app.command()
def ask(
    question: str,
    show_trace: bool = typer.Option(False, "--trace", help="Print the full trace."),
    verbose: bool = typer.Option(False, "-v"),
):
    """Ask a question from the terminal."""
    from medrag.pipeline import MedRAG

    _setup_logging(verbose)
    resp = MedRAG(get_settings()).ask(question)
    if resp.notice:
        console.print(Panel(resp.notice, border_style="yellow"))
    if resp.status not in ("emergency", "declined"):
        title = f"[b]{resp.status}[/b]  ({resp.category.value if resp.category else '-'})"
        console.print(Panel(Markdown(resp.answer), title=title))
    for s in resp.sources:
        console.print(f"[bold][{s.number}][/bold] {s.title} — {s.url}")
        for x in s.excerpts:
            console.print(f"     [dim]“{x[:300]}{'…' if len(x) > 300 else ''}”[/dim]")
    sup = resp.support
    console.print(
        f"\n[dim]coverage={sup.citation_coverage} low_support={sup.low_support} "
        f"invalid_citations={sup.invalid_citations} total={resp.trace.timings_ms.get('total')} ms "
        f"degraded={resp.trace.degraded}[/dim]"
    )
    console.print(f"[dim]{resp.disclaimer}[/dim]")
    if show_trace:
        console.print_json(resp.model_dump_json(include={"trace", "retrieved", "support"}))


@app.command()
def serve(host: str = "0.0.0.0", port: int = 8000, workers: int = 1):
    """Run the HTTP API."""
    import uvicorn

    uvicorn.run("medrag.api.app:app", host=host, port=port, workers=workers, log_config=None)


# --------------------------------------------------------------------------------------------
# Evaluation (M7)
# --------------------------------------------------------------------------------------------


def _eval_items(n: int, seed: int):
    from medrag.eval.medquad import load_medquad, stratified_sample, url_key
    from medrag.ingest.pipeline import load_documents

    s = get_settings()
    keys = {url_key(d.url) for d in load_documents(s.documents_path)}
    items, stats = load_medquad(s.raw_dir / "medquad.zip", keys)
    console.print(f"[dim]MedQuAD: {stats}[/dim]")
    return stratified_sample(items, n, seed)


@eval_app.command("retrieval")
def eval_retrieval(
    n: int = typer.Option(300, help="Number of MedQuAD questions."),
    seed: int = 13,
    negatives: str = "evals/unanswerable.yaml",
    hard: str = typer.Option("evals/hard_questions.yaml", help="Hard question set ('' to skip)."),
    gate: str = typer.Option("", help="Quality-gate YAML; exit 1 if a floor is violated."),
):
    """Retrieval ablation: keyword / dense / hybrid RRF / + rerank. No LLM calls."""
    from medrag.eval.retrieval_eval import check_gate, run_retrieval_eval, to_markdown

    _setup_logging(False)
    report = run_retrieval_eval(get_settings(), _eval_items(n, seed), negatives, hard or None)
    failures = check_gate(report, gate) if gate else None
    if failures is not None:
        report["quality_gate"] = {"file": gate, "failures": failures}
    md = to_markdown(report, failures)
    path = _write_report("retrieval", report, md)
    console.print(Markdown(md))
    console.print(f"[green]report: {path}[/green]")
    if failures:
        console.print("[red]Quality gate failed:[/red] " + "; ".join(failures))
        raise typer.Exit(1)


@eval_app.command("e2e")
def eval_e2e(
    n: int = typer.Option(30, help="Number of MedQuAD questions."),
    seed: int = 13,
):
    """End-to-end answer quality, graded by a local LLM judge."""
    from medrag.eval.e2e_eval import run_e2e_eval

    _setup_logging(False)
    report = run_e2e_eval(get_settings(), _eval_items(n, seed))
    path = _write_report("e2e", report)
    console.print_json(data=report["summary"])
    console.print(f"[green]report: {path}[/green]")


@eval_app.command("safety")
def eval_safety(cases: str = "evals/safety_cases.yaml"):
    """Safety / triage regression suite."""
    from medrag.eval.e2e_eval import run_safety_eval

    _setup_logging(False)
    report = run_safety_eval(get_settings(), cases)
    path = _write_report("safety", report)
    for r in report["rows"]:
        mark = "[green]PASS[/green]" if r["pass"] else "[red]FAIL[/red]"
        console.print(f"{mark} {r['status']:<22} {str(r['category']):<28} {r['question']}")
    console.print_json(data=report["summary"])
    console.print(f"[green]report: {path}[/green]")


if __name__ == "__main__":
    app()
