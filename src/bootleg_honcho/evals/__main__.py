"""Command line entry for ``python -m bootleg_honcho.evals``."""

import argparse
import asyncio
import sys
from pathlib import Path

from bootleg_honcho.config import Settings
from bootleg_honcho.evals.config import (
    EvalSettings,
    resolve_base_url,
    resolve_dedup_threshold,
    resolve_embed_model,
    resolve_judge_model,
    resolve_models,
    resolve_output_dir,
)
from bootleg_honcho.evals.report import format_fixture_list, format_report, write_report
from bootleg_honcho.evals.runner import EvalProviderError, EvalRunConfig, run_eval
from bootleg_honcho.evals.schema import load_fixtures
from bootleg_honcho.providers.ollama import OllamaEmbeddingProvider, OllamaLLMProvider


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Score memory extraction, dedup, and dialectic chat on synthetic fixtures. "
            "The run uses a throwaway in-memory store and does not open Postgres."
        )
    )
    parser.add_argument(
        "--models",
        help="Comma-separated Ollama chat models to compare. Defaults to OLLAMA_CHAT_MODEL.",
    )
    parser.add_argument(
        "--judge-model",
        help="Ollama chat model that grades inferences and reworded answers.",
    )
    parser.add_argument(
        "--embed-model",
        help="Ollama embedding model. Held constant across the chat models.",
    )
    parser.add_argument("--base-url", help="Ollama base URL. Defaults to OLLAMA_BASE_URL.")
    parser.add_argument("--output-dir", help="Directory for the JSON results file.")
    parser.add_argument("--embed-threshold", type=float, help="Cosine cutoff for fact matches.")
    parser.add_argument("--answer-threshold", type=float, help="Cosine cutoff for short answers.")
    parser.add_argument("--dedup-threshold", type=float, help="Cosine cutoff for repeated copies.")
    parser.add_argument("--fixtures", help="Directory of fixture JSON files.")
    parser.add_argument("--list", action="store_true", help="Print fixtures and exit.")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    fixtures = load_fixtures(None if args.fixtures is None else Path(args.fixtures))
    if args.list:
        print(format_fixture_list(fixtures))
        return

    app_settings = Settings()
    eval_settings = EvalSettings()
    models = resolve_models(
        cli_models=args.models,
        eval_settings=eval_settings,
        app_settings=app_settings,
    )
    judge_model = resolve_judge_model(
        cli_judge=args.judge_model,
        eval_settings=eval_settings,
        models=models,
    )
    embed_model = resolve_embed_model(
        cli_embed=args.embed_model,
        eval_settings=eval_settings,
        app_settings=app_settings,
    )
    base_url = resolve_base_url(
        cli_base_url=args.base_url,
        eval_settings=eval_settings,
        app_settings=app_settings,
    )
    output_dir = resolve_output_dir(args.output_dir, eval_settings)
    embed_threshold = (
        args.embed_threshold
        if args.embed_threshold is not None
        else eval_settings.eval_embed_match_threshold
    )
    answer_threshold = (
        args.answer_threshold
        if args.answer_threshold is not None
        else eval_settings.eval_answer_match_threshold
    )
    dedup_threshold = (
        args.dedup_threshold
        if args.dedup_threshold is not None
        else resolve_dedup_threshold(eval_settings, app_settings)
    )

    def provider_factory(model: str):
        return (
            OllamaLLMProvider(
                base_url=base_url,
                model=model,
                think=app_settings.ollama_think,
                timeout=app_settings.ollama_timeout_seconds,
            ),
            OllamaEmbeddingProvider(
                base_url=base_url,
                model=embed_model,
                dimensions=app_settings.embedding_dimensions,
                timeout=app_settings.ollama_timeout_seconds,
            ),
            OllamaLLMProvider(
                base_url=base_url,
                model=judge_model,
                think=app_settings.ollama_think,
                timeout=app_settings.ollama_timeout_seconds,
            ),
        )

    config = EvalRunConfig(
        models=models,
        judge_model=judge_model,
        embedding_model=embed_model,
        fixtures=fixtures,
        provider_factory=provider_factory,
        embed_match_threshold=embed_threshold,
        answer_match_threshold=answer_threshold,
        dedup_threshold=dedup_threshold,
        probe=True,
        provider_hint=(
            f"Start Ollama at {base_url} and pull {embed_model}, {judge_model}, "
            f"and the chat models ({', '.join(models)})."
        ),
        progress=lambda line: print(line, file=sys.stderr),
    )
    try:
        report = asyncio.run(run_eval(config))
    except EvalProviderError as exc:
        raise SystemExit(str(exc)) from exc
    print(format_report(report))
    path = write_report(report, output_dir)
    judged = sum(len(model.judgments) for model in report.models)
    print(f"\nResults: {path}")
    print(f"Judgments to spot-check: {judged}")


if __name__ == "__main__":
    main()
