"""``mrg``: submit a run to the engine, follow its events and fetch its results (plan 1.7).

It replaces the ``governor`` command in GOVERNOR's ``runner.py``. The run
itself happens in the engine (``services/engine``); ``mrg`` only talks to the
run API over HTTPS::

    mrg submit --launch '{"corpus": "harbour-town", "question": "..."}' --follow
    mrg submit --launch '{"data_path": "/datasets/sample-classification"}' \\
        --param target_col=churned --no-resume --follow
    mrg status RUN_ID
    mrg events RUN_ID
    mrg cancel RUN_ID
    mrg results RUN_ID --output results/
    mrg memory import RESULTS_DIR... --launch '{"data_path": "/datasets/titanic"}'
    mrg policy compile [--check] [--domain NAME] [--out DIR] [--catalog FILE]
    mrg decisions calibrate --question REF --model MODEL --adverse READING --out DIR \\
        (--labels FILE --client JSON | --phoenix URL --use USE)
    mrg catalog approve --catalog FILE [--image TARGET=REF]... [--live [--first-party NAME]...]

A submit resumes from a matching checkpoint unless ``--no-resume`` is given,
as GOVERNOR's ``--resume`` default did; ``--restart-from PHASE`` restarts
from that phase's boundary. ``--param`` values are parsed as JSON where they
parse (``target_score=0.9``), and kept as text otherwise.

Settings (``MRG_*`` environment variables, overridden by the options):
``MRG_ENGINE_URL`` (default ``https://localhost:8443``, the compose stack's
engine on the host's loopback), ``MRG_CA_FILE`` (the CA that signed the
engine's certificate: the compose stack's ``infra/certs/out/ca.crt``; the
system store when unset) and ``MRG_OPERATOR_KEY_FILE`` (the operator's key,
which every command that calls the engine presents, because the engine's run
API answers no one else: the compose stack's
``infra/compose/operator/<stack>/operator.key``, records 0028 and 0030).

``mrg memory import`` sends finished GOVERNOR runs (their ``results/<run>/``
directories) to the engine, which imports their facts as memories for the
data the launch options name (:mod:`governor_mrg_cli.memory`, plan 4.6). It
exits 1 when an inspection halted or found no memory scope.

``mrg policy compile`` needs no engine: it compiles each installed domain's
gateway policy offline (:mod:`governor_mrg_cli.policy`, plan 2.2).
``mrg decisions calibrate`` needs no engine either: it fits a calibration
record from labelled decisions (:mod:`governor_mrg_cli.decisions`, plan 5.4).

``mrg catalog approve`` writes the pinned tool catalog
(:mod:`governor_mrg_cli.catalog`, plan 6.6): ``--image`` needs only the
local Docker daemon, and ``--live`` asks the engine to list the gateway's
shared targets.

Exit codes: 0 when the command worked (for ``--follow``, ``status`` and
``results``, when the run, if it has ended, ended in success), 1 when the run
did not succeed or the engine could not write one of its records (or, for
``results``, is still running or auditing; for ``policy compile
--check``, a compiled file is stale; for ``catalog approve --check``, the
catalog would change), 2 for a usage error
or when the engine refused or could not be reached.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
from collections.abc import Awaitable, Callable, Sequence
from pathlib import Path
from typing import TextIO

from pydantic import Field, SecretStr, ValidationError
from pydantic_settings import BaseSettings, SettingsConfigDict

from governor_core.decisions import FitTargets
from governor_core.engine import TERMINAL_SUCCESS, RunResult
from governor_core.errors import StartupError
from governor_core.policy.pinned import PinnedCatalog
from governor_core.types.json import JsonObject, JsonValue
from governor_core.types.tools import ToolSpec
from governor_mrg_cli import catalog, decisions, memory, policy
from governor_mrg_cli.client import (
    EngineClient,
    EngineError,
    RunStatus,
    RunView,
    SubmitBody,
    Tree,
)
from governor_mrg_cli.paths import UnsafeNameError, safe_join

__all__ = ["CliSettings", "main", "run"]

EXIT_OK = 0
EXIT_RUN_FAILED = 1
EXIT_USAGE = 2

type ClientFactory = Callable[[str, str | bool, SecretStr | None], EngineClient]
"""Builds the engine client from the base URL, the CA to verify against and the operator key."""


class CliSettings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="MRG_", extra="ignore", frozen=True)

    engine_url: str = Field(default="https://localhost:8443", min_length=1)
    ca_file: str | None = Field(default=None, min_length=1)
    operator_key_file: str | None = Field(default=None, min_length=1)
    """The operator's key, which every call to the engine presents (record 0030)."""


class UsageError(Exception):
    pass


def _json_object(text: str, what: str) -> JsonObject:
    try:
        value = json.loads(text)
    except json.JSONDecodeError as exc:
        raise UsageError(f"{what} is not JSON: {exc}") from exc
    if not isinstance(value, dict):
        raise UsageError(f"{what} must be a JSON object")
    return value


def _pairs(items: Sequence[str], what: str) -> list[tuple[str, str]]:
    pairs = []
    for item in items:
        key, sep, value = item.partition("=")
        if not sep or not key:
            raise UsageError(f"{what} {item!r} is not KEY=VALUE")
        pairs.append((key, value))
    return pairs


def _param_value(text: str) -> JsonValue:
    try:
        value: JsonValue = json.loads(text)
    except json.JSONDecodeError:
        return text
    return value


def _launch_and_parameters(args: argparse.Namespace) -> tuple[JsonObject, JsonObject]:
    """The ``--launch``/``--launch-file`` options and the ``--params``/``--param`` parameters."""
    if args.launch is not None and args.launch_file is not None:
        raise UsageError("give --launch or --launch-file, not both")
    launch: JsonObject = {}
    if args.launch is not None:
        launch = _json_object(args.launch, "--launch")
    elif args.launch_file is not None:
        try:
            text = Path(args.launch_file).read_text("utf-8")
        except OSError as exc:
            raise UsageError(f"cannot read --launch-file: {exc}") from exc
        launch = _json_object(text, "--launch-file")
    parameters = _json_object(args.params, "--params") if args.params else {}
    for key, value in _pairs(args.param, "--param"):
        parameters[key] = _param_value(value)
    return launch, parameters


def submit_body(args: argparse.Namespace) -> SubmitBody:
    """The run request the options describe."""
    launch, parameters = _launch_and_parameters(args)
    models = dict(_pairs(args.model, "--model"))
    if args.no_resume and args.restart_from:
        raise UsageError("--restart-from already starts from a named phase; drop --no-resume")
    try:
        return SubmitBody(
            run_id=args.run_id,
            launch_options=launch,
            parameters=parameters,
            models=models,
            resume=not args.no_resume,
            restart_from=args.restart_from,
        )
    except ValidationError as exc:
        raise UsageError(str(exc)) from exc


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="mrg", description="Run workflows on mr-governor.")
    parser.add_argument("--engine", help="the engine's run API (MRG_ENGINE_URL)")
    parser.add_argument("--ca-file", help="the CA bundle for the engine (MRG_CA_FILE)")
    commands = parser.add_subparsers(dest="command", required=True)

    submit = commands.add_parser("submit", help="submit a run")
    submit.add_argument("--run-id", help="the run's id (generated when omitted)")
    submit.add_argument("--launch", help="launch options, a JSON object")
    submit.add_argument("--launch-file", help="launch options from a JSON file")
    submit.add_argument("--params", help="run parameters, a JSON object")
    submit.add_argument(
        "--param", action="append", default=[], metavar="KEY=VALUE", help="one run parameter"
    )
    submit.add_argument(
        "--model", action="append", default=[], metavar="TIER=MODEL", help="bind a model tier"
    )
    submit.add_argument("--no-resume", action="store_true", help="never resume a checkpoint")
    submit.add_argument("--restart-from", metavar="PHASE", help="restart from this phase")
    submit.add_argument("--follow", action="store_true", help="follow events until it ends")

    for name, text in (
        ("status", "show a run's status and result"),
        ("events", "follow a run's events from its start"),
        ("cancel", "cancel a run"),
    ):
        command = commands.add_parser(name, help=text)
        command.add_argument("run_id")

    results = commands.add_parser("results", help="show a run's result and fetch its files")
    results.add_argument("run_id")
    results.add_argument(
        "--output", help="download the run's records and artifacts under OUTPUT/<run_id>/"
    )

    memory_parser = commands.add_parser("memory", help="learned memory")
    memory_commands = memory_parser.add_subparsers(dest="memory_command", required=True)
    imp = memory_commands.add_parser(
        "import", help="import finished GOVERNOR runs (results directories) as memories"
    )
    imp.add_argument("directories", nargs="+", metavar="RESULTS_DIR")
    imp.add_argument("--launch", help="launch options naming the runs' data, a JSON object")
    imp.add_argument("--launch-file", help="launch options from a JSON file")
    imp.add_argument("--params", help="run parameters for the inspection, a JSON object")
    imp.add_argument(
        "--param", action="append", default=[], metavar="KEY=VALUE", help="one run parameter"
    )

    policy_parser = commands.add_parser("policy", help="the gateway's compiled policy")
    policy_commands = policy_parser.add_subparsers(dest="policy_command", required=True)
    compile_ = policy_commands.add_parser(
        "compile", help="compile each domain's roles into gateway policy (offline)"
    )
    compile_.add_argument(
        "--out",
        default=str(policy.DEFAULT_OUT),
        help=f"write under OUT/<domain>/ (default {policy.DEFAULT_OUT})",
    )
    compile_.add_argument(
        "--domain", action="append", default=[], help="only this domain (repeatable)"
    )
    compile_.add_argument(
        "--check", action="store_true", help="write nothing; exit 1 if a file is stale"
    )
    compile_.add_argument(
        "--catalog", help="the pinned tool catalog, which must approve every role's tools"
    )

    catalog_parser = commands.add_parser("catalog", help="the pinned tool catalog (plan 6.6)")
    catalog_commands = catalog_parser.add_subparsers(dest="catalog_command", required=True)
    approve = catalog_commands.add_parser(
        "approve", help="approve images and live targets into the catalog (its only writer)"
    )
    approve.add_argument("--catalog", required=True, help="the catalog file to update")
    approve.add_argument(
        "--image",
        action="append",
        default=[],
        metavar="TARGET=REF",
        help="approve a per-run image, listed offline (repeatable)",
    )
    approve.add_argument(
        "--live",
        action="store_true",
        help="approve every other target, as the engine lists it through the gateway",
    )
    approve.add_argument(
        "--first-party",
        action="append",
        default=[],
        metavar="TARGET",
        help="a live target that is first-party (others are third-party)",
    )
    approve.add_argument(
        "--check", action="store_true", help="write nothing; exit 1 if the catalog would change"
    )

    decisions_parser = commands.add_parser("decisions", help="decision-model calibration")
    decisions_commands = decisions_parser.add_subparsers(dest="decisions_command", required=True)
    cal = decisions_commands.add_parser(
        "calibrate", help="fit a calibration record for one question version and model"
    )
    cal.add_argument("--question", required=True, help="the question version, NAME@vN")
    cal.add_argument("--model", required=True, help="the exact model id the record is for")
    cal.add_argument(
        "--adverse", required=True, help="how answers read as adverse: when:false, options:A,B"
    )
    cal.add_argument("--out", required=True, help="the directory to write the record in")
    cal.add_argument("--labels", help="a JSON-lines file of labelled examples (asks --client)")
    cal.add_argument("--client", help="the decisions adapter for --labels, a JSON selection")
    cal.add_argument("--phoenix", help="Phoenix's base URL, to read labelled decision spans")
    cal.add_argument("--phoenix-ca", help="the CA bundle for --phoenix")
    cal.add_argument("--project", default="governor", help="the Phoenix project")
    cal.add_argument("--use", help="the use whose decision spans to read (with --phoenix)")
    cal.add_argument("--label", default="adverse", help="the annotation name with the label")
    cal.add_argument("--dataset-name", help="the Phoenix dataset to create")
    cal.add_argument("--max-fpr", type=float, default=0.05, help="false positive rate target")
    cal.add_argument("--max-miss", type=float, default=0.05, help="miss rate target")
    cal.add_argument("--provisional", action="store_true", help="mark the record provisional")
    cal.add_argument("--basis", help="the record's basis text (generated when omitted)")
    return parser


def _calibrate(args: argparse.Namespace, out: TextIO) -> int:
    try:
        targets = FitTargets(max_false_positive_rate=args.max_fpr, max_miss_rate=args.max_miss)
    except ValidationError as exc:
        raise UsageError(str(exc)) from exc
    client = _json_object(args.client, "--client") if args.client else None
    request = decisions.CalibrateRequest(
        question=args.question,
        model=args.model,
        adverse=args.adverse,
        out=Path(args.out),
        targets=targets,
        provisional=args.provisional,
        basis=args.basis,
        labels=Path(args.labels) if args.labels else None,
        client=client,
        phoenix=args.phoenix,
        project=args.project,
        use=args.use,
        label=args.label,
        dataset_name=args.dataset_name,
        phoenix_ca=args.phoenix_ca,
    )
    asyncio.run(decisions.run_calibrate(request, questions=decisions.all_questions(), out=out))
    return EXIT_OK


def _policy(args: argparse.Namespace, out: TextIO) -> int:
    pinned = None
    if args.catalog is not None:
        try:
            pinned = PinnedCatalog.model_validate_json(Path(args.catalog).read_bytes())
        except (OSError, ValidationError) as exc:
            raise UsageError(f"cannot read the catalog {args.catalog}: {exc}") from exc
    stale = policy.compile_policies(
        Path(args.out), domains=args.domain, check=args.check, catalog=pinned, stdout=out
    )
    if args.check and stale:
        print("the compiled policy is stale: run `make policy`", file=out)
        return EXIT_RUN_FAILED
    return EXIT_OK


def _approve(
    args: argparse.Namespace,
    connect: Callable[[SecretStr | None], EngineClient],
    out: TextIO,
    docker: catalog.DockerCli | None,
    operator_key_file: str | None,
) -> int:
    images = [catalog.parse_image(text) for text in args.image]
    if args.first_party and not args.live:
        raise catalog.ApprovalError("--first-party applies only with --live")
    # Only --live calls the engine, so only it needs the operator's key.
    client = connect(_operator_key(operator_key_file) if args.live else None)
    live: Callable[[], Awaitable[tuple[ToolSpec, ...]]] | None = None
    if args.live:
        live = client.shared_tools

    async def go() -> bool:
        async with client:
            return await catalog.approve(
                Path(args.catalog),
                images=images,
                live=live,
                first_party=args.first_party,
                check=args.check,
                docker=docker,
                stdout=out,
            )

    changed = asyncio.run(go())
    return EXIT_RUN_FAILED if args.check and changed else EXIT_OK


def _operator_key(path: str | None) -> SecretStr:
    """The operator's key, which the engine's run API requires (records 0028 and 0030)."""
    if path is None:
        raise UsageError("calling the engine needs the operator's key: set MRG_OPERATOR_KEY_FILE")
    try:
        key = Path(path).read_text("utf-8").strip()
    except OSError as exc:
        raise UsageError(f"cannot read the operator key {path}: {exc}") from exc
    if not key:
        raise UsageError(f"the operator key {path} is empty")
    return SecretStr(key)


def _summary(result: RunResult) -> str:
    lines = [
        f"run {result.run_id}: {result.termination_reason}",
        f"  start: {result.start.value}"
        + (f" from {result.source_run}" if result.source_run else ""),
    ]
    if result.error:
        lines.append(f"  error: {result.error}")
    visits = sorted((*result.attempts, *result.committed), key=lambda v: v.visit)
    for visit in visits:
        kept = "" if visit in result.committed else " (pruned)"
        lines.append(f"  visit {visit.visit}: {visit.phase} -> {visit.trigger}{kept}")
    lines.append(
        f"  backtracks: {result.backtracks}, tool calls: {result.tool_calls}, "
        f"cost: ${result.cost.usd}"
    )
    if result.denials:
        lines.append(f"  denials: {len(result.denials)}")
    if result.domain_outcome:
        lines.append("  outcome: " + json.dumps(result.domain_outcome, sort_keys=True))
    return "\n".join(lines)


def _exit_for(view: RunView) -> int:
    if view.records_error is not None:
        return EXIT_RUN_FAILED
    if view.result is None:
        return EXIT_OK
    return EXIT_OK if view.result.termination_reason == TERMINAL_SUCCESS else EXIT_RUN_FAILED


def _print_result(view: RunView, out: TextIO) -> None:
    if view.result is not None:
        print(_summary(view.result), file=out)
    if view.records_error is not None:
        print(f"  records not written: {view.records_error}", file=out)


async def _follow(client: EngineClient, run_id: str, out: TextIO) -> int:
    # The stream ends only once the run is finished, its records written (record 0031).
    async for event in client.events(run_id):
        print(f"{event.event} {event.data}", file=out, flush=True)
    view = await client.status(run_id)
    _print_result(view, out)
    return _exit_for(view)


def _safe_path(root: Path, name: str) -> Path:
    """``root/name``, refusing a name that would leave ``root``."""
    try:
        return safe_join(root, name)
    except UnsafeNameError:
        raise EngineError(f"the engine sent an unsafe entry name {name!r}") from None


async def _download(client: EngineClient, run_id: str, output: Path, out: TextIO) -> None:
    for tree in Tree:
        try:
            listing = await client.files(run_id, tree)
        except EngineError as exc:
            if tree is not Tree.ARTIFACTS or exc.status != 409:
                raise
            # The output guard has not cleared them (G6, plan 6.5): the records still come.
            print(f"artifacts not fetched: {exc}", file=out)
            continue
        for name in listing.names:
            target = _safe_path(output / run_id / tree.value, name)
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(await client.read_file(run_id, tree, name))
            print(f"wrote {target}", file=out)


async def _results(client: EngineClient, run_id: str, output: str | None, out: TextIO) -> int:
    """The run's summary, and its files under ``output``.

    The engine knows only the runs its own process ran; a run an earlier
    engine process finished is still on the run store, so with ``output`` its
    files are fetched without the summary.
    """
    try:
        view = await client.status(run_id)
    except EngineError as exc:
        if exc.status != 404 or not output:
            raise
        print(f"run {run_id} is not in this engine's memory; fetching its files", file=out)
        await _download(client, run_id, Path(output), out)
        return EXIT_OK
    if view.status is not RunStatus.FINISHED or view.result is None:
        print(f"run {view.run_id} is still {view.status.value}", file=out)
        return EXIT_RUN_FAILED
    _print_result(view, out)
    if output:
        await _download(client, view.run_id, Path(output), out)
    return _exit_for(view)


async def _memory_import(client: EngineClient, args: argparse.Namespace, out: TextIO) -> int:
    launch, parameters = _launch_and_parameters(args)
    try:
        stored = await memory.import_history(
            client,
            [Path(d) for d in args.directories],
            launch_options=launch,
            parameters=parameters,
            out=out,
        )
    except memory.SourceError as exc:
        raise UsageError(str(exc)) from exc
    except ValidationError as exc:
        raise UsageError(f"the directories cannot be imported together: {exc}") from exc
    return EXIT_OK if stored else EXIT_RUN_FAILED


async def _command(args: argparse.Namespace, client: EngineClient, out: TextIO) -> int:
    async with client:
        match args.command:
            case "submit":
                view = await client.submit(submit_body(args))
                print(f"submitted {view.run_id}", file=out, flush=True)
                if args.follow:
                    return await _follow(client, view.run_id, out)
                return EXIT_OK
            case "status":
                view = await client.status(args.run_id)
                print(f"run {view.run_id}: {view.status.value}", file=out)
                _print_result(view, out)
                return _exit_for(view)
            case "events":
                return await _follow(client, args.run_id, out)
            case "cancel":
                view = await client.cancel(args.run_id)
                print(f"cancelling {view.run_id}", file=out)
                return EXIT_OK
            case "results":
                return await _results(client, args.run_id, args.output, out)
            case "memory":
                return await _memory_import(client, args, out)
    raise UsageError(f"unknown command {args.command!r}")


def _default_client(
    base_url: str, verify: str | bool, operator_key: SecretStr | None
) -> EngineClient:
    return EngineClient(base_url, verify=verify, operator_key=operator_key)


def run(
    argv: Sequence[str],
    *,
    out: TextIO = sys.stdout,
    err: TextIO = sys.stderr,
    settings: CliSettings | None = None,
    client_factory: ClientFactory = _default_client,
    docker: catalog.DockerCli | None = None,
) -> int:
    """Run ``mrg`` with ``argv``; the exit code. ``docker`` replaces the host's
    ``docker`` command for ``catalog approve``."""
    args = _parser().parse_args(list(argv))
    if args.command == "policy":
        try:
            return _policy(args, out)
        except policy.UnapprovedToolsError as exc:
            print(f"mrg: {exc}", file=err)
            return EXIT_RUN_FAILED
        except (StartupError, ValueError, UsageError) as exc:
            # an unknown domain, an invalid lifecycle, an unreadable catalog
            print(f"mrg: {exc}", file=err)
            return EXIT_USAGE
    if args.command == "decisions":
        try:
            return _calibrate(args, out)
        except (UsageError, decisions.CalibrateError, StartupError) as exc:
            print(f"mrg: {exc}", file=err)
            return EXIT_USAGE
    settings = settings or CliSettings()  # fields come from the environment
    base_url = args.engine or settings.engine_url
    ca_file = args.ca_file or settings.ca_file
    if args.command == "catalog":
        try:
            return _approve(
                args,
                lambda key: client_factory(base_url, ca_file or True, key),
                out,
                docker,
                settings.operator_key_file,
            )
        except (catalog.ApprovalError, EngineError, UsageError) as exc:
            print(f"mrg: {exc}", file=err)
            return EXIT_USAGE
    try:
        if args.command == "submit":
            submit_body(args)  # refuse bad options before connecting
        elif args.command == "memory":
            _launch_and_parameters(args)
        key = _operator_key(settings.operator_key_file)
        return asyncio.run(_command(args, client_factory(base_url, ca_file or True, key), out))
    except UsageError as exc:
        print(f"mrg: {exc}", file=err)
        return EXIT_USAGE
    except EngineError as exc:
        print(f"mrg: {exc}", file=err)
        return EXIT_USAGE


def main() -> None:
    raise SystemExit(run(sys.argv[1:]))
