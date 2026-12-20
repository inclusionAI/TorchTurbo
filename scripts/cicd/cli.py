"""Unified command-line interface for TorchTurbo CI."""

from __future__ import annotations

import argparse
import json
import os
import sys

from .contracts.base import (
    PROFILE_NAMES,
    SCHEMA_VERSION,
    Diagnostic,
    DiagnosticError,
)
from .contracts.planner_contract import ExecutionPlan, PlannerOutput
from .tools.json_io import (
    append_github_output,
    canonical_json,
    read_lines,
    write_json_output,
)
from .tools.repository import repository_root


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python3 -m cicd",
        description=__doc__,
    )
    commands = parser.add_subparsers(dest="command", required=True)

    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--output", default="")

    classify = commands.add_parser("classify", help="Classify changed files.")
    classify.add_argument("--changed-files", default="-")

    plan = commands.add_parser("plan", help="Build an execution plan.", parents=[common])
    plan.add_argument("--ci-type", choices=PROFILE_NAMES, default="pull_request")
    plan.add_argument("--image-binding", action="append", default=[], metavar="IMAGE_ID=DIGEST_REF")
    plan.add_argument("--image-filter", default="")
    plan.add_argument("--image-exclude", default="")
    plan.add_argument("--target-filter", default="")

    commands.add_parser("execute", help="Execute one planned job.", add_help=False)
    commands.add_parser("gate", help="Evaluate a plan and its job results.", add_help=False)

    image = commands.add_parser("image", help="Manage runtime images.")
    image_commands = image.add_subparsers(dest="image_command", required=True)
    image_plan = image_commands.add_parser("plan", help="Select changed images.", parents=[common])
    image_plan.add_argument("--changed-files", required=True)
    image_plan.add_argument("--allow-unmapped", action="store_true")

    image_build = image_commands.add_parser("build", help="Build or reuse an image.", parents=[common])
    selector = image_build.add_mutually_exclusive_group(required=True)
    selector.add_argument("--image")
    selector.add_argument("--dockerfile")
    image_build.add_argument("--max-jobs", default="auto")
    image_build.add_argument("--force", action="store_true")

    image_promote = image_commands.add_parser("promote", help="Promote a tested image.", parents=[common])
    image_promote.add_argument("--image", required=True)
    image_promote.add_argument("--digest", default="")
    image_promote.add_argument("--dry-run", action="store_true")
    return parser


def _parse_image_bindings(values: list[str]) -> dict[str, str]:
    bindings: dict[str, str] = {}
    for value in values:
        image_id, separator, digest_ref = value.partition("=")
        if not separator or not image_id or not digest_ref:
            raise DiagnosticError(
                [
                    Diagnostic(
                        code="invalid-image-binding",
                        location="image_binding",
                        message=f"bad --image-binding {value!r}; expected IMAGE_ID=DIGEST_REF",
                    )
                ]
            )
        bindings[image_id] = digest_ref
    return bindings


def _run_classify(args: argparse.Namespace) -> int:
    from .tools.changed_files import classify_changes

    try:
        paths = read_lines(args.changed_files)
    except OSError as exc:
        print(f"cannot read changed-file list: {exc}", file=sys.stderr)
        return 2
    print(classify_changes(paths, root=repository_root()).value)
    return 0


def _run_plan(args: argparse.Namespace) -> int:
    from .execution.producer.config import load_config
    from .execution.producer.matrix import github_outputs
    from .execution.producer.planner import PlanOptions, build_plan

    root = repository_root()
    plan: ExecutionPlan | None = None
    errors: tuple[Diagnostic, ...] = ()
    try:
        options = PlanOptions(
            ci_type=args.ci_type,
            image_filter=args.image_filter,
            image_exclude=args.image_exclude,
            target_filter=args.target_filter,
            image_bindings=_parse_image_bindings(args.image_binding),
        )
        config = load_config(root)
        plan = build_plan(config, options)
    except Exception as exc:  # noqa: BLE001 - CLI reports unexpected failures
        print(f"::error::{exc}", file=sys.stderr)
        errors = (
            Diagnostic(
                code="plan-failed",
                location="plan",
                message=str(exc),
            ),
        )
    output = PlannerOutput(
        schema_version=SCHEMA_VERSION,
        status="ready" if not errors else "failed",
        errors=errors,
        plan=plan,
    )
    write_json_output(args.output, output.to_dict(), emit_stdout=False)
    if plan is None:
        return 1
    append_github_output(github_outputs(plan))
    if not (args.output or os.environ.get("GITHUB_OUTPUT")):
        print(canonical_json(plan.to_dict()))
    return 0


def _run_image_plan(args: argparse.Namespace) -> int:
    from .execution.producer.config import load_config
    from .image.changed_images import (
        deleted_dockerfiles,
        select_changed_images,
        unmapped_dockerfiles,
    )

    root = repository_root()
    changed = read_lines(args.changed_files)
    config = load_config(root)
    specs = select_changed_images(
        config.image_specs.values(),
        changed_files=changed,
        root=root,
        allow_unmapped=args.allow_unmapped,
    )
    deleted_count = len(deleted_dockerfiles(changed, root=root))
    unmapped = unmapped_dockerfiles(
        config.image_specs.values(),
        changed_files=changed,
        root=root,
    )
    matrix = {"include": [{"image_id": spec.image_id} for spec in specs]}
    write_json_output(args.output, matrix)
    append_github_output(
        {
            "image_jobs": json.dumps(matrix, separators=(",", ":")),
            "image_count": len(specs),
            "deleted_count": deleted_count,
            "unmapped_count": len(unmapped),
            "unmapped": ",".join(unmapped),
            "images": ",".join(spec.image_id for spec in specs),
        }
    )
    return 0


def _run_image_build(args: argparse.Namespace) -> int:
    from .execution.producer.config import load_config
    from .image.build_image import get_or_build_image
    from .tools.changed_files import normalize_repo_path

    root = repository_root()
    specs = load_config(root).image_specs
    if args.image is not None:
        spec = specs.get(args.image)
        if spec is None:
            raise ValueError(f"unknown image ID: {args.image!r}")
    else:
        dockerfile = normalize_repo_path(args.dockerfile)
        spec = next(
            (item for item in specs.values() if item.dockerfile == dockerfile),
            None,
        )
        if spec is None:
            raise ValueError(
                f"unknown Dockerfile: {dockerfile!r}; expected a configured " "platforms.*.images.*.build.dockerfile"
            )
    result = get_or_build_image(
        spec,
        root,
        force=args.force,
        jobs=args.max_jobs,
    )
    image = result.image
    write_json_output(args.output, result.to_dict())
    append_github_output(
        {
            "ref": image.ref,
            "digest": image.digest,
            "built": str(result.built).lower(),
            "cache_hit": str(not result.built).lower(),
            "elapsed_seconds": result.elapsed_seconds,
            "image_id": image.image_id,
            "content_hash": result.content_hash,
        }
    )
    return 0


def _run_image_promote(args: argparse.Namespace) -> int:
    from .execution.producer.config import load_config
    from .image.build_image import promote_image, resolve_image

    spec = load_config(repository_root()).image_specs.get(args.image)
    if spec is None:
        raise ValueError(f"unknown image ID: {args.image!r}")
    digest = args.digest or resolve_image(spec).digest
    if args.dry_run:
        print(digest)
        return 0
    result = promote_image(spec, digest)
    write_json_output(args.output, result.to_dict())
    append_github_output(
        {
            "alias": result.alias,
            "digest": result.image.digest,
            "image_id": result.image.image_id,
            "promoted": "true",
        }
    )
    return 0


def main(argv: list[str] | None = None) -> int:
    """Dispatch one CI command."""
    parser = _parser()
    args, rest = parser.parse_known_args(argv)
    if rest and args.command not in {"execute", "gate"}:
        parser.error(f"unrecognized arguments: {' '.join(rest)}")
    if args.command == "classify":
        return _run_classify(args)
    if args.command == "plan":
        return _run_plan(args)
    if args.command == "execute":
        from .execution.consumer.executor import main as execute

        return execute(rest)
    if args.command == "gate":
        from .execution.finalization.gate import main as gate

        return gate(rest)
    handlers = {
        "plan": _run_image_plan,
        "build": _run_image_build,
        "promote": _run_image_promote,
    }
    try:
        return handlers[args.image_command](args)
    except Exception as exc:  # noqa: BLE001 - CLI maps domain errors to exit 2
        print(f"::error::{exc}", file=sys.stderr)
        return 2
