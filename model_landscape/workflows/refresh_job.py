from __future__ import annotations

import argparse

from model_landscape.services.refresh_runner import run_refresh_cycle
from model_landscape.services.spark_refresh import build_refresh_repository


def _parse_optional_bool(value: str | None) -> bool:
    normalized = str(value or "").strip().casefold()
    return normalized in {"1", "true", "yes", "y", "on"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Refresh control-plane metrics")
    parser.add_argument("--catalog", "--control_plane_catalog", dest="catalog", required=False)
    parser.add_argument("--schema", "--control_plane_schema", dest="schema", required=False)
    parser.add_argument("--warehouse-id", "--warehouse_id", dest="warehouse_id", required=False)
    parser.add_argument("--model-key", "--model_key", dest="model_key", required=False, default="")
    parser.add_argument(
        "--use-lakebase-read-model",
        "--use_lakebase_read_model",
        dest="use_lakebase_read_model",
        default="false",
        metavar="{true,false}",
    )
    parser.add_argument(
        "--lakebase-instance-name",
        "--lakebase_instance_name",
        dest="lakebase_instance_name",
        required=False,
        default="",
    )
    parser.add_argument(
        "--lakebase-database-name",
        "--lakebase_database_name",
        dest="lakebase_database_name",
        required=False,
        default="",
    )
    parser.add_argument(
        "--lakebase-host", "--lakebase_host", dest="lakebase_host", required=False, default=""
    )
    parser.add_argument(
        "--lakebase-port",
        "--lakebase_port",
        dest="lakebase_port",
        required=False,
        type=int,
        default=5432,
    )
    parser.add_argument(
        "--lakebase-pguser", "--lakebase_pguser", dest="lakebase_pguser", required=False, default=""
    )
    parser.add_argument(
        "--lakebase-password",
        "--lakebase_password",
        dest="lakebase_password",
        required=False,
        default="",
    )
    parser.add_argument(
        "--lakebase-sslmode",
        "--lakebase_sslmode",
        dest="lakebase_sslmode",
        required=False,
        default="require",
    )
    parser.add_argument(
        "--lakebase-schema", "--lakebase_schema", dest="lakebase_schema", required=False, default=""
    )
    parser.add_argument(
        "--scope",
        choices=["scheduler", "bootstrap", "drift_quality", "performance_repair"],
        default="scheduler",
    )
    parser.add_argument("--mode", choices=["auto", "backfill", "incremental"], default="auto")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    use_lakebase_read_model = _parse_optional_bool(args.use_lakebase_read_model)
    effective_scope = args.scope
    if (args.model_key or "").strip() and effective_scope == "scheduler":
        effective_scope = "bootstrap"
    repository = build_refresh_repository(
        warehouse_id=args.warehouse_id or "",
        catalog=args.catalog,
        schema=args.schema,
        use_lakebase_read_model=use_lakebase_read_model,
        lakebase_instance_name=args.lakebase_instance_name or None,
        lakebase_database_name=args.lakebase_database_name or None,
        lakebase_host=args.lakebase_host or None,
        lakebase_port=args.lakebase_port,
        lakebase_pguser=args.lakebase_pguser or None,
        lakebase_password=args.lakebase_password or None,
        lakebase_sslmode=args.lakebase_sslmode or None,
        lakebase_schema=args.lakebase_schema or None,
    )
    counts = run_refresh_cycle(
        repository, model_key=args.model_key, mode=args.mode, scope=effective_scope
    )
    selected_models = int(getattr(counts, "selected_models", counts.models))
    succeeded_models = int(getattr(counts, "succeeded_models", counts.models))
    failed_models = int(getattr(counts, "failed_models", 0))
    skipped_models = int(getattr(counts, "skipped_models", 0))
    failed_model_keys = tuple(getattr(counts, "failed_model_keys", ()))
    failed_errors = dict(getattr(counts, "failed_errors", {}))
    run_ids = tuple(getattr(counts, "run_ids", ()))
    missing_requested = bool(getattr(counts, "missing_requested_model_key", False))
    requested_model_key = str(
        getattr(counts, "requested_model_key", "") or (args.model_key or "").strip()
    )

    summary_parts = [
        f"scope={effective_scope}",
        f"mode={args.mode}",
        f"selected={selected_models}",
        f"succeeded={succeeded_models}",
        f"failed={failed_models}",
        f"skipped={skipped_models}",
        f"models={counts.models}",
        f"drift_rows={counts.drift_rows}",
        f"quality_rows={counts.quality_rows}",
        f"performance_rows={counts.performance_rows}",
        f"incident_rows={counts.incident_rows}",
    ]
    if failed_model_keys:
        summary_parts.append(f"failed_models={','.join(failed_model_keys)}")
    if run_ids:
        summary_parts.append(f"run_ids={','.join(run_ids)}")
    print(f"refresh-control-plane complete: {' '.join(summary_parts)}")

    if missing_requested:
        raise RuntimeError(
            f"Refresh job failed: requested monitor {requested_model_key!r} is not active or does not exist."
        )
    if failed_models > 0:
        error_details = "; ".join(
            f"{key}: {failed_errors.get(key, 'unknown error')}" for key in failed_model_keys
        )
        run_id_detail = f" (run_ids={','.join(run_ids)})" if run_ids else ""
        model_list = ", ".join(failed_model_keys) if failed_model_keys else "unknown"
        detail_suffix = f": {error_details}" if error_details else ""
        raise RuntimeError(
            f"Refresh job failed for {failed_models} of {selected_models} selected monitor(s) "
            f"[{model_list}]{run_id_detail}{detail_suffix}"
        )
    return 0


if __name__ == "__main__":
    main()
