"""Build 100% static Vercel snapshot (app/site/data.json + optimal_loan_portfolio.xlsx)."""

from __future__ import annotations

import json
import shutil
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from app.data_service import (
    assert_no_raw_pii_keys,
    extract_client_scoring_model,
    load_overview_payload,
)
from metadata.catalog_loader import load_catalog, resolve_project_path


SITE_DIR = Path(__file__).resolve().parent / "site"


def build_static_snapshot(
    catalog_path: str | Path | None = None,
    site_dir: Path | None = None,
) -> dict[str, Any]:
    """Export static data.json and Excel report to app/site/ for Vercel deployment."""
    catalog = load_catalog(catalog_path)
    out_dir = site_dir or SITE_DIR
    out_dir.mkdir(parents=True, exist_ok=True)

    payload = load_overview_payload(catalog=catalog, runtime_mode="STATIC_VERCEL")
    payload["snapshot_generated_at"] = datetime.now(timezone.utc).isoformat()
    payload["client_scoring_model"] = extract_client_scoring_model(catalog=catalog)
    assert_no_raw_pii_keys(payload, catalog)

    data_json_path = out_dir / "data.json"
    with data_json_path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, ensure_ascii=False, indent=2)

    src_excel = resolve_project_path(catalog["project"]["excel_report_path"])
    if not src_excel.exists():
        raise FileNotFoundError(
            f"Source Excel report not found: {src_excel}. Run `python -m pipeline.run_all` first."
        )
    dst_excel = out_dir / "optimal_loan_portfolio.xlsx"
    shutil.copy2(src_excel, dst_excel)

    return {
        "data_json_path": str(data_json_path),
        "data_json_bytes": data_json_path.stat().st_size,
        "excel_copy_path": str(dst_excel),
        "application_scores_count": len(payload["application_scores"]),
        "portfolio_allocation_count": len(payload["portfolio_allocation"]),
        "efficient_frontier_count": len(payload["efficient_frontier"]),
    }


def main() -> None:
    res = build_static_snapshot()
    print("=" * 72)
    print("STATIC VERCEL SNAPSHOT BUILT SUCCESSFULLY")
    print(f"- data.json : {res['data_json_path']} ({res['data_json_bytes']:,} bytes)")
    print(f"- excel     : {res['excel_copy_path']}")
    print(
        f"- records   : scores={res['application_scores_count']}, "
        f"allocations={res['portfolio_allocation_count']}, "
        f"frontier={res['efficient_frontier_count']}"
    )
    print("=" * 72)


if __name__ == "__main__":
    main()
