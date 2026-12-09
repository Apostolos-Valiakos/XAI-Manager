"""
One-off migration: move flat report files into per-report folders.

    reports/XAIR-20260909-B681C5.json         ->  reports/XAIR-20260909-B681C5/XAIR-20260909-B681C5.json
    reports/XAIR-20260909-B681C5_shap.png     ->  reports/XAIR-20260909-B681C5/XAIR-20260909-B681C5_shap.png

Plot links inside each JSON report ("reports/<file>") are rewritten to
"reports/<report_id>/<file>". The DB columns json_path/pdf_path are updated
separately by the Flask-Migrate migration (flask db upgrade).

Safe to run repeatedly: already-migrated files are left alone.

Usage:
    python migrate_reports_to_folders.py              # migrate ./reports
    python migrate_reports_to_folders.py --dry-run    # only print what would happen
    python migrate_reports_to_folders.py --reports-dir /app/reports
"""
import argparse
import json
import re
import shutil
from pathlib import Path

REPORT_ID_RE = re.compile(r"^XAIR-\d{8}-[0-9A-F]{6}")
FLAT_LINK_RE = re.compile(r"^reports/([^/]+)$")


def _rewrite_links(value, report_id):
    """Recursively rewrite 'reports/<file>' strings to 'reports/<report_id>/<file>'."""
    if isinstance(value, dict):
        return {k: _rewrite_links(v, report_id) for k, v in value.items()}
    if isinstance(value, list):
        return [_rewrite_links(v, report_id) for v in value]
    if isinstance(value, str):
        m = FLAT_LINK_RE.match(value)
        if m:
            return f"reports/{report_id}/{m.group(1)}"
    return value


def migrate(reports_dir: Path, dry_run: bool) -> None:
    moved, skipped = 0, []
    report_ids = {p.name for p in reports_dir.iterdir() if p.is_dir() and REPORT_ID_RE.fullmatch(p.name)}
    for f in sorted(p for p in reports_dir.iterdir() if p.is_file()):
        m = REPORT_ID_RE.match(f.name)
        if not m:
            skipped.append(f.name)
            continue
        target = reports_dir / m.group(0) / f.name
        if target.exists():
            skipped.append(f"{f.name} (already exists in {m.group(0)}/)")
            continue
        print(f"move  {f.name}  ->  {m.group(0)}/{f.name}")
        report_ids.add(m.group(0))
        if not dry_run:
            target.parent.mkdir(exist_ok=True)
            shutil.move(str(f), str(target))
        moved += 1

    rewritten = 0
    for rid in sorted(report_ids):
        json_file = reports_dir / rid / f"{rid}.json"
        if not json_file.exists():
            # Dry run: the JSON is still sitting in the flat layout.
            json_file = reports_dir / f"{rid}.json"
            if not json_file.exists():
                continue
        data = json.loads(json_file.read_text(encoding="utf-8"))
        new = _rewrite_links(data, rid)
        if new != data:
            print(f"links {rid}.json")
            if not dry_run:
                json_file.write_text(json.dumps(new, indent=2, ensure_ascii=False), encoding="utf-8")
            rewritten += 1

    print(f"\n{'[dry run] ' if dry_run else ''}moved {moved} file(s), rewrote links in {rewritten} JSON report(s)")
    if skipped:
        print("left in place (not a report file or already migrated):")
        for name in skipped:
            print(f"  {name}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--reports-dir", default="reports", type=Path)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()
    if not args.reports_dir.is_dir():
        raise SystemExit(f"{args.reports_dir} is not a directory")
    migrate(args.reports_dir, args.dry_run)
