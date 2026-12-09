"""reports stored in per-report folders

Data-only migration: json_path / pdf_path change from "<file>" to
"<report_id>/<file>" now that every report lives in reports/<report_id>/.
The files themselves are moved by migrate_reports_to_folders.py.

Revision ID: b7c8d9e0f1a2
Revises: a1b2c3d4e5f6
Create Date: 2026-11-16 00:00:00.000000

"""
from alembic import op
import sqlalchemy as sa


# revision identifiers, used by Alembic.
revision = 'b7c8d9e0f1a2'
down_revision = 'a1b2c3d4e5f6'
branch_labels = None
depends_on = None

reports = sa.table(
    'reports',
    sa.column('id', sa.String),
    sa.column('json_path', sa.String),
    sa.column('pdf_path', sa.String),
)


def _rewrite(to_folder: bool):
    conn = op.get_bind()
    rows = conn.execute(sa.select(reports.c.id, reports.c.json_path, reports.c.pdf_path)).fetchall()
    for rid, json_path, pdf_path in rows:
        def fix(p):
            if not p:
                return p
            if to_folder:
                return p if "/" in p else f"{rid}/{p}"
            return p.rsplit("/", 1)[-1]

        new_json, new_pdf = fix(json_path), fix(pdf_path)
        if (new_json, new_pdf) != (json_path, pdf_path):
            conn.execute(
                reports.update()
                .where(reports.c.id == rid)
                .values(json_path=new_json, pdf_path=new_pdf)
            )


def upgrade():
    _rewrite(to_folder=True)


def downgrade():
    _rewrite(to_folder=False)
