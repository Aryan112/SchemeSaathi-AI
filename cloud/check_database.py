"""Create and verify only the new account tables. No data migration or Gemini calls."""
from .store import Database

db=None
try:
    db=Database()
    db.initialize()
    with db.connect() as conn:
        version=conn.execute("SHOW server_version").fetchone()[0]
        tables=conn.execute("SELECT tablename FROM pg_tables WHERE schemaname=current_schema() AND tablename IN ('ss_users','ss_sessions','ss_saved','ss_progress','ss_quota') ORDER BY tablename").fetchall()
    if len(tables)!=5:raise RuntimeError("Missing tables")
    print("PostgreSQL connected:",version)
    print("Account storage tables ready:",len(tables))
    print("Existing local SQLite database unchanged. No Gemini requests made.")
except Exception as exc:
    print("Database check failed:",type(exc).__name__)
    print("Check your DATABASE_URL, Neon project, and internet connection. Do not share the connection string.")
    raise SystemExit(1)

finally:
    if db is not None:db.close()
