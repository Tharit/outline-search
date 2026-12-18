#!/usr/bin/env bash
# Local Postgres 18 + pgvector for development and the integration tests — no Docker needed.
#
#   scripts/dev-postgres.sh setup   # one-time: micromamba env in .dev/pg, initdb in .dev/data
#   scripts/dev-postgres.sh start   # start on 127.0.0.1:${DEV_PG_PORT:-55432}
#   scripts/dev-postgres.sh stop
#
# Creates (as the local superuser `postgres`):
#   - role `outline_search` (password `outline_search`, NOT superuser)
#   - database `outline_search_test`        owned by it, with `CREATE EXTENSION vector`
#   - database `outline_search_test_novec`  owned by it, WITHOUT the extension
# Then run the tests with:  source scripts/dev-test-env.sh && uv run pytest
# Everything lives in .dev/ (git-ignored). Throwaway credentials, local only.
set -euo pipefail

cd "$(dirname "$0")/.."
DEV=.dev
PGBIN="$DEV/pg/bin"
DATA="$DEV/data"
PORT="${DEV_PG_PORT:-55432}"
MAMBA="${MAMBA:-micromamba}"

psql_su() { "$PGBIN/psql" -h 127.0.0.1 -p "$PORT" -U postgres -v ON_ERROR_STOP=1 -q "$@"; }

case "${1:-}" in
  setup)
    if [ ! -x "$PGBIN/postgres" ]; then
      "$MAMBA" create -p "$DEV/pg" -y -c conda-forge "postgresql=18" "pgvector>=0.8"
    fi
    if [ ! -f "$DATA/PG_VERSION" ]; then
      "$PGBIN/initdb" -D "$DATA" -U postgres --auth=trust --encoding=UTF8 --locale=C.UTF-8 >/dev/null
    fi
    "$0" start
    psql_su -d postgres <<'SQL'
DO $$ BEGIN
  IF NOT EXISTS (SELECT 1 FROM pg_roles WHERE rolname = 'outline_search') THEN
    CREATE ROLE outline_search LOGIN PASSWORD 'outline_search';
  END IF;
END $$;
SQL
    for db in outline_search_test outline_search_test_novec; do
      if ! psql_su -d postgres -tAc "SELECT 1 FROM pg_database WHERE datname='$db'" | grep -q 1; then
        psql_su -d postgres -c "CREATE DATABASE $db OWNER outline_search"
      fi
    done
    psql_su -d outline_search_test -c "CREATE EXTENSION IF NOT EXISTS vector"
    echo "dev postgres ready on 127.0.0.1:$PORT"
    ;;
  start)
    if "$PGBIN/pg_ctl" -D "$DATA" status >/dev/null 2>&1; then
      echo "already running"
    else
      "$PGBIN/pg_ctl" -D "$DATA" -l "$DEV/postgres.log" -w \
        -o "-h 127.0.0.1 -p $PORT -k $(pwd)/$DEV" start >/dev/null
      echo "started on 127.0.0.1:$PORT"
    fi
    ;;
  stop)
    "$PGBIN/pg_ctl" -D "$DATA" -w stop
    ;;
  *)
    echo "usage: $0 setup|start|stop" >&2
    exit 2
    ;;
esac
