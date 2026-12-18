# Source me: points the integration tests at the dev postgres from scripts/dev-postgres.sh.
# Throwaway local credentials only.
export TEST_PGHOST=127.0.0.1
export TEST_PGPORT="${DEV_PG_PORT:-55432}"
export TEST_PGUSER=outline_search
export TEST_PGPASSWORD=outline_search
export TEST_PGDATABASE=outline_search_test
export TEST_PGDATABASE_NOVEC=outline_search_test_novec
# superuser connection, used only by the test that simulates "pgvector missing"
export TEST_PGSUPERUSER=postgres
