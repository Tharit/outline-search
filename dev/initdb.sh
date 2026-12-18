#!/bin/sh
# Dev only (compose.dev.yaml): the one-time setup a superuser does for a real deployment —
# a non-superuser role, its own database, and the pgvector extension in it.
set -eu
psql -v ON_ERROR_STOP=1 -U postgres -d postgres \
  -v pw="$APP_PASSWORD" <<'SQL'
CREATE ROLE outline_search LOGIN PASSWORD :'pw';
CREATE DATABASE outline_search OWNER outline_search;
SQL
psql -v ON_ERROR_STOP=1 -U postgres -d outline_search -c 'CREATE EXTENSION vector;'
