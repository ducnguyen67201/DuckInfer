#!/bin/sh
set -eu

if [ "$#" -ne 2 ] || [ -z "$1" ]; then
    printf 'Usage: %s "Issue title" <body.md | ->\n' "$0" >&2
    exit 2
fi

exec gh issue create \
    --repo ducnguyen67201/DuckInfer \
    --title="$1" \
    --body-file="$2"
