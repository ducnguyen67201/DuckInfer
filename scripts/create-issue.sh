#!/bin/sh
set -eu

usage() {
    printf 'Usage: %s "Issue title" <body.md | -> [--label NAME]...\n' "$0" >&2
    exit 2
}

infer_label() {
    printf '%s\n' "$1" | LC_ALL=C awk '
        { title = title " " tolower($0) }
        END {
            ends_in_question_mark = title ~ /\?[[:space:]]*$/
            gsub(/[^[:alnum:]_]+/, " ", title)
            sub(/^ /, "", title)

            if (title ~ /^(doc|docs|document|documentation|readme)( |$)/ ||
                title ~ /^(add|clarify|fix|improve|update|write) (the )?(docs|documentation|readme)( |$)/) {
                print "documentation"
            } else if (title ~ /^(bug|bugfix|crash|fix|regression)( |$)/) {
                print "bug"
            } else if (ends_in_question_mark || title ~ /^(question|how|why)( |$)/) {
                print "question"
            } else {
                print "enhancement"
            }
        }
    '
}

validate_labels() {
    available_labels=
    newline='
'
    while [ "$#" -gt 0 ]; do
        if [ "$#" -lt 2 ] || [ "$1" != --label ]; then
            usage
        fi

        label=$2
        case "$label" in
            ''|*,*|*"$newline"*)
                printf 'Pass one non-empty label name per --label.\n' >&2
                exit 2
                ;;
        esac

        if [ -z "$available_labels" ] &&
            ! available_labels=$(gh label list --repo "$repo" --limit 1000 \
                --json name --jq '.[].name' </dev/null); then
            printf 'Could not list labels for %s.\n' "$repo" >&2
            exit 1
        fi

        if ! printf '%s\n' "$available_labels" | grep -Fqx -e "$label"; then
            printf 'Unknown DuckInfer label "%s".\n' "$label" >&2
            exit 2
        fi
        shift 2
    done
}

if [ "$#" -lt 2 ] || [ -z "$1" ]; then
    usage
fi

repo=ducnguyen67201/DuckInfer
title=$1
body_file=$2
shift 2

if [ "$#" -eq 0 ]; then
    inferred_label=$(infer_label "$title")
    set -- --label "$inferred_label"
fi

validate_labels "$@"

exec gh issue create \
    --repo "$repo" \
    --title="$title" \
    --body-file="$body_file" \
    "$@"
