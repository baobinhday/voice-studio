#!/bin/sh
# Check the credentials that nginx reads from the environment. Never print their values.
set -eu

fail() {
    echo "voice-studio-web: $1" >&2
    exit 1
}

[ -n "${WEB_PASSWORD:-}" ] || fail "WEB_PASSWORD is required"
[ -n "${ENGINE_API_KEY:-}" ] || fail "ENGINE_API_KEY is required"

# The key is written into the nginx configuration, so allow only characters that are safe there.
case "$ENGINE_API_KEY" in
    *[!A-Za-z0-9_-]*) fail "ENGINE_API_KEY may contain only letters, digits, '-' and '_'" ;;
esac
