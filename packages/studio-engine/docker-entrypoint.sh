#!/bin/sh
# Start the engine with only the hash of the API key: workers inherit the engine's environment.
set -eu

fail() {
    echo "voice-studio-engine: $1" >&2
    exit 1
}

[ -n "${ENGINE_API_KEY:-}" ] || fail "ENGINE_API_KEY is required"
[ "${#ENGINE_API_KEY}" -ge 32 ] || fail "ENGINE_API_KEY must have at least 32 characters"
[ -w /data ] || fail "/data is not writable by user $(id -u)"

VOICE_STUDIO_API_KEY_HASH=$(printf %s "$ENGINE_API_KEY" | sha256sum | cut -d ' ' -f 1)
export VOICE_STUDIO_API_KEY_HASH
unset ENGINE_API_KEY

# tini reaps processes that workers leave behind. It starts after the key is unset, so the key
# is not readable from /proc/1/environ either.
exec tini -- voice-studio-engine
