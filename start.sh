#!/usr/bin/env bash
set -euo pipefail
root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
action=start
case "${1:-}" in
    --plan) action=plan; shift ;;
    --prepare-only) action=prepare; shift ;;
    --distribute-image) action=distribute-image; shift ;;
esac
exec python3 -B "$root/cluster.py" "$action" "$@"
