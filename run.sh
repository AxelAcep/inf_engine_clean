#!/usr/bin/env bash
set -euo pipefail

PROJECT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PYTHON="$PROJECT_DIR/.venv/bin/python"

if [[ ! -x "$PYTHON" ]]; then
    echo "Environment .venv belum tersedia. Ikuti setup di README.md." >&2
    exit 1
fi

# ModernGL mencari nama library tanpa versi. Fedora desktop biasanya hanya
# memasang nama .so.1; alias di venv menghindari kebutuhan paket devel/sudo.
if [[ "$(uname -s)" == Linux ]]; then
    NATIVE_DIR="$PROJECT_DIR/.venv/lib/inf-engine-native"
    mkdir -p "$NATIVE_DIR"
    for library in libGL libEGL; do
        for directory in /usr/lib64 /usr/lib/x86_64-linux-gnu /usr/lib/aarch64-linux-gnu /usr/lib; do
            if [[ -f "$directory/$library.so.1" ]]; then
                ln -sf "$directory/$library.so.1" "$NATIVE_DIR/$library.so"
                break
            fi
        done
    done
    export LD_LIBRARY_PATH="$NATIVE_DIR${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
fi

if [[ "${1:-}" == --log ]]; then
    export VRM_STUTTER_LOG=1
    shift
fi
exec "$PYTHON" "$PROJECT_DIR/main.py" "$@"
