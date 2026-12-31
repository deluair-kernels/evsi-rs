#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
if [[ -d .github/workflows ]] && [[ -n "$(find .github/workflows -iname '*.y*ml' -print -quit)" ]]; then
    echo "Hosted workflows forbidden" >&2
    exit 1
fi
if git ls-files | grep -E '(^|/)(\.status|\.prompt\.txt|\.runner\.sh|\.run\.log|\.events\.jsonl|\.last\.md|[^/]*\.DONE|target/.*|__pycache__/.*|[^/]*\.(log|dta))$'; then
    exit 1
fi
export RUSTFLAGS="-C target-cpu=native"
export CARGO_TARGET_DIR="$PWD/target"
cargo fmt --all --check
cargo clippy --workspace --all-targets --locked -- -D warnings
cargo build --release --locked --workspace
cargo test --release --locked --workspace
case "$(uname -m)" in
    arm64|aarch64) native="-mcpu=native" ;;
    *) native="-march=native" ;;
esac
export CLANG_FLAGS="-pthread -std=c11 -O3 $native"
clang "$native" -pthread -std=c11 -Wall -Wextra -Werror -O3 benchmarks/reference.c -lm -o target/reference
if [[ -z "${PYTHON:-}" && -x /tmp/sota-venv/bin/python ]]; then
    PYTHON=/tmp/sota-venv/bin/python
fi
"${PYTHON:-python3}" benchmarks/check.py
