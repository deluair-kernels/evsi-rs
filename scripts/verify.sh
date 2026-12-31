#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
if [[ -d .github/workflows ]] && [[ -n "$(find .github/workflows -iname '*.y*ml' -print -quit)" ]]; then
    echo "Hosted workflows forbidden" >&2
    exit 1
fi
if git ls-files | grep -E '(^|/)(\.status|\.prompt\.txt|\.runner\.sh|\.run\.log|\.events\.jsonl|\.last\.md|[^/]*\.DONE|target/.*|__pycache__/.*)$'; then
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
clang "$native" -std=c11 -Wall -Wextra -Werror -O3 benchmarks/reference.c -lm -o target/reference
if [[ -n "${PYTHON:-}" ]]; then
    "$PYTHON" benchmarks/check.py
else
    uv --no-config --cache-dir target/uv-cache run --no-project --with numpy==2.6.0 --with scipy==1.18.1 python benchmarks/check.py
fi
