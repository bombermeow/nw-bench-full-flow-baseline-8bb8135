#!/usr/bin/env bash
# 核对 C、C++、Python 和 Bash 的格式，供本地检查或 CI 调用。
set -euo pipefail
cd "$(dirname "$0")/.."

for tool in clang-format black shfmt; do
    if ! command -v "$tool" > /dev/null 2>&1; then
        printf 'Missing formatter: %s (see README.md)\n' "$tool" >&2
        exit 2
    fi
done

clang-format --dry-run --Werror src/*.c src/*.h src/*.cpp
black --check --line-length 100 --skip-string-normalization --target-version py39 scripts
shfmt -ln bash -i 4 -ci -bn -sr -d scripts
