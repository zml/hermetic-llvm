#!/usr/bin/env bash
set -euo pipefail

read -r -a shards <<< "${SHARDS}"
if [[ "${#shards[@]}" -ne 3 ]]; then
  echo "expected 3 bitcode shards, got ${#shards[@]}" >&2
  exit 1
fi

tmpdir="$(mktemp -d "${TMPDIR:-/tmp}/module-split-starlark-test.XXXXXX")"
trap 'rm -rf "${tmpdir}"' EXIT

objs=()
idx=0
for bc in "${shards[@]}"; do
  obj="${tmpdir}/part_${idx}.o"
  "${CLANG}" -x ir -O3 -fPIC -Wno-override-module -c "${bc}" -o "${obj}"
  objs+=("${obj}")
  idx=$((idx + 1))
done

# Collect all globally-defined and undefined symbols across the compiled shards.
"${LLVM_NM}" --defined-only --extern-only --format=just-symbols "${objs[@]}" \
  | grep -v '^$' | grep -v ':$' | sort -u >"${tmpdir}/defined.txt"
"${LLVM_NM}" --undefined-only --format=just-symbols "${objs[@]}" \
  | grep -v '^$' | grep -v ':$' | sort -u >"${tmpdir}/undefined.txt"

# Verify that `main` (or `_main` on Mach-O) is externally defined.
if ! grep -Eq '^_?main$' "${tmpdir}/defined.txt"; then
  echo "expected external symbol main in compiled shards, got:" >&2
  cat "${tmpdir}/defined.txt" >&2
  exit 1
fi

# Verify every cross-shard undefined symbol is resolved by another shard.
comm -23 "${tmpdir}/undefined.txt" "${tmpdir}/defined.txt" >"${tmpdir}/unresolved.txt"
if [[ -s "${tmpdir}/unresolved.txt" ]]; then
  echo "found unresolved cross-shard symbols:" >&2
  cat "${tmpdir}/unresolved.txt" >&2
  exit 1
fi
