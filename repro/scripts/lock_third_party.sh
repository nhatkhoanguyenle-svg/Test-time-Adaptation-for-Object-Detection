#!/usr/bin/env bash
out=repro/envs/third_party.lock
: > "$out"
for d in third_party/*/; do
echo "$(basename "$d") $(git -C "$d" rev-parse HEAD)" >> "$out"
done
cat "$out"
