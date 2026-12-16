#!/usr/bin/env bash
set -eu
cp "$QL_RECEIPT" "$QL_OUTPUT/verification.json"
cat "$QL_RECEIPT" >&2
echo >&2
