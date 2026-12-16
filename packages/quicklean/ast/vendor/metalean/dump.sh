#!/usr/bin/env bash
set -euo pipefail
dir=$(cd "$(dirname "$0")" && pwd -P)
usage() {
    echo 'usage: dump.sh [--std 3.2] [--prefix SYMBOL] [--filter FILE | --inventory] [--file LABEL] [--base BYTES] SOURCE' >&2
    exit 2
}
standard=3.2 prefix= filter= label= base=0 inventory=0
while [[ $# -gt 0 ]]; do
    case $1 in
        --inventory) inventory=1; shift; continue ;;
        --) shift; break ;;
        --*) [[ $# -ge 2 ]] || usage ;;
        *) break ;;
    esac
    case $1 in
        --std) standard=${2#metal} ;;
        --prefix|--tag) prefix=$2 ;;
        --filter) filter=$2 ;;
        --file) label=$2 ;;
        --base) base=$2 ;;
        *) usage ;;
    esac
    shift 2
done
[[ $# == 1 && $1 != -* && $standard =~ ^[0-9]+\.[0-9]+$ ]] || usage
[[ $base =~ ^[[:space:]]*(0|[1-9][0-9]*)[[:space:]]*$ ]] || usage
compiler=(-sdk macosx metal "-std=metal$standard" -fsyntax-only -Xclang -ast-dump=json)
if [[ -n $prefix ]]; then compiler+=(-Xclang -ast-dump-filter -Xclang "$prefix"); fi
args=(-L "$dir" --arg file "${label:-$1}" --argjson base "$base")
if [[ $inventory == 1 ]]; then
    [[ -z $filter && -z $prefix ]] || usage
    args+=(-r -f "$dir/inventory.jq")
elif [[ -n $filter ]]; then
    args+=(-c -f "$filter")
else
    args+=(-c 'include "normalize"; node')
fi
xcrun "${compiler[@]}" "$1" | jq "${args[@]}"
