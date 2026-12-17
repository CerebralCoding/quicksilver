# Resolve each edge from the active project lock, including versioned slots.
ql_package=$(cd -P "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
ql_parent=quicklean
case "$ql_package" in
    */.quickpack/libs/*)
        ql_parent=${ql_package##*/}
        ql_project=${ql_package%/.quickpack/libs/*} ;;
    *)
        if [[ -n ${QUICKPACK_ROOT:-} ]]; then
            ql_project=$(cd "$QUICKPACK_ROOT/.." && pwd -P)
        elif [[ -d $ql_package/.quickpack ]]; then
            ql_project=$ql_package
        else
            ql_project=$(cd "$ql_package/../.." && pwd -P)
        fi ;;
esac
ql_resolve() (
    cd "$ql_project" || exit 1
    qpk_bin=${QPK_BIN:-qpk}
    if [[ -z ${QPK_BIN:-} && -x ./zig-out/bin/qpk ]]; then qpk_bin=./zig-out/bin/qpk; fi
    path=$("$qpk_bin" path "$1" --from "$ql_parent") || exit 1
    [[ -f $path/quickpack.yaml ]] || exit 1
    cd "$path" && pwd -P
)
ZIGLEAN=$(ql_resolve ziglean) && METALEAN=$(ql_resolve metalean) && CLANGLEAN=$(ql_resolve clanglean) || {
    echo "Missing QuickLean dependencies in $ql_project. Run qpk install quicklean from the repository or qpk install inside QuickLean." >&2
    exit 1
}
export ZIGLEAN METALEAN CLANGLEAN
