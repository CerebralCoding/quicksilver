#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
fixture='{"inner":[
  {"kind":"FunctionDecl","loc":{"offset":2,"includedFrom":{"file":"other"}},"range":{"begin":{"offset":2},"end":{"offset":4,"tokLen":1}}},
  {"kind":"FunctionDecl","loc":{"offset":6},"range":{"begin":{"offset":6},"end":{"offset":18,"tokLen":1}},"inner":[
    {"kind":"BinaryOperator","type":{"qualType":"float"},"opcode":"-","range":{"begin":{"offset":10},"end":{"offset":14,"tokLen":1}}},
    {"kind":"ImplicitCastExpr","isImplicit":true,"range":{"begin":{"offset":10},"end":{"offset":10,"tokLen":1}}}
  ]}
]}'
actual=$(jq -r --arg file input.metal --argjson base 6 -f inventory.jq <<<"$fixture")
[[ $actual == $'input.metal\t0\t13\tFunctionDecl\t\ninput.metal\t4\t9\tBinaryOperator\t-' ]]
jq -e -L . 'include "normalize"; .inner[1] | node | .children[0] |
    .start == 10 and .stop == 15 and .op == "-" and .ty == "float" and .children == []' <<<"$fixture"
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
cat > "$tmp/xcrun" <<'SH'
#!/usr/bin/env bash
printf '%s\n' "$@" > "$log"
printf '%s\n' "$fixture"
exit "${status_code:-0}"
SH
chmod +x "$tmp/xcrun"
export PATH="$tmp:$PATH" fixture log="$tmp/args"
bash dump.sh "input file.metal" | jq -e '.children[1].children[0].op == "-"'
grep -Fxq -- '-std=metal3.2' "$log"
printf 'include "normalize"; .inner[1] | node\n' > "$tmp/filter.jq"
bash dump.sh --tag example --std 4.0 --filter "$tmp/filter.jq" "input file.metal" | jq -e '.start == 6 and .stop == 19'
grep -Fxq -- '-std=metal4.0' "$log"
grep -Fxq -- '-ast-dump-filter' "$log"
grep -Fxq example "$log"
grep -Fxq 'input file.metal' "$log"
[[ $(bash dump.sh --inventory --file input.metal --base ' 6' joined.metal) == "$actual" ]]
if status_code=1 bash dump.sh input.metal >/dev/null; then exit 1; fi
if bash dump.sh --base -1 input.metal 2>/dev/null; then exit 1; fi
