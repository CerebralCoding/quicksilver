# Only declarations originating in the main file. Headers can share offsets.
def walk_source:
  (.range.begin.expansionLoc // .range.begin) as $a |
  (.range.end.expansionLoc // .range.end) as $b |
  (if $a.offset != null and $b.offset != null and ($a.includedFrom == null) and ($b.includedFrom == null)
     and $a.offset >= $base then
    [$file, ($a.offset - $base), ($b.offset+$b.tokLen - $base), .kind, (.opcode//"")] | @tsv
   else empty end),
  (.inner[]? | select(.isImplicit != true) | walk_source);
.inner[] | select(.loc.offset != null and .loc.includedFrom == null and .isImplicit != true)
| walk_source
