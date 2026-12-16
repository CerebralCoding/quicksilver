# Preserve semantic nodes and byte spans. Omit pointer IDs and host paths.
def node: {
    kind:(.kind//""), op:(.opcode//""), name:(.referencedDecl.name//.name//""),
    ty:(.type.qualType//""), value:(.value//""|tostring),
    start:(.range.begin.offset//0), stop:((.range.end.offset//0)+(.range.end.tokLen//0)),
    children:[.inner[]?|node]
  };
