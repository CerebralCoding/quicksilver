# Classify the Clang kinds emitted by inventory.jq. Consumers refine calls.
module MetaLean
  def self.category(kind, op)
    case kind
    when 'IfStmt','SwitchStmt','ConditionalOperator','CaseStmt','DefaultStmt' then 'branch'
    when 'ForStmt','WhileStmt','DoStmt' then 'loop'
    when 'ArraySubscriptExpr' then 'bounds'
    when 'InitListExpr','MetalVectorInitExpr','CXXScalarValueInitExpr','CXXTemporaryObjectExpr' then 'initialization'
    when 'LambdaExpr' then 'closure'
    when 'BinaryOperator'
      return 'predicate' if %w[== != >= <= > < || &&].include?(op)
      op == '=' ? 'assignment' : 'arithmetic'
    when 'CompoundAssignOperator','UnaryOperator' then 'arithmetic'
    when 'ImplicitCastExpr','CXXBoolLiteralExpr','CXXNullPtrLiteralExpr' then nil
    when /CastExpr$/, 'CXXUnresolvedConstructExpr' then 'cast'
    when /CallExpr$/, 'CXXConstructExpr' then 'call'
    when 'ReturnStmt','BreakStmt','ContinueStmt' then 'control'
    when /(Decl|Attr|Comment|Literal)$/, /^(Compound|Decl|Null|Attributed)Stmt$/,
         /^(DeclRef|Member|Paren|Constant|CXXThis|CXXBindTemporary|MaterializeTemporary|DependentScopeDeclRef|CXXDependentScopeMember|UnresolvedLookup|UnresolvedMember|ExtVectorElement|SubstNonTypeTemplateParm)Expr$/, 'ExprWithCleanups'
      nil
    else 'unknown'
    end
  end
end
