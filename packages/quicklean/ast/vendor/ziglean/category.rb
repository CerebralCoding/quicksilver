# Classify the node tags emitted by inventory.zig. Consumers refine calls.
module ZigLean
  def self.category(kind, _op)
    case kind
    when /^(if|switch)(_|$)/ then 'branch'
    when /^(while|for)(_|$)/ then 'loop'
    when /^array_access$|^slice|^deref$/ then 'bounds'
    when /^array_init/ then 'initialization'
    when /^(bool_|less_|greater_|equal_|bang_equal|orelse)/ then 'predicate'
    when /^(add|sub|mul|div|mod|shl|shr|bit_|negation|assign_)/ then 'arithmetic'
    when 'assign' then 'assignment'
    when /^(builtin_)?call/ then 'call'
    when /^(return|break|continue|try|catch|errdefer|defer|unwrap_optional|unreachable_literal)$/ then 'control'
    when /^(container_|fn_|ptr_type|struct_init|block|tagged_union)/, /(_literal|_var_decl|_type|_decl)$/,
         'identifier','field_access','address_of','grouped_expression','comptime','error_value','error_union','array_cat'
      nil
    else 'unknown'
    end
  end
end
