require_relative 'category'
{
  'if_simple'=>'branch', 'while_cont'=>'loop', 'slice_open'=>'bounds',
  'array_init_dot'=>'initialization', 'bool_and'=>'predicate', 'assign_add'=>'arithmetic',
  'assign'=>'assignment', 'builtin_call_two'=>'call', 'call'=>'call',
  'return'=>'control', 'fn_decl'=>nil, 'future_kind'=>'unknown'
}.each do |kind, expected|
  abort kind unless ZigLean.category(kind, nil) == expected
end
