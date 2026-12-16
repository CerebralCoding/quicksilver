# Account for compiler sites independently of the positive proof links.
require 'digest'
require 'json'

def category(kind, op, text)
  case kind
  when /^(if|switch)(_|$)/, 'IfStmt','SwitchStmt','ConditionalOperator','CaseStmt','DefaultStmt'
    'branch'
  when /^(while|for)(_|$)/, 'ForStmt','WhileStmt','DoStmt'
    'loop'
  when /^array_access$|^slice|^deref$/, 'ArraySubscriptExpr'
    'bounds'
  when /^array_init/, 'InitListExpr', 'MetalVectorInitExpr', 'CXXScalarValueInitExpr', 'CXXTemporaryObjectExpr'
    'initialization'
  when 'LambdaExpr'
    'closure'
  when /^(bool_|less_|greater_|equal_|bang_equal|orelse)/
    'predicate'
  when 'BinaryOperator'
    return 'predicate' if %w[== != >= <= > < || &&].include?(op)
    op == '=' ? 'assignment' : 'arithmetic'
  when /^(add|sub|mul|div|mod|shl|shr|bit_|negation|assign_)/, 'CompoundAssignOperator','UnaryOperator'
    'arithmetic'
  when 'assign'
    'assignment'
  when 'ImplicitCastExpr', 'CXXBoolLiteralExpr', 'CXXNullPtrLiteralExpr'
    nil # implicit wrappers commonly share their operand's source span
  when /CastExpr$/, 'CXXUnresolvedConstructExpr'
    'cast'
  when /^(builtin_)?call/, /CallExpr$/, 'CXXConstructExpr'
    callee = text.split('(',2).first.to_s
    case callee
    when /barrier|synchron|fence|wait|signal|commit|atomic/i then 'synchronization'
    when /dispatch|launch|enqueue/i then 'dispatch'
    when /buffer|alloc|release|retain|free|memcpy/i then 'buffer'
    when /Cast$|^@as$|^@truncate$/ then 'cast'
    else 'call'
    end
  when /^(return|break|continue|try|catch|errdefer|defer|unwrap_optional|unreachable_literal)$/, 'ReturnStmt','BreakStmt','ContinueStmt'
    'control'
  when /^(container_|fn_|ptr_type|struct_init|block|tagged_union)/, /(_literal|_var_decl|_type|_decl)$/,
       'identifier','field_access','address_of','grouped_expression','comptime','error_value','error_union','array_cat',
       /(Decl|Attr|Comment|Literal)$/, /^(Compound|Decl|Null|Attributed)Stmt$/,
       /^(DeclRef|Member|Paren|Constant|CXXThis|CXXBindTemporary|MaterializeTemporary|DependentScopeDeclRef|CXXDependentScopeMember|UnresolvedLookup|UnresolvedMember|ExtVectorElement|SubstNonTypeTemplateParm)Expr$/, 'ExprWithCleanups'
    nil
  else
    'unknown'
  end
end

tmp = ARGV.fetch(0)
proofs = Hash.new { |h,k| h[k] = [] }
File.foreach("#{tmp}/proofs/audit.log") do |line|
  flag, ref, theorem = line.split
  proofs[ref] << theorem if flag == 'QUICKLEAN_LINK'
end
links = {}
File.foreach("#{tmp}/proofs/links.tsv") do |line|
  file, a, b, name = line.chomp.split("\t")
  ns = %w[pair ext kept].include?(name) ? 'Guards' : 'MathOrder'
  ref = "QuicksilverProofs.#{ns}.#{name}"
  path = file == 'mlx.zig' ? 'src/mlx_compat/mlx.zig' : "src/metal/#{file}"
  key = [path,Integer(a),Integer(b)]
  abort "duplicate proof span #{key}" if links.key?(key)
  abort "missing theorem for #{ref}" if proofs[ref].empty?
  links[key] = [ref,proofs[ref].uniq.sort.join(',')]
end
abort 'missing proof links' if links.empty?

files = Dir['src/**/*.zig','src/metal/*.metal'].sort
sites = {}
seen = {}
sources = {}
File.foreach("#{tmp}/nodes.tsv") do |line|
  file, left, right, kind, op = line.chomp.split("\t")
  bytes = sources[file] ||= File.binread(file)
  a,b = Integer(left),Integer(right)
  abort "invalid source range #{line}" unless 0 <= a && a < b && b <= bytes.size
  seen[file] = true
  group = category(kind,op,bytes.byteslice(a...b))
  next unless group
  key = [file,a,b]
  # Count distinct explicit source spans once across template instantiations.
  sites[key] ||= [group,kind]
end
abort 'source inventory incomplete' unless seen.keys.sort == files
missing = links.keys - sites.keys
abort "unclassified proof spans #{missing}" unless missing.empty?
counts = Hash.new { |h,k| h[k] = [0,0] }
occurrences = Hash.new(0)
File.open("#{tmp}/sites.tsv","w") do |out|
  out.puts %w[id file start_byte end_byte category node definition theorems].join("\t")
  sites.keys.sort.each do |key|
    file,a,b = key
    group,kind = sites[key]
    digest = Digest::SHA256.hexdigest([file,kind,sources[file].byteslice(a...b)].join("\0"))
    id = "#{digest}-#{occurrences[digest] += 1}"
    counts[group][1] += 1
    counts[group][0] += 1 if links.key?(key)
    out.puts [id,file,a,b,group,kind,*links.fetch(key,['',''])].join("\t")
  end
end
unknown = counts.fetch('unknown',[0,0])[1]
puts JSON.pretty_generate(files: files.size, sites: sites.size, classified: sites.size-unknown,
  linked: links.size, linked_percent: (100.0*links.size/sites.size).round(4),
  categories_linked_total: counts.sort.to_h,
  source_sha256: sources.sort.to_h.transform_values { |s| Digest::SHA256.hexdigest(s) })
