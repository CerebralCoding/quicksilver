# Account for compiler sites independently of the positive proof links.
require 'digest'
require 'json'

require_relative '../ast/vendor/ziglean/category'
require_relative '../ast/vendor/metalean/category'

FRONTENDS = { '.zig' => ZigLean, '.metal' => MetaLean }.freeze

def category(file, kind, op, text)
  result = FRONTENDS.fetch(File.extname(file)).category(kind, op)
  return result unless result == 'call'
  case text.split('(',2).first.to_s
  when /barrier|synchron|fence|wait|signal|commit|atomic/i then 'synchronization'
  when /dispatch|launch|enqueue/i then 'dispatch'
  when /buffer|alloc|release|retain|free|memcpy/i then 'buffer'
  when /Cast$|^@as$|^@truncate$/ then 'cast'
  else 'call'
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
  path = { 'mlx.zig' => 'src/mlx_compat/mlx.zig',
           'rms_reference.zig' => 'src/rms_reference.zig' }.fetch(file, "src/metal/#{file}")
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
  group = category(file,kind,op,bytes.byteslice(a...b))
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
# Count only explicit theorem references. A mixed-source theorem can still
# compare a subset of its parameters or use an independent specification.
by_theorem = Hash.new { |h, theorem| h[theorem] = {} }
links.each do |(file, _, _), (ref, _)|
  proofs.fetch(ref).each do |theorem|
    (by_theorem[theorem][file] ||= []) << ref
  end
end
mixed = by_theorem.select do |_, files_used|
  files_used.keys.map { |f| File.extname(f) }.uniq.size > 1
end
mixed.each_value { |paths| paths.each_value { |refs| refs.replace(refs.uniq.sort) } }
puts JSON.pretty_generate(files: files.size, sites: sites.size, classified: sites.size-unknown,
  linked: links.size, linked_percent: (100.0*links.size/sites.size).round(4),
  categories_linked_total: counts.sort.to_h,
  cross_language_references: mixed.sort.to_h,
  source_sha256: sources.sort.to_h.transform_values { |s| Digest::SHA256.hexdigest(s) })
