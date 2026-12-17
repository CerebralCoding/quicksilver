# Account for compiler sites independently of the positive proof links.
require 'digest'
require 'json'

# Load each active frontend plugin declared by the manifest. A frontend
# exposes EXTENSION and classify in any top-level Ruby file that declares a
# module with an EXTENSION constant (category.rb, or a project profile file
# layered on it). Optional sources and source_path fall back to generic
# extension and basename lookup so new frontends need no host changes.
def load_frontend(dir)
  before = Object.constants
  loaded = []
  %w[category.rb quicksilver.rb].each do |name|
    path = File.join(dir, name)
    next unless File.file?(path)
    require path
    loaded << path
  end
  Dir[File.join(dir, '*.rb')].sort.each do |path|
    next if loaded.include?(path)
    text = File.read(path)
    next unless text.match?(/^\s*module\s+[A-Z]/) && text.match?(/^\s*EXTENSION\s*=/)
    require path
  end
  modules = (Object.constants - before).map { |name| Object.const_get(name) }.select do |mod|
    mod.is_a?(Module) && !mod.is_a?(Class) && mod.respond_to?(:classify) && mod.const_defined?(:EXTENSION, false)
  end
  abort "frontend #{dir} must define EXTENSION and classify" if modules.empty?
  abort "frontend #{dir} defines several engines" if modules.size > 1
  modules.first
end

def discover_engines
  configured = ENV['QL_FRONTENDS'].to_s.split("\n").reject(&:empty?)
  return configured unless configured.empty?
  ql_package = File.realpath(File.expand_path('../..', __dir__))
  parent = File.basename(ql_package)
  project = if ql_package =~ %r{\A(.*)/\.quickpack/libs/[^/]+\z}
    $1
  elsif ENV['QUICKPACK_ROOT'] && !ENV['QUICKPACK_ROOT'].empty?
    File.dirname(File.expand_path(ENV['QUICKPACK_ROOT']))
  elsif Dir.exist?(File.join(ql_package, '.quickpack'))
    ql_package
  else
    File.expand_path('../..', ql_package)
  end
  manifest = File.join(ql_package, 'quickpack.yaml')
  names = []
  in_libs = false
  File.foreach(manifest) do |line|
    if line =~ /\Alibs:\s*(#.*)?\z/
      in_libs = true
    elsif in_libs && line =~ /\A[^\s#]/
      in_libs = false
    elsif in_libs && line =~ /\A  ([A-Za-z0-9_.-]+):/
      names << $1
    end
  end
  abort "no frontend engines declared in #{manifest}" if names.empty?
  qpk_bin = ENV['QPK_BIN'].to_s
  if qpk_bin.empty?
    local = File.join(project, 'zig-out/bin/qpk')
    qpk_bin = File.executable?(local) ? local : 'qpk'
  elsif !qpk_bin.start_with?('/')
    qpk_bin = File.expand_path(qpk_bin, Dir.pwd)
  end
  names.map do |name|
    path = Dir.chdir(project) do
      out = IO.popen([qpk_bin, 'path', name, '--from', parent], err: File::NULL, &:read)
      abort "cannot resolve frontend engine #{name} from #{project}" unless $?.success?
      File.expand_path(out.strip, project)
    end
    File.realpath(path)
  end
end

ENGINE_DIRS = discover_engines
abort 'no frontend engines configured' if ENGINE_DIRS.empty?
if $PROGRAM_NAME == __FILE__ && ARGV.first == '--engine-dirs'
  puts ENGINE_DIRS
  exit
end
ENGINES = ENGINE_DIRS.map { |dir| [dir, load_frontend(dir)] }.freeze
FRONTENDS = ENGINES.to_h { |_dir, engine| [engine::EXTENSION, engine] }.freeze
abort "duplicate frontend extension in #{ENGINES.map(&:first).join(', ')}" unless FRONTENDS.size == ENGINES.size

def engine_sources(engine)
  return engine.sources if engine.respond_to?(:sources)
  Dir["src/**/*#{engine::EXTENSION}"].sort
end

def source_path(frontends, file)
  engine = frontends.fetch(File.extname(file))
  return engine.source_path(file) if engine.respond_to?(:source_path)
  matches = frontends.values.flat_map { |mod| engine_sources(mod) }.select { |path| File.basename(path) == file }
  abort "ambiguous source path for #{file}: #{matches.join(', ')}" if matches.size > 1
  abort "missing source path for #{file}" if matches.empty?
  matches.first
end

if $PROGRAM_NAME == __FILE__ && ARGV.first == '--sources'
  ENGINES.each do |dir, engine|
    engine_sources(engine).each { |path| puts [dir, path].join("\t") }
  end
  exit
end

def category(file, kind, op, text)
  result = FRONTENDS.fetch(File.extname(file)).classify(kind, op, text)
  return result unless result == 'call'
  case text.split('(',2).first.to_s
  when /barrier|synchron|fence|wait|signal|commit|atomic/i then 'synchronization'
  when /dispatch|launch|enqueue/i then 'dispatch'
  when /buffer|alloc|release|retain|free|memcpy/i then 'buffer'
  else 'call'
  end
end

ROOT = File.realpath(Dir.pwd)

def root_path(file)
  abs = File.expand_path(file, ROOT)
  abs = File.realpath(abs) if File.exist?(abs)
  return abs[ROOT.size + 1..] if abs.start_with?("#{ROOT}/")
  return '.' if abs == ROOT
  file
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
  path = root_path(source_path(FRONTENDS, file))
  key = [path,Integer(a),Integer(b)]
  abort "duplicate proof span #{key}" if links.key?(key)
  abort "missing theorem for #{ref}" if proofs[ref].empty?
  links[key] = [ref,proofs[ref].uniq.sort.join(',')]
end
abort 'missing proof links' if links.empty?

files = FRONTENDS.values.flat_map { |engine| engine_sources(engine) }.sort
sites = {}
seen = {}
sources = {}
File.foreach("#{tmp}/nodes.tsv") do |line|
  raw_file, left, right, kind, op = line.chomp.split("\t")
  file = root_path(raw_file)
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
