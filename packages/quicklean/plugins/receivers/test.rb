require 'json'
require 'open3'
require 'tmpdir'
Dir.mktmpdir do |tmp|
  spec = JSON.parse(File.read(File.join(__dir__,'pipeline.json')))
  spec['plugins'].each { |p| p['command'][1] = File.join(__dir__,p['command'][1]) }
  input, verifier, receiver = spec['plugins']
  src = File.join(tmp, 'Source.lean')
  dest = File.join(tmp,'out')
  path = File.join(tmp,'pipeline.json')
  run = lambda do |expected, results|
    File.write(path,JSON.generate(spec))
    out,err,status = Open3.capture3({'QL_COUNTS'=>tmp},'ruby',File.join(__dir__,'../measure.rb'),path,tmp,dest)
    receipt = JSON.parse(out)
    abort err unless status.success? == expected && File.directory?(dest) == expected
    abort out unless receipt['plugins'].map { |p| p['status'] } == results
    abort out unless receipt['status'] == (expected ? 'passed' : 'failed')
    err
  end
  receiver['inputs'] = ['Source.lean']
  # Invalid pipelines never execute a command.
  spec['plugins'].reverse!
  run.call(false,[])
  spec['plugins'].reverse!
  # Failed input leaves no files for the receiver, but the receipt still arrives.
  abort unless run.call(false,%w[failed passed]).include?('"status":"failed"')
  File.write(src, 'example : False := by decide')
  abort unless run.call(false,%w[passed failed passed]).include?('"status":"failed"')
  File.write(src,'example : True := by trivial')
  bad = receiver.merge('name'=>'broken','outputs'=>[],'command'=>['false'])
  spec['plugins'].insert(2,bad)
  abort unless run.call(false,%w[passed passed failed passed]).include?('"status":"passed"')
  spec['plugins'].delete(bad)
  # Add an intermediate generator and check all four phases.
  generator = {'role'=>'generator','name'=>'copy','inputs'=>['Source.lean'],'outputs'=>['Copy.lean'],
               'command'=>['bash','-c','cp "$QL_INPUT/Source.lean" "$QL_OUTPUT/Copy.lean"']}
  spec['plugins'].insert(1,generator)
  verifier['inputs'] << 'Copy.lean'
  run.call(true,%w[passed passed passed passed])
  abort unless JSON.parse(File.read(File.join(dest,'verification.json')))['plugins'].size == 3
  rows = Dir[File.join(tmp,'*.json')].reject { |f| f == path }.map { |f| JSON.parse(File.read(f)) }
  rows.first.keys.each do |file|
    counts = rows.map { |r| r.fetch(file) }.transpose.map { |line| line.compact.empty? ? nil : line.compact.sum }
    total = counts.compact.size
    missed = counts.each_index.select { |i| counts[i] == 0 }.map { |i| i+1 }
    hit = total - missed.size
    printf "%s %d/%d (%.2f%%), missed %s\n", file,hit,total,100.0*hit/total,missed.inspect
    abort 'below 95% runner coverage' if total.zero? || hit*100 < total*95
  end
end
