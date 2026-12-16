require_relative 'run'
require 'open3'
spec = JSON.parse(File.read(File.join(__dir__,'example/pipeline.json')))
validate_pipeline(spec)
def rejects(spec)
  copy = Marshal.load(Marshal.dump(spec))
  yield copy
  begin
    validate_pipeline(copy)
  rescue ArgumentError
    return
  end
  abort 'invalid manifest accepted'
end
rejects(spec) { |s| s['api'] = 'quicklean/v2' }
rejects(spec) { |s| s['plugins'].last['inputs'] = ['missing'] }
rejects(spec) { |s| s['plugins'].pop }
rejects(spec) { |s| s['plugins'].first['outputs'] = ['../outside'] }
rejects(spec) { |s| s['plugins'].last['outputs'] = ['Example.lean'] }
Dir.mktmpdir do |dir|
  manifest = File.join(dir,'pipeline.json')
  dest = File.join(dir,'result')
  run = lambda do |expected|
    File.write(manifest, JSON.generate(spec))
    log, err, status = Open3.capture3('ruby',File.join(__dir__,'run.rb'),manifest,dir,dest)
    abort err unless status.success? == expected && File.directory?(dest) == expected
    abort log unless (JSON.parse(log)['status'] == 'passed') == expected
  end
  spec['plugins'].first['command'] = ['true']
  run.call(false)
  spec['plugins'].first['command'] = ['bash', File.join(__dir__,'example/generate.sh')]
  spec['plugins'].last['command'] = ['false']
  run.call(false)
  spec['plugins'].last['command'] = ['bash', File.join(__dir__,'example/verify.sh')]
  run.call(true)
end
puts 'QuickLean plugin checks passed'
require_relative 'receivers/test'
require_relative 'receipt-test'
