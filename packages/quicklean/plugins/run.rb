#!/usr/bin/env ruby
# A manifest is trusted executable configuration. No shell interpolation.
require 'json'
require 'tmpdir'
require 'fileutils'
require 'digest'

def validate(condition, reason)
  raise ArgumentError, reason unless condition
end

def validate_pipeline(spec)
  validate(spec.fetch('api') == 'quicklean/v1', 'unsupported API')
  steps = spec.fetch('plugins')
  validate(steps.is_a?(Array) && !steps.empty?, 'missing plugins')
  names, produced = {}, {}
  phases = %w[input-receiver generator verifier result-receiver]
  phase = 0
  verified = false
  steps.each do |step|
    name, role, cmd, inputs, outputs = %w[name role command inputs outputs].map { |k| step.fetch(k) }
    validate(name.is_a?(String) && inputs.is_a?(Array) && outputs.is_a?(Array), 'invalid plugin')
    validate(([name] + inputs + outputs).all? { |n| n.is_a?(String) && n.match?(/\A[a-zA-Z0-9][a-zA-Z0-9._-]*\z/) }, 'invalid name')
    validate(!names[name], "duplicate plugin #{name}")
    names[name] = true
    validate(cmd.is_a?(Array) && !cmd.empty? && cmd.all? { |s| s.is_a?(String) && !s.empty? }, 'invalid command')
    current = phases.index(role)
    validate(current && current >= phase, 'invalid plugin phase')
    phase = current
    validate(inputs.uniq == inputs, 'duplicate input')
    case role
    when 'input-receiver'
      validate(inputs.empty? && !outputs.empty?, 'input receiver must supply artifacts')
    when 'generator'
      validate(!outputs.empty?, 'generator must supply artifacts')
    when 'verifier'
      validate(!inputs.empty?, 'verifier needs inputs')
      verified = true
    when 'result-receiver'
      validate(verified, 'result receiver requires a verifier')
    end
    inputs.each { |key| validate(produced[key], "missing input #{key}") }
    outputs.each do |key|
      validate(!produced[key], "duplicate output #{key}")
      produced[key] = name
    end
  end
  validate(verified, 'no verifier')
  steps
end

def run_pipeline(manifest, source, destination)
  receipt = {'api'=>'quicklean/v1', 'status'=>'failed', 'plugins'=>[]}
  steps = validate_pipeline(JSON.parse(File.read(manifest)))
  base = File.dirname(File.realpath(manifest))
  root = File.realpath(source)
  artifacts = {}
  Dir.mktmpdir('quicklean-') do |tmp|
    execute = lambda do |step, result|
      name = step['name']
      entry = {'name'=>name, 'role'=>step['role'], 'status'=>'failed', 'artifacts'=>{}}
      receipt['plugins'] << entry
      input, output = %w[in out].map { |dir| File.join(tmp, name, dir) }
      FileUtils.mkdir_p([input,output])
      step['inputs'].each do |key|
        next if result && !artifacts.key?(key)
        FileUtils.cp(artifacts.fetch(key), input)
      end
      env = {'QL_API'=>'quicklean/v1', 'QL_NAME'=>name, 'QL_ROLE'=>step['role'],
             'QL_SOURCE'=>root, 'QL_INPUT'=>input, 'QL_OUTPUT'=>output}
      if result
        env['QL_RECEIPT'] = File.join(tmp, name, 'verification.json')
        File.write(env['QL_RECEIPT'], result)
      end
      cmd = step['command']
      warn "QuickLean #{step['role']} #{name}"
      ok = system(env, [cmd.first, cmd.first], *cmd.drop(1), chdir: base, out: :err)
      entry['exit'] = $?.exitstatus
      validate(ok, "#{name} failed")
      accepted = {}
      step['outputs'].each do |key|
        path = File.join(output, key)
        validate(File.file?(path) && !File.symlink?(path) && File.size?(path), "missing output #{key}")
        accepted[key] = path
        entry['artifacts'][key] = Digest::SHA256.file(path).hexdigest
      end
      artifacts.merge!(accepted)
      entry['status'] = 'passed'
    end
    receivers, checks = steps.partition { |step| step['role'] == 'result-receiver' }
    errors = []
    begin
      checks.each { |step| execute.call(step, nil) }
    rescue StandardError => e
      errors << e.message
    end
    result = JSON.generate(receipt.merge('status' => errors.empty? ? 'passed' : 'failed'))
    receivers.each do |step|
      begin
        execute.call(step, result)
      rescue StandardError => e
        errors << e.message
      end
    end
    validate(errors.empty?, errors.join(', '))
    if destination
      Dir.mkdir(destination)
      artifacts.each_value { |file| FileUtils.cp(file,destination) }
    end
    receipt['status'] = 'passed'
  end
ensure
  puts JSON.generate(receipt) if receipt
end

if $PROGRAM_NAME == __FILE__
  begin
    abort 'usage: run.rb manifest.json source-root [new-output-directory]' unless (2..3).cover?(ARGV.size)
    run_pipeline(ARGV[0], ARGV[1], ARGV[2])
  rescue StandardError => e
    warn "QuickLean: #{e.message}"
    exit 1
  end
end
