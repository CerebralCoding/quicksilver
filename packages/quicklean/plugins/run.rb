#!/usr/bin/env ruby
# A manifest is trusted executable configuration. No shell interpolation.
require 'json'
require 'tmpdir'
require 'fileutils'
require 'digest'

require_relative 'receipt'

def run_pipeline(manifest, source, destination)
  bytes = File.binread(manifest)
  receipt = QuickLean::Receipt.new(bytes)
  passed = false
  steps = validate_pipeline(JSON.parse(bytes))
  base = File.dirname(File.realpath(manifest))
  root = File.realpath(source)
  artifacts = {}
  Dir.mktmpdir('quicklean-') do |tmp|
    execute = lambda do |step, result|
      name = step['name']
      entry = receipt.start(step)
      input, output = %w[in out].map { |dir| File.join(tmp, name, dir) }
      FileUtils.mkdir_p([input,output])
      step['inputs'].each do |key|
        next if result && !artifacts.key?(key)
        FileUtils.cp(artifacts.fetch(key), input)
        entry['inputs'][key] = QuickLean::Receipt.digest(File.join(input,key))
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
        accepted[key] = path
        entry['artifacts'][key] = QuickLean::Receipt.digest(path)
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
    result = receipt.snapshot('verification', errors.empty?)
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
      begin
        artifacts.each_value { |file| FileUtils.cp(file,destination) }
        QuickLean::Receipt.verify!(receipt.snapshot('final', true), bytes, destination)
      rescue StandardError
        FileUtils.remove_entry(destination)
        raise
      end
    end
    passed = true
  end
ensure
  puts receipt.snapshot('final', passed) if receipt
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
