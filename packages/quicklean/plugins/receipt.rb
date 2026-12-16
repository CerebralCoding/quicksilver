require_relative 'pipeline'
require 'json'
require 'digest'

module QuickLean
  # A receipt records evidence. Its hashes detect drift, not an untrusted signer.
  class Receipt
    SCHEMA = 'quicklean/receipt/v1'.freeze

    def initialize(manifest_bytes)
      @manifest = Digest::SHA256.hexdigest(manifest_bytes)
      @steps = []
    end

    def start(step)
      entry = {'name'=>step.fetch('name'), 'role'=>step.fetch('role'),
               'status'=>'failed', 'inputs'=>{}, 'artifacts'=>{}}
      @steps << entry
      entry
    end

    def self.digest(path)
      raise ArgumentError, "missing artifact #{path}" unless File.file?(path) && !File.symlink?(path) && File.size?(path)
      Digest::SHA256.file(path).hexdigest
    end

    def snapshot(phase, passed)
      JSON.generate('api'=>'quicklean/v1', 'schema'=>SCHEMA, 'phase'=>phase,
                    'manifest_sha256'=>@manifest, 'status'=>passed ? 'passed' : 'failed',
                    'plugins'=>@steps)
    end

    # Only a successful, complete run is eligible for reuse. Rebuild the
    # receipt from the trusted manifest and the actual bytes on disk.
    def self.verify!(json, manifest_bytes, directory, phase: 'final')
      raise ArgumentError, 'unknown phase' unless %w[verification final].include?(phase)
      steps = validate_pipeline(JSON.parse(manifest_bytes))
      steps = steps.reject { |s| s['role'] == 'result-receiver' } if phase == 'verification'
      expected = new(manifest_bytes)
      steps.each do |step|
        entry = expected.start(step)
        entry['exit'] = 0
        entry['status'] = 'passed'
        %w[inputs outputs].each do |kind|
          hashes = entry[kind == 'inputs' ? 'inputs' : 'artifacts']
          step.fetch(kind).each { |key| hashes[key] = digest(File.join(directory,key)) }
        end
      end
      actual = JSON.parse(json)
      raise ArgumentError, 'receipt does not match pipeline and artifacts' unless actual == JSON.parse(expected.snapshot(phase,true))
      actual
    end
  end
end
