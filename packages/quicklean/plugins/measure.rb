# Load the actual CLI under Ruby's built-in executable-line instrumentation.
require 'coverage'
require 'json'
Coverage.start
at_exit do
  result = Coverage.result
  counts = {}
  %w[run.rb pipeline.rb receipt.rb].each do |file|
    counts[file] = result.fetch(File.expand_path(file, __dir__))
  end
  File.write(File.join(ENV.fetch('QL_COUNTS'), "#{Process.pid}.json"), JSON.generate(counts))
end
$0 = File.expand_path('run.rb', __dir__)
load $0
