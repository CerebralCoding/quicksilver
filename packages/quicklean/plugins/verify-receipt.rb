#!/usr/bin/env ruby
require_relative 'receipt'
abort 'usage: verify-receipt.rb receipt.json pipeline.json artifacts' unless ARGV.size == 3
begin
  QuickLean::Receipt.verify!(File.read(ARGV[0]), File.binread(ARGV[1]), ARGV[2])
  puts 'QuickLean receipt and artifacts match'
rescue StandardError => e
  abort "QuickLean: #{e.message}"
end
