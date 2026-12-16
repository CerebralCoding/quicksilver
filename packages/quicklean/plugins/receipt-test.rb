require "tmpdir"
require_relative 'receipt'
Dir.mktmpdir do |dir|
  bytes = File.binread(File.join(__dir__,'example/pipeline.json'))
  spec = JSON.parse(bytes)
  proof = File.join(dir,'Example.lean')
  File.write(proof,'example : True := by trivial')
  digest = QuickLean::Receipt.digest(proof)
  receipt = QuickLean::Receipt.new(bytes)
  gen, ver = spec['plugins'].map { |step| receipt.start(step).merge!('status'=>'passed','exit'=>0) }
  gen['artifacts']['Example.lean'] = digest
  ver['inputs']['Example.lean'] = digest
  original = receipt.snapshot('final',true)
  verify = lambda { |json,manifest=bytes| QuickLean::Receipt.verify!(json,manifest,dir) }
  reject = lambda do |json,manifest=bytes|
    begin
      verify.call(json,manifest)
    rescue ArgumentError
      next
    end
    abort 'invalid receipt accepted'
  end
  verify.call(original)
  reject.call(original,bytes+"\n")
  reject.call(receipt.snapshot('final',false))
  reject.call(receipt.snapshot('verification',true))
  reject.call(original.sub('receipt/v1','receipt/v2'))
  reject.call(original.sub('"exit":0','"exit":1'))
  reject.call(original.sub(digest,'bad'))
  File.write(proof,'changed')
  reject.call(original)
  File.unlink(proof)
  reject.call(original)
  puts 'Receipt checks passed'
end
