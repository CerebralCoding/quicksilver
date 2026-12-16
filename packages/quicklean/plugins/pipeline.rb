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
