require 'minitest/autorun'
require_relative '../lib/citron/prefill_policy'

class PrefillInt8Test < Minitest::Test
  def setup
    @env = { 'CITRON_RDNA4_PREFILL_MATH' => 'int8', 'CITRON_RDNA4_PREFILL_INT8_VALIDATED' => '1', 'CITRON_RDNA4_PREFILL_INT8_BACKEND' => 'dp4a' }
  end

  def test_default_is_fp16
    assert_equal 'fp16', Citron::PrefillPolicy.prefill_math({})
    assert_nil Citron::PrefillPolicy.int8_routed_shader(50, 53, {})
  end

  def test_disabled_without_validation_ack
    env = { 'CITRON_RDNA4_PREFILL_MATH' => 'int8' }
    assert_nil Citron::PrefillPolicy.int8_routed_shader(50, 53, env)
  end

  def test_int8_iq3_xxs_gate_and_up
    assert_equal 'qwen4_routed_int8',
      Citron::PrefillPolicy.int8_routed_shader(32+18, 32+18, @env)
  end

  def test_int8_iq3s
    assert_equal 'qwen4_routed_int8',
      Citron::PrefillPolicy.int8_routed_shader(32+21, 32+21, @env)
  end

  def test_int8_fp32_output_single_matrix
    assert_equal 'qwen4_routed_int8',
      Citron::PrefillPolicy.int8_routed_shader(32+18, 0, @env)
  end

  def test_int8_rejects_unsupported_gate_format
    assert_nil Citron::PrefillPolicy.int8_routed_shader(32+12, 32+18, @env) # Q4_K
  end

  def test_int8_rejects_unsupported_up_format
    assert_nil Citron::PrefillPolicy.int8_routed_shader(32+18, 32+13, @env) # Q5_K
  end

  def test_auto_conservatively_uses_fp16
    assert_nil Citron::PrefillPolicy.int8_routed_shader(50, 53, { 'CITRON_RDNA4_PREFILL_MATH' => 'auto' })
  end

  def test_invalid_math_env_raises
    assert_raises(ArgumentError) do
      Citron::PrefillPolicy.prefill_math({ 'CITRON_RDNA4_PREFILL_MATH' => 'fp8' })
    end
  end

  def test_fp16_math_ignores_formats
    assert_nil Citron::PrefillPolicy.int8_routed_shader(50, 53, { 'CITRON_RDNA4_PREFILL_MATH' => 'fp16' })
  end

  # FIX09: explicit device-capability gate. '0' must refuse the int8 kernel.
  def test_int8_capability_zero_blocks_selection
    env = @env.merge('CITRON_RDNA4_PREFILL_INT8_CAPABLE' => '0')
    assert_nil Citron::PrefillPolicy.int8_routed_shader(32+18, 32+18, env)
    assert_match(/cooperative-matrix/, Citron::PrefillPolicy.int8_unsupported_reason(32+18, 32+18, env))
  end

  # FIX10: unsupported explicit INT8 reports a reason instead of silent fallback.
  def test_int8_unsupported_reason_for_iq2_xxs_gate_up
    reason = Citron::PrefillPolicy.int8_unsupported_reason(32+16, 32+16, @env) # IQ2_XXS, as in GSQ-RCO
    assert reason
    assert_match(/not in INT8_ROUTED_FORMATS/, reason)
  end

  def test_int8_unsupported_reason_nil_when_supported
    assert_nil Citron::PrefillPolicy.int8_unsupported_reason(32+18, 32+18, @env)
  end

  def test_int8_unsupported_reason_missing_ack
    env = { 'CITRON_RDNA4_PREFILL_MATH' => 'int8' }
    assert_match(/acknowledgement/, Citron::PrefillPolicy.int8_unsupported_reason(32+18, 32+18, env))
  end
end
