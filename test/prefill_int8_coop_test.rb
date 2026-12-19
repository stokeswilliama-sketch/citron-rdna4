require 'minitest/autorun'
require_relative '../lib/citron/prefill_policy'

class PrefillInt8CoopTest < Minitest::Test
  def test_coop_is_default_int8_backend
    env = { 'CITRON_RDNA4_PREFILL_MATH' => 'int8',
            'CITRON_RDNA4_PREFILL_INT8_VALIDATED' => '1' }
    assert_equal 'qwen4_routed_int8_coop',
                 Citron::PrefillPolicy.int8_routed_shader(50, 53, env)
  end

  def test_dp4a_is_explicit_fallback
    env = { 'CITRON_RDNA4_PREFILL_MATH' => 'int8',
            'CITRON_RDNA4_PREFILL_INT8_VALIDATED' => '1',
            'CITRON_RDNA4_PREFILL_INT8_BACKEND' => 'dp4a' }
    assert_equal 'qwen4_routed_int8',
                 Citron::PrefillPolicy.int8_routed_shader(50, 53, env)
  end

  def test_no_ack_returns_nil
    env = { 'CITRON_RDNA4_PREFILL_MATH' => 'int8' }
    assert_nil Citron::PrefillPolicy.int8_routed_shader(50, 53, env)
  end

  def test_fp16_ignores_backend
    env = { 'CITRON_RDNA4_PREFILL_MATH' => 'fp16',
            'CITRON_RDNA4_PREFILL_INT8_VALIDATED' => '1',
            'CITRON_RDNA4_PREFILL_INT8_BACKEND' => 'coop' }
    assert_nil Citron::PrefillPolicy.int8_routed_shader(50, 53, env)
  end

  def test_invalid_backend_raises
    env = { 'CITRON_RDNA4_PREFILL_MATH' => 'int8',
            'CITRON_RDNA4_PREFILL_INT8_VALIDATED' => '1',
            'CITRON_RDNA4_PREFILL_INT8_BACKEND' => 'bogus' }
    assert_raises(ArgumentError) do
      Citron::PrefillPolicy.int8_routed_shader(50, 53, env)
    end
  end

  def test_unsupported_format_returns_nil
    env = { 'CITRON_RDNA4_PREFILL_MATH' => 'int8',
            'CITRON_RDNA4_PREFILL_INT8_VALIDATED' => '1' }
    assert_nil Citron::PrefillPolicy.int8_routed_shader(55, 55, env) # IQ4_XS, not IQ3
  end
end
