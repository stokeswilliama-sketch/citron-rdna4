require 'minitest/autorun'
require_relative '../lib/citron/prefill_policy'
class PrefillInt8MathTest < Minitest::Test
  def test_invalid_policy_without_acknowledgement
    assert_raises(ArgumentError) do
      Citron::PrefillPolicy.int8_routed_shader(50, 53, {'CITRON_RDNA4_PREFILL_MATH'=>'invalid'})
    end
  end
  def test_blockwise_signed_dot
    rng = Random.new(23)
    100.times do
      a = Array.new(64) { rng.rand(-128..127) }
      b = Array.new(64) { rng.rand(-128..127) }
      scales = [0.125, 0.03125]
      expected = a.each_index.sum { |i| a[i]*b[i]*scales[i/32] }
      actual = 2.times.sum do |k|
        a[k*32,32].zip(b[k*32,32]).sum { |x,y| x*y } * scales[k]
      end
      assert_equal expected, actual
    end
  end
end
