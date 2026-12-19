require 'minitest/autorun'
class PrefillInt8LayoutTest < Minitest::Test
  def test_output_ownership
    [1, 15, 16, 17, 32, 63, 64].each do |n|
      addresses = [0,64,128].flat_map do |row0|
        (0...128).filter_map do |tid|
          job = tid % 64
          next if job >= n
          base = (job * 192 + row0 + (tid / 64) * 32) / 32 * 10
          (base...base+10).to_a
        end.flatten
      end
      assert_equal n * 60, addresses.size
      assert_equal addresses.size, addresses.uniq.size
    end
  end
  def test_signed_packing
    codes = (-16...16).to_a
    words = codes.each_slice(4).map { |v| v.each_with_index.sum { |x,i| (x & 255) << (8*i) } }
    assert_equal codes, words.pack('V*').unpack('c*')
    assert_equal(-16, codes.sum)
  end
  def test_expert_lookup_uses_job_id
    arena = { 12 => 7, 107 => 3, 112 => 99 }
    assert_equal 3, arena.fetch(100 + arena.fetch(12))
  end
end
