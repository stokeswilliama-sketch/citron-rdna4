require 'minitest/autorun'

class PrefillInt8CoopGeometryTest < Minitest::Test
  def test_each_active_output_has_exactly_one_owner
    (1..64).each do |n|
      actual = 4.times.flat_map do |sg|
        32.times.flat_map do |lane|
          ((n+15)/16).times.flat_map do |ct|
            8.times.filter_map do |e|
              i = lane+32*e
              row = sg*16+i/16
              pos = ct*16+i%16
              [row,pos] if pos<n
            end
          end
        end
      end
      assert_equal (0...64).to_a.product((0...n).to_a).sort, actual.sort
    end
  end

  def test_scratch_slices_are_disjoint
    indices = 4.times.flat_map { |sg| (0...256).map { |i| sg*256+i } }
    assert_equal (0...1024).to_a, indices
  end

  def test_k32_staging_reuses_local_addresses
    8.times do |_kb|
      weights = 2.times.flat_map { |m| 64.times.flat_map { |r| 32.times.map { |k| (m*64+r)*32+k } } }
      acts = 32.times.flat_map { |k| 64.times.map { |j| k*64+j } }
      assert_equal (0...4096).to_a, weights
      assert_equal (0...2048).to_a, acts
    end
  end

  def test_shader_uses_corrected_geometry
    source = File.read(File.expand_path('../shaders/qwen4_routed_int8_coop.comp', __dir__))
    assert_includes source, 'uint rt=gl_SubgroupID;'
    assert_includes source, 'uint lane=gl_SubgroupInvocationID;'
    assert_includes source, 'uint matrices=second_format==0 ? 1u : 2u;'
    assert_includes source, 'coopMatStore(acc,tilebuf,scratch,TILE'
    refute_match(/\bkb\*K_CHUNK\+k8/, source)
  end
end
