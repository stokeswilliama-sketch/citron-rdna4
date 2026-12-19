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

class PrefillInt8CoopOptimizationInvariantsTest < Minitest::Test
  def test_strided_lds_layout_fits_under_32kib_and_is_disjoint
    sw_stride = 48
    sa_stride = 48
    sw_bytes = 2 * 64 * sw_stride
    sa_bytes = 64 * sa_stride
    total_lds = sw_bytes + sa_bytes + (2 * 64 * 4) + (64 * 4) + (4 * 256 * 4) + (64 * 64 * 4) + (64 * 4)
    assert_operator total_lds, :<, 32_768

    # All 128 lanes stage 64x32 activations into sa[pos * SA_STRIDE + k] with zero overlap.
    written = 128.times.flat_map do |tid|
      pos = tid >> 1
      half_k = tid & 1
      (0...16).map { |k| [pos, half_k * 16 + k] }
    end
    assert_equal (0...64).to_a.product((0...32).to_a).sort, written.sort
  end

  def test_shader_hoists_weights_and_reuses_col_major_activations
    source = File.read(File.expand_path('../shaders/qwen4_routed_int8_coop.comp', __dir__))
    assert_includes source, '#extension GL_GOOGLE_include_directive : require'
    assert_includes source, 'const uint SW_STRIDE=48;'
    assert_includes source, 'const uint SA_STRIDE=48;'
    assert_includes source, 'gl_CooperativeMatrixLayoutColumnMajor'
    kb_pos = source.index('for(uint kb=0;kb<blocks;kb++)')
    wg_pos = source.index('coopMatLoad(wg0,sw', kb_pos)
    ct_pos = source.index('for(uint ct=0;ct<columns;ct++)', kb_pos)
    assert wg_pos && ct_pos && wg_pos < ct_pos, 'weight coopMatLoad must be hoisted outside ct loop'
  end

  def test_iq3_signed_int8_bounds_and_blockwise_scaling
    # Verified from pinned ggml-common.h: iq3xxs_grid in [4..62], iq3s_grid in [1..15].
    [62, 15].each do |max_mag|
      assert_operator(-max_mag, :>=, -128)
      assert_operator(max_mag, :<=, 127)
      max_k32_dot = 32 * max_mag * 128
      assert_operator max_k32_dot, :<, (1 << 31) - 1
    end

    # Independently scaled K32 blocks must be scaled before accumulation.
    b0_dot, b0_ws, b0_as = 120, 0.25, 0.5
    b1_dot, b1_ws, b1_as = -80, 0.75, 0.2
    blockwise = (b0_dot * b0_ws * b0_as) + (b1_dot * b1_ws * b1_as)
    naive_combined = (b0_dot + b1_dot) * ((b0_ws * b0_as + b1_ws * b1_as) / 2.0)
    refute_in_delta blockwise, naive_combined, 1e-3
  end
end
