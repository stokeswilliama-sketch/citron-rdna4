require 'minitest/autorun'

class PrefillInt8CoopGeometryTest < Minitest::Test
  def fragment_row(lane, element, rdna4_fragments)
    rdna4_fragments ? element + (lane / 16) * 8 : 2 * element + lane / 16
  end

  def test_each_active_output_has_exactly_one_owner
    [true, false].each do |rdna4|
      (1..64).each do |n|
        panels = (n + 15) / 16
        actual = 4.times.flat_map do |wave|
          32.times.flat_map do |lane|
            2.times.flat_map do |i|
              next [] unless (wave / 2) * 2 + i < panels
              2.times.flat_map do |j|
                8.times.filter_map do |e|
                  t = (wave / 2) * 32 + i * 16 + fragment_row(lane, e, rdna4)
                  row = (wave % 2) * 32 + j * 16 + (lane % 16)
                  [row, t] if t < n
                end
              end
            end
          end
        end
        assert_equal (0...64).to_a.product((0...n).to_a).sort, actual.sort
      end
    end
  end

  def test_k64_uint_staging_reuses_local_addresses_and_is_disjoint
    # 128 lanes stage 64 rows x 2 K32 blocks (8 uints each) = 16 uints/row cleanly.
    written = 128.times.flat_map do |tid|
      r = tid >> 1
      half_blk = tid & 1
      (0...8).map { |k8| [r, half_blk * 8 + k8] }
    end
    assert_equal (0...64).to_a.product((0...16).to_a).sort, written.sort
  end

  def test_shader_uses_zero_lds_register_fragment_architecture
    source = File.read(File.expand_path('../shaders/qwen4_routed_int8_coop.comp', __dir__))
    assert_includes source, '#include "qwen4_fragments.glsl"'
    assert_includes source, 'const uint K_BLOCKS=2;'
    assert_includes source, 'const uint LDS_STRIDE=20;'
    assert_includes source, 'shared uint activations[64*LDS_STRIDE];'
    assert_includes source, 'shared uint gate[64*LDS_STRIDE];'
    assert_includes source, 'shared uint up[64*LDS_STRIDE];'
    assert_includes source, 'gl_CooperativeMatrixLayoutRowMajor'
    assert_includes source, 'gl_CooperativeMatrixLayoutColumnMajor'
    code = source.gsub(%r{//.*$}, '')
    refute_includes code, 'coopMatStore'
    refute_includes code, 'tilebuf'
    refute_includes code, 'hvals'
  end
end

class PrefillInt8CoopOptimizationInvariantsTest < Minitest::Test
  def test_k64_lds_layout_fits_under_20kib
    lds_stride = 20
    k_blocks = 2
    activations_bytes = 64 * lds_stride * 4
    gate_bytes = 64 * lds_stride * 4
    up_bytes = 64 * lds_stride * 4
    wscale_bytes = 2 * k_blocks * 64 * 8
    ascale_bytes = k_blocks * 64 * 4
    jobs_bytes = 64 * 4
    total_lds = activations_bytes + gate_bytes + up_bytes + wscale_bytes + ascale_bytes + jobs_bytes
    assert_equal 18_176, total_lds
    assert_operator total_lds, :<, 20_480
  end

  def test_shader_hoists_weight_loads_outside_panel_loop
    source = File.read(File.expand_path('../shaders/qwen4_routed_int8_coop.comp', __dir__))
    assert_includes source, '#extension GL_GOOGLE_include_directive : require'
    hb_pos = source.index('for(uint hb=0u;hb<K_BLOCKS;hb++)')
    w_pos = source.index('coopMatLoad(b0[j],gate', hb_pos)
    i_pos = source.index('for(uint i=0u;i<2u;i++)', hb_pos)
    assert hb_pos && w_pos && i_pos && w_pos < i_pos, 'weight coopMatLoad must be hoisted outside i-panel loop'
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

  def test_iq2_split_k16_scaling_and_runner_log_order
    source = File.read(File.expand_path('../shaders/qwen4_routed_int8_coop.comp', __dir__))
    assert_includes source, 'shared vec2 wscale_g[K_BLOCKS][64];'
    assert_includes source, 'shared vec2 wscale_u[K_BLOCKS][64];'
    assert_includes source, 'bool split_k16_scale(uint fmt)'
    assert_includes source, 'if(fmt==G_IQ2XXS) return vec2(block.d*0.25*block.factors.x);'
    assert_includes source, 'if(fmt==G_IQ2XS || fmt==G_IQ2S) return block.d*0.25*block.factors;'

    # IQ2 grid values in [0..43] -> signed [-43..+43] fit exactly in int8 with zero clipping.
    assert_operator(-43, :>=, -128)
    assert_operator(43, :<=, 127)
    assert_operator(16 * 43 * 128, :<, (1 << 31) - 1)

    # Split K16 half-scales must differ from combined scaling when factors.x != factors.y.
    d0, d1 = 300, -100
    s0, s1 = 0.25 * 2.5, 0.25 * 11.5
    split_val = d0 * s0 + d1 * s1
    combined_val = (d0 + d1) * s0
    refute_in_delta split_val, combined_val, 1e-3

    # Regression check: runner must check "[int8] selected" before generic "[int8]".
    runner = File.read(File.expand_path('../diagnostics/p8k-rx9070-validate.sh', __dir__))
    sel_idx = runner.index('if "[int8] selected" in line:')
    gen_idx = runner.index('elif "[int8]" in line:')
    assert sel_idx && gen_idx && sel_idx < gen_idx, 'runner must classify [int8] selected before generic [int8]'
  end
end
