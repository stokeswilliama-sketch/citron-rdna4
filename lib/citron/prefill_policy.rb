module Citron
  # Server checkpoints and draft suffixes are independent of the GPU tile size.
  module PrefillPolicy
    class LayoutError < RangeError; end

    DEFAULT_CHECKPOINT = 8192
    DRAFT_WINDOW = 2048
    INJECT_ROWS = 32

    def self.checkpoint_span(batch, env = ENV)
      value = env.fetch('CITRON_PREFILL_CHECKPOINT_TOKENS', [DEFAULT_CHECKPOINT,batch].max).to_s
      raise ArgumentError, 'CITRON_PREFILL_CHECKPOINT_TOKENS must be a nonnegative integer' unless /\A[0-9]+\z/.match?(value)
      span = Integer(value,10)
      if span.positive? && span < batch
        raise ArgumentError, 'prefill checkpoint span must be zero or at least the GPU batch width'
      end
      span
    end

    def self.next_boundary(position, boundary, span)
      span.zero? ? boundary : [boundary,(position/span+1)*span].min
    end

    # Mode 26 reuses the eight-row verifier and commits all rows. Mode 25
    # (unverified 16-row prefill) is retired; never dispatch it.
    COMMITTED_SHORT_WIDTH = 8
    COMMITTED_SHORT_MODE = 26
    SHORT_TAILS = [[COMMITTED_SHORT_WIDTH,COMMITTED_SHORT_MODE].freeze].freeze

    def self.validate_committed_short!(batch, tokens, ordinary:, split_ffn:, looped:, env: ENV)
      enabled = kernel_choice('CITRON_PREFILL_SHORT_TAILS',%w[0 1],'0',env)=='1'
      return false unless enabled && tokens.nil? && batch >= 4096
      if ordinary || split_ffn || looped || env['CITRON_RDNA4_DELTA_PARITY']!='1' || env.key?('CITRON_REPLAY')
        raise ArgumentError, 'PF08 requires the parity-corrected DFlash2 verifier, without split FFN, loop adapter or replay'
      end
      true
    end

    def self.tail_modes(batch, tokens, env = ENV, committed_short: false)
      short_tails = committed_short && validate_committed_short!(batch,tokens,ordinary:false,split_ffn:false,looped:false,env:env)
      if tokens.nil? && (batch >= 16384 || env['CITRON_PREFILL_REUSABLE_TAILS']=='1' || short_tails) && batch >= 4096
        large, medium = batch > 4096 ? [4096,512] : [1024,128]
        modes = [[large,20],[medium,21],[32,14]]
        return short_tails ? modes+SHORT_TAILS : modes
      end
      bulk = tokens ? (tokens%batch)/128*128 : (batch >= 1024 ? 512 : 0)
      short = tokens ? tokens%batch%32 : 0
      [[bulk,20],[32,14],[short,21]].select { |width,_| width>1 && width<batch }
    end

    # Shared by the actual server verifier and portable tests. Never submit
    # a speculative or state-transfer schedule as ordinary prefill.
    def self.each_batch(count, batch, tails)
      return enum_for(__method__,count,batch,tails) unless block_given?
      widths = (batch == 1 ? [] : [[batch,1]]) + tails + [[1,0]]
      unless count >= 0 && batch >= 1 && widths.map(&:first).each_cons(2).all? { |a,b| a>b } &&
             tails.all? { |width,mode| [14,20,21].include?(mode) || [width,mode]==SHORT_TAILS.first } && widths.map(&:last).uniq.size==widths.size
        raise ArgumentError, 'invalid prefill schedule'
      end
      offset = 0
      widths.each do |width,mode|
        while offset+width <= count
          yield offset,width,mode
          offset += width
        end
      end
    end

    # The compact feature buffer retains the last 2048 rows of each dispatch.
    def self.draft_chunks(first, rows, stop)
      raise ArgumentError, 'prefill dispatch exceeds checkpoint boundary' if first+rows>stop
      offset = [stop-DRAFT_WINDOW-first,0].max
      retained = [rows-DRAFT_WINDOW,0].max
      (offset...rows).step(INJECT_ROWS).map do |i|
        [first+i,[INJECT_ROWS,rows-i].min,i-retained]
      end
    end

    # Vulkan guarantees only 65535 workgroups per dimension. Flatten the
    # two-dimensional transpose grid in the shader without padding tiles.
    def self.transpose_grid(batch, cols)
      raise ArgumentError, 'transpose requires aligned columns' unless (cols%1024).zero?
      groups = batch*(cols/1024)
      groups <= 65535 ? [groups,1] : [batch,cols/1024]
    end

    # Experimental load/unpack variants retain the measured 128/K64 tiles.
    # Never silently substitute a different geometry for a requested mode.
    def self.wmma_variants(backbone, routed, env = ENV)
      direct = kernel_choice('CITRON_RDNA4_PREFILL_OPERANDS',%w[default direct],'default',env)=='direct'
      stream = kernel_choice('CITRON_RDNA4_PREFILL_GRID',%w[default stream],'default',env)=='stream'
      if direct && (backbone!=128 || routed!=64)
        raise ArgumentError, 'direct WMMA operands require backbone=128 and routed=64'
      end
      raise ArgumentError, 'streamed IQ grid requires routed=64' if stream && routed!=64
      dense_suffix = backbone==64 ? '64' : direct ? '_direct' : ''
      routed_suffix = routed==32 ? '_k32' : (direct ? '_direct' : '') + (stream ? '_stream' : '')
      {dense:"qwen4_dense_wmma#{dense_suffix}",backbone:"qwen4_backbone_wmma#{dense_suffix}",
       routed:"qwen4_routed_wmma#{routed_suffix}"}.freeze
    end

    # Native INT8 routed FFN (P8K). Explicit opt-in only. The int8xint8 ->
    # int32 cooperative-matrix path is validated in
    # diagnostics/p8k-int8-wmma-correctness (9/9 bit-exact on RX 9070) and the
    # production coop-mat shader is built/integrated (qwen4_routed_int8_coop);
    # CITRON_RDNA4_PREFILL_INT8_BACKEND=dp4a selects the previous DP4A kernel.
    # 'auto' stays on FP16 until the production INT8 acceptance gates pass.
    INT8_ROUTED_FORMATS = [18, 21].freeze # G_IQ3XXS, G_IQ3S (DP4A)
    # Native INT8 coop-mat supports all compact GSQ-RCO/Swift IQ2/IQ3 formats:
    # G_IQ2XXS(16), G_IQ2XS(17), G_IQ3XXS(18), G_IQ3S(21), G_IQ2S(22).
    INT8_COOP_ROUTED_FORMATS = [16, 17, 18, 21, 22].freeze

    def self.prefill_math(env = ENV)
      value = env.fetch('CITRON_RDNA4_PREFILL_MATH','fp16').to_s
      unless %w[fp16 int8 auto].include?(value)
        raise ArgumentError, 'CITRON_RDNA4_PREFILL_MATH must be fp16, int8 or auto'
      end
      value
    end

    def self.int8_backend(env = ENV)
      kernel_choice('CITRON_RDNA4_PREFILL_INT8_BACKEND', %w[coop dp4a], 'coop', env)
    end

    def self.int8_supported_formats(backend = 'coop')
      backend == 'coop' ? INT8_COOP_ROUTED_FORMATS : INT8_ROUTED_FORMATS
    end

    def self.int8_routed_shader(first_format, second_format, env = ENV, device_capable: nil)
      # Disabled by default; 'auto' remains conservative on FP16 until
      # production INT8 acceptance gates pass. Explicit 'int8' validates
      # backend/capability settings eagerly and requires both hardware
      # capability and an explicit validation acknowledgement.
      return nil unless prefill_math(env) == 'int8'
      backend = int8_backend(env)
      capable = int8_capable?(env, device_capable: device_capable)
      return nil unless env['CITRON_RDNA4_PREFILL_INT8_VALIDATED'] == '1'
      return nil unless capable
      allowed = int8_supported_formats(backend)
      fmt=(first_format & 255)-32
      return nil unless allowed.include?(fmt)
      return nil if second_format!=0 && !allowed.include?((second_format & 255)-32)
      backend=='coop' ? 'qwen4_routed_int8_coop' : 'qwen4_routed_int8'
    end

    # FIX09: hardware capability enforcement. src/compute.c queries actual
    # Vulkan device features (VK_KHR_cooperative_matrix, shaderInt8,
    # 16x16x16 signed int8->int32 tuple on compute, and wave32) and exposes
    # Compute.int8_coop_capable?(ctx). A manual env override cannot enable
    # native INT8 when device_capable is false.
    def self.int8_capable?(env = ENV, device_capable: nil)
      flag = kernel_choice('CITRON_RDNA4_PREFILL_INT8_CAPABLE', %w[0 1], '1', env)
      return false if device_capable == false
      flag == '1'
    end

    # FIX10: return why an explicit INT8 request cannot use the int8 kernel, or
    # nil when it can. Callers record and warn on fallback (never silent).
    def self.int8_unsupported_reason(first_format, second_format, env = ENV, device_capable: nil)
      return nil if int8_routed_shader(first_format, second_format, env, device_capable: device_capable)
      backend = int8_backend(env)
      allowed = int8_supported_formats(backend)
      label = backend == 'coop' ? 'INT8_COOP_ROUTED_FORMATS' : 'INT8_ROUTED_FORMATS'
      return 'device lacks native int8 cooperative-matrix support (shaderInt8 + 16x16x16 int8->int32 + wave32)' if device_capable == false
      return 'device lacks int8 cooperative-matrix support (CITRON_RDNA4_PREFILL_INT8_CAPABLE=0)' unless int8_capable?(env, device_capable: device_capable)
      return 'missing CITRON_RDNA4_PREFILL_INT8_VALIDATED=1 acknowledgement' unless env['CITRON_RDNA4_PREFILL_INT8_VALIDATED'] == '1'
      fmt=(first_format & 255)-32
      return "gate/up format #{first_format} (index #{fmt}) not in #{label} #{allowed.inspect}" unless allowed.include?(fmt)
      return "second format #{second_format} (index #{(second_format & 255)-32}) not in #{label}" if second_format!=0 && !allowed.include?((second_format & 255)-32)
      'unsupported INT8 backend'
    end

    def self.kernel_choice(key, choices, default, env = ENV)
      value = env.fetch(key,default)
      raise ArgumentError, "#{key} must be one of #{choices.join(', ')}" unless choices.include?(value)
      value
    end
  end
end
