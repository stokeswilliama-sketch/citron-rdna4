# Frozen EX05 profile and portable acceptance math. No GPU dependencies.
module Citron
  module DFlashCandidate
    module_function
    BASE = {
      'CITRON_HOST_STAGING'=>'1', 'CITRON_VRAM_GUARD_MIB'=>'512', 'CITRON_VRAM_RESERVE_MIB'=>'512',
      'CITRON_RDNA4_DELTA_PARITY'=>'1', 'CITRON_DFLASH_VERIFY'=>'block',
      'CITRON_RDNA4_PREFILL_DELTA'=>'wave2', 'CITRON_RDNA4_PREFILL_BACKBONE'=>'128',
      'CITRON_RDNA4_PREFILL_ROUTED'=>'64', 'CITRON_RDNA4_PREFILL_OPERANDS'=>'default',
      'CITRON_RDNA4_PREFILL_GRID'=>'default', 'CITRON_PREFILL_MICROBATCH'=>'4096',
      'CITRON_PREFILL_CHECKPOINT_TOKENS'=>'32768', 'CITRON_PREFILL_REUSABLE_TAILS'=>'1'
    }.freeze
    WEIGHTS = {
      target: '6c9edd5ee7913f23bb57160408b0f9c7acf9d92354b84dcaba7bdbc0a0e5b033',
      ple: '419b93856e79a6f2338160d98d3b6b75042c57786af92c3010405b7b808dc4b4',
      draft: '7edcdaf1c20aa629e2638fbde50310db5f560aa3dabb863cddf47e7bd185ef18'
    }.freeze
    CONTEXTS = [16384,32768,65536].freeze
    MODES = %w[ordinary fixed pf08].freeze
    WIDTH = 8
    CONFIDENCE = 0.35
    def environment(mode, inherited = ENV)
      raise ArgumentError, 'invalid mode' unless MODES.include?(mode)
      inherited.keys.grep(/\ACITRON_/).to_h { |key| [key,nil] }.merge(BASE).merge(
        'CITRON_PREFILL_SHORT_TAILS'=>mode=='pf08' ? '1' : '0')
    end
    def apply!(mode, env = ENV)
      environment(mode,env).each { |k,v| v.nil? ? env.delete(k) : env[k]=v }
    end
    def validate_context(context)
      raise ArgumentError, 'context must be 16384, 32768 or 65536' unless CONTEXTS.include?(context)
    end
    def devices(summary)
      result={}; index=nil
      summary.each_line do |line|
        if (m=line.match(/\A\s*GPU(\d+):\s*\z/i))
          index=m[1].to_i; result[index]={}
        elsif index && (m=line.match(/\A\s*(deviceName|deviceType|driverName|driverInfo|apiVersion|driverVersion)\s*=\s*(.*?)\s*\z/))
          result[index][m[1]]=m[2]
        end
      end
      result
    end
    def rx9070?(device)
      device && device.fetch('deviceName','').match?(/\b(?:RX\s*9070|RX\s*9060|gfx1201|gfx1200)\b/i) &&
        device.fetch('deviceType','').match?(/DISCRETE_GPU/i)
    end
    def select_gpu(devices, requested=nil)
      matches=devices.keys.select { |i| rx9070?(devices[i]) }
      if requested.nil?
        raise ArgumentError, 'RX 9070 not uniquely identified; specify --gpu after vulkaninfo --summary' unless matches.size==1
        return matches.first
      end
      raise ArgumentError, 'selected Vulkan device is not an RX 9070 discrete GPU' unless matches.include?(requested)
      requested
    end
    def cli(mode, model:, draft:, gpu:, context:, port:)
      validate_context(context)
      raise ArgumentError, 'invalid mode' unless MODES.include?(mode)
      raise ArgumentError, 'invalid port' unless port.is_a?(Integer) && port.between?(1024,65535)
      raise ArgumentError, 'invalid GPU' unless gpu.is_a?(Integer) && gpu>=0
      raise ArgumentError, 'missing draft' if mode!='ordinary' && (!draft || draft.empty?)
      args=['--experimental','--listen',"127.0.0.1:#{port}",'--model',model,'--gpu',gpu.to_s,
        '--context-size',context.to_s,'--prefill-batch','16384','--cache-sessions','1','--cache-ram','4096',
        '--reasoning','off','--alias','qwen4-35b-a3b-rdna4','--seed','42','--temperature','0',
        '--top-k','20','--top-p','0.95','--min-p','0','--presence-penalty','0','--repetition-penalty','1.05']
      args+=['--draft',draft,'--dflash2-width',WIDTH.to_s,'--dflash2-confidence',CONFIDENCE.to_s,'--no-dflash2-adaptive'] if mode!='ordinary'
      args
    end
    def median(values)
      raise ArgumentError, 'no samples' if values.empty?
      a=values.sort; (a[(a.size-1)/2]+a[a.size/2])/2.0
    end
    def hash_ids(ids)
      require 'digest'
      Digest::SHA256.hexdigest(ids.pack('L<*'))
    end
    def token_parity(reference, candidate)
      reference==candidate
    end
    def benchmark_summary(rows, limit:, repeats:, high: false)
      raise ArgumentError, 'wrong repeat count' unless rows.size==repeats && repeats>0
      rates=rows.map { |r| r.fetch(:decode_tps) }
      raise ArgumentError, 'invalid timing' unless rates.all? { |x| x.finite? && x>0 }
      complete=rows.all? { |r| r[:output_tokens]==limit && r[:cached_tokens]==0 }
      exact=rows.all? { |r| r[:parity]==true }
      enough=rows.all? { |r| r[:acceptance] && r[:acceptance]>=0.80 }
      score=median(rates)
      {trials:rows.size,median_decode_tps:score,decode_range:rates.minmax,
       full_length:complete,token_parity:exact,high_acceptance:enough,
       sustained_440:high && limit>=4096 && repeats>=5 && complete && exact && enough && score>=440.0}
    end
    # Conservative simultaneous confidence radius via the multinomial L1 bound:
    # P(TV(empirical,p)>r) <= 2^k exp(-2 n r^2). p is the scalar device's
    # *filtered* target distribution on a fixed checkpoint, not a CPU oracle.
    def distribution(counts, probabilities, alpha: 0.0125, tolerance: 0.10)
      raise ArgumentError, 'invalid alpha/tolerance' unless alpha>0 && alpha<1 && tolerance>0 && tolerance<1
      n=counts.values.sum
      raise ArgumentError, 'invalid counts' unless n>0 && counts.values.all? { |v| v.is_a?(Integer) && v>=0 }
      raise ArgumentError, 'invalid target distribution' unless probabilities.values.all? { |v| v.finite? && v>=0 } &&
        (probabilities.values.sum-1).abs<1e-6
      p=probabilities.select { |_,v| v>0 }
      outside=counts.sum { |k,v| p.key?(k) ? 0 : v }
      tv=(counts.keys|p.keys).sum { |k| (counts.fetch(k,0).to_f/n-p.fetch(k,0.0)).abs }/2.0
      radius=Math.sqrt((p.size*Math.log(2)+Math.log(1.0/alpha))/(2*n))
      lower=[0.0,tv-radius].max; upper=[1.0,tv+radius].min
      verdict=if outside>0 || lower>tolerance then 'fail' elsif upper<=tolerance then 'pass' else 'inconclusive' end
      {draws:n,categories:p.size,outside_support:outside,empirical_tv:tv,lower_tv:lower,upper_tv:upper,
       alpha:alpha,tolerance:tolerance,status:verdict}
    end
  end
end
