import type { HardwareCapabilities } from '../types/ml';

export async function detectHardwareCapabilities(): Promise<HardwareCapabilities> {
  let webgpu = false;
  let webgpuAdapter: string | undefined;

  try {
    const nav = navigator as Navigator & {
      gpu?: {
        requestAdapter: () => Promise<{
          info?: { vendor?: string; architecture?: string; description?: string; device?: string };
        } | null>;
      };
      ml?: unknown;
      deviceMemory?: number;
    };

    if (nav.gpu && typeof nav.gpu.requestAdapter === 'function') {
      const adapter = await nav.gpu.requestAdapter();
      if (adapter) {
        webgpu = true;
        const info = adapter.info;
        if (info) {
          const parts = [info.vendor, info.architecture, info.description || info.device].filter(Boolean);
          webgpuAdapter = parts.length > 0 ? parts.join(' · ') : 'Adattatore WebGPU rilevato';
        } else {
          webgpuAdapter = 'Adattatore WebGPU disponibile';
        }
      }
    }

    const webnn = typeof nav.ml !== 'undefined';
    const wasm = typeof WebAssembly === 'object' && typeof WebAssembly.instantiate === 'function';
    let wasmSimd = false;
    if (wasm) {
      try {
        // Standard minimal WebAssembly SIMD feature probe
        wasmSimd = WebAssembly.validate(
          new Uint8Array([
            0, 97, 115, 109, 1, 0, 0, 0, 1, 5, 1, 96, 0, 1, 123, 3, 2, 1, 0, 10, 10, 1, 8, 0, 65, 0,
            253, 15, 253, 98, 11,
          ]),
        );
      } catch {
        wasmSimd = false;
      }
    }

    const cpuCores = navigator.hardwareConcurrency || 4;
    const deviceMemoryGb = typeof nav.deviceMemory === 'number' ? nav.deviceMemory : null;

    const ua = navigator.userAgent;
    let userAgentShort = 'Browser locale';
    if (ua.includes('Chrome/')) userAgentShort = 'Chromium';
    else if (ua.includes('Firefox/')) userAgentShort = 'Firefox';
    else if (ua.includes('Safari/') && !ua.includes('Chrome')) userAgentShort = 'Safari';

    return {
      webgpu,
      webgpuAdapter,
      webnn,
      wasm,
      wasmSimd,
      cpuCores,
      deviceMemoryGb,
      userAgentShort,
    };
  } catch {
    return {
      webgpu: false,
      webnn: false,
      wasm: typeof WebAssembly === 'object',
      wasmSimd: false,
      cpuCores: navigator.hardwareConcurrency || 4,
      deviceMemoryGb: null,
      userAgentShort: 'Browser locale',
    };
  }
}
