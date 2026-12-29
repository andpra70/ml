import { useMemo, useState } from 'react';
import JSZip from 'jszip';
import { Copy, Check, Download, FolderArchive } from 'lucide-react';
import type {
  Dataset,
  ExportStackConfig,
  MLLibrary,
  RuntimeStack,
  TrainedModelArtifact,
} from '../types/ml';
import { generateProjectFiles } from '../lib/codeGenerator';
import { triggerFileDownload } from '../lib/datasetUtils';
import { InfoTooltip } from './InfoTooltip';

interface ExportStackViewProps {
  dataset: Dataset;
  model: TrainedModelArtifact | null;
  stack: ExportStackConfig;
  onChangeStack: (next: ExportStackConfig) => void;
  onLogExport: (summary: string) => void;
}

const RUNTIMES: { id: RuntimeStack; label: string; desc: string }[] = [
  { id: 'hybrid-full', label: 'Full-Stack Ibrido', desc: 'Bun + Vite (frontend) e Python CUDA v13 (backend)' },
  { id: 'bun-vite', label: 'Bun + Vite', desc: 'Esecuzione locale ad alta velocità nel browser e server Bun' },
  { id: 'python-cuda13', label: 'Python + CUDA v13', desc: 'Backend FastAPI con Docker GPU per produzione' },
  { id: 'vite-node', label: 'Vite + Node.js', desc: 'SPA standard ottimizzata per inferenza client' },
];

const LIBRARIES: { id: MLLibrary; label: string; desc: string }[] = [
  { id: 'pytorch-cuda13', label: 'PyTorch 2.x (CUDA v13)', desc: 'Reti neurali con AMP FP16 su GPU NVIDIA' },
  { id: 'onnx-runtime-web', label: 'ONNX Runtime Web', desc: 'Inferenza WebGPU/WASM cross-platform' },
  { id: 'tensorflow-js', label: 'TensorFlow.js', desc: 'Training e inferenza diretta su WebGPU' },
  { id: 'custom-webgpu-wgsl', label: 'WebGPU WGSL Nativo', desc: 'Compute shader custom a zero dipendenze' },
  { id: 'scikit-learn', label: 'Scikit-Learn', desc: 'Pipeline tabellari e Random Forest' },
  { id: 'xgboost', label: 'XGBoost GPU', desc: 'Gradient boosting ad alte prestazioni' },
];

export function ExportStackView({
  dataset,
  model,
  stack,
  onChangeStack,
  onLogExport,
}: ExportStackViewProps) {
  const files = useMemo(() => generateProjectFiles(stack, dataset, model), [stack, dataset, model]);
  const [selectedPath, setSelectedPath] = useState<string>(files[0]?.path || 'model_manifest.json');
  const [copied, setCopied] = useState(false);
  const [zipBusy, setZipBusy] = useState(false);

  const activeFile = files.find((f) => f.path === selectedPath) ?? files[0];

  const handleCopy = async () => {
    if (!activeFile) return;
    try {
      await navigator.clipboard.writeText(activeFile.content);
      setCopied(true);
      setTimeout(() => setCopied(false), 1800);
      onLogExport(`Copiato negli appunti: ${activeFile.path}`);
    } catch {
      // clipboard blocked fallback
    }
  };

  const handleDownloadSingle = () => {
    if (!activeFile) return;
    const base = activeFile.path.split('/').pop() || activeFile.path;
    triggerFileDownload(activeFile.content, base);
    onLogExport(`Scaricato file singolo: ${activeFile.path}`);
  };

  const handleDownloadZip = async () => {
    setZipBusy(true);
    try {
      const zip = new JSZip();
      for (const f of files) {
        zip.file(f.path, f.content);
      }
      if (model) {
        zip.file(
          'artifacts/model_weights_browser.json',
          JSON.stringify(
            {
              modelId: model.id,
              name: model.name,
              scaler: model.scaler,
              targetClasses: model.targetClasses,
              targetStats: model.targetStats,
              weights: model.weights,
              metrics: model.metrics,
            },
            null,
            2,
          ),
        );
      }
      const readme = `# ${dataset.name} — Modula ML Export\n\nStack: ${stack.runtime} · ${stack.library} · ${stack.accelerator}\n\n## Avvio rapido locale\n\n### Frontend (Bun + Vite)\n\`\`\`bash\nbun install\nbun run dev\n\`\`\`\n\n### Backend Python + CUDA v13.0\n\`\`\`bash\npip install -r backend/requirements.txt\npython backend/train.py\nuvicorn backend.main:app --host 0.0.0.0 --port ${stack.port}\n\`\`\`\n`;
      zip.file('README.md', readme);

      const blob = await zip.generateAsync({ type: 'blob' });
      const url = URL.createObjectURL(blob);
      const a = document.createElement('a');
      a.href = url;
      a.download = `${dataset.name.toLowerCase().replace(/\s+/g, '_')}_${stack.runtime}.zip`;
      document.body.appendChild(a);
      a.click();
      document.body.removeChild(a);
      setTimeout(() => URL.revokeObjectURL(url), 1000);
      onLogExport(`Pacchetto progetto esportato (.zip) — ${files.length + 1} file (${stack.runtime} · ${stack.library})`);
    } finally {
      setZipBusy(false);
    }
  };

  return (
    <div className="space-y-6">
      <div className="flex flex-col lg:flex-row lg:items-center lg:justify-between gap-4 pb-5 border-b border-[#E2E6EC] dark:border-[#1F2937]">
        <div>
          <h1 className="text-xl font-semibold text-[#111827] dark:text-[#F1F5F9] tracking-tight">
            Scelta stack tecnologico ed export codice
          </h1>
          <p className="mt-1 text-xs text-[#6B7280] dark:text-[#94A3B8]">
            Configura runtime locale (Bun, Vite, WebGPU, WebNN) e backend Python CUDA v13.0 pronto per il deployment in produzione.
          </p>
        </div>

        <InfoTooltip
          title="Esporta progetto completo"
          description="Impacchetta in un archivio .zip tutti i file generati per lo stack selezionato, i pesi reali addestrati nel browser e il README di avvio."
          side="bottom"
        >
          <button
            type="button"
            onClick={handleDownloadZip}
            disabled={zipBusy}
            className="inline-flex items-center gap-2 px-4 py-2 text-xs font-medium text-white bg-[#0F766E] hover:bg-[#0D625B] dark:bg-[#0D9488] dark:hover:bg-[#0F766E] disabled:opacity-50 rounded-md transition-colors cursor-pointer whitespace-nowrap shrink-0"
          >
            <FolderArchive className="w-3.5 h-3.5" />
            {zipBusy ? 'Generazione archivio...' : 'Scarica progetto (.zip)'}
          </button>
        </InfoTooltip>
      </div>

      {/* Stack Configuration */}
      <div className="grid grid-cols-1 xl:grid-cols-2 gap-6">
        <div className="bg-white dark:bg-[#111822] border border-[#E2E6EC] dark:border-[#1F2937] rounded-lg p-5 space-y-4">
          <h2 className="text-sm font-semibold text-[#111827] dark:text-[#F1F5F9]">
            Runtime e ambiente di esecuzione
          </h2>
          <div className="grid grid-cols-1 sm:grid-cols-2 gap-2.5">
            {RUNTIMES.map((rt) => {
              const active = stack.runtime === rt.id;
              return (
                <InfoTooltip key={rt.id} title={rt.label} description={rt.desc} side="top" className="block w-full">
                  <button
                    type="button"
                    onClick={() => onChangeStack({ ...stack, runtime: rt.id })}
                    className={`w-full text-left p-3 rounded-md border transition-colors cursor-pointer ${
                      active
                        ? 'border-[#0F766E] bg-[#F0FDFA] dark:bg-[#0F766E]/15'
                        : 'border-[#E2E6EC] dark:border-[#1F2937] hover:border-[#CBD5E1] dark:hover:border-[#334155]'
                    }`}
                  >
                    <div className="text-xs font-semibold text-[#111827] dark:text-[#F1F5F9]">{rt.label}</div>
                    <div className="mt-0.5 text-[11px] text-[#6B7280] dark:text-[#94A3B8]">{rt.desc}</div>
                  </button>
                </InfoTooltip>
              );
            })}
          </div>

          <div className="pt-3 border-t border-[#E2E6EC] dark:border-[#1F2937] grid grid-cols-3 gap-3">
            <div>
              <label className="block text-[11px] font-medium text-[#6B7280] dark:text-[#94A3B8] mb-1">
                Acceleratore target
              </label>
              <select
                value={stack.accelerator}
                onChange={(e) =>
                  onChangeStack({ ...stack, accelerator: e.target.value as ExportStackConfig['accelerator'] })
                }
                className="w-full px-2.5 py-1.5 text-xs rounded border border-[#D1D5DB] dark:border-[#334155] bg-white dark:bg-[#0F172A] text-[#111827] dark:text-[#F1F5F9]"
              >
                <option value="cuda13">CUDA v13.0</option>
                <option value="webgpu">WebGPU</option>
                <option value="webnn">WebNN</option>
                <option value="wasm">WASM SIMD</option>
                <option value="cpu">CPU Locale</option>
              </select>
            </div>
            <div>
              <label className="block text-[11px] font-medium text-[#6B7280] dark:text-[#94A3B8] mb-1">
                Precisione
              </label>
              <select
                value={stack.quantization}
                onChange={(e) =>
                  onChangeStack({ ...stack, quantization: e.target.value as ExportStackConfig['quantization'] })
                }
                className="w-full px-2.5 py-1.5 text-xs font-mono rounded border border-[#D1D5DB] dark:border-[#334155] bg-white dark:bg-[#0F172A] text-[#111827] dark:text-[#F1F5F9]"
              >
                <option value="fp32">FP32</option>
                <option value="fp16">FP16 AMP</option>
                <option value="int8">INT8</option>
              </select>
            </div>
            <div>
              <label className="block text-[11px] font-medium text-[#6B7280] dark:text-[#94A3B8] mb-1">
                Porta API
              </label>
              <input
                type="number"
                value={stack.port}
                onChange={(e) => onChangeStack({ ...stack, port: Number(e.target.value) || 8000 })}
                className="w-full px-2.5 py-1.5 text-xs font-mono tabular-nums rounded border border-[#D1D5DB] dark:border-[#334155] bg-white dark:bg-[#0F172A] text-[#111827] dark:text-[#F1F5F9]"
              />
            </div>
          </div>

          <div className="flex flex-wrap gap-5 pt-2 text-xs text-[#374151] dark:text-[#CBD5E1]">
            <label className="inline-flex items-center gap-2 cursor-pointer">
              <input
                type="checkbox"
                checked={stack.includeFastApi}
                onChange={(e) => onChangeStack({ ...stack, includeFastApi: e.target.checked })}
                className="accent-[#0F766E]"
              />
              Backend FastAPI
            </label>
            <label className="inline-flex items-center gap-2 cursor-pointer">
              <input
                type="checkbox"
                checked={stack.includeDocker}
                onChange={(e) => onChangeStack({ ...stack, includeDocker: e.target.checked })}
                className="accent-[#0F766E]"
              />
              Dockerfile CUDA v13
            </label>
            <label className="inline-flex items-center gap-2 cursor-pointer">
              <input
                type="checkbox"
                checked={stack.includeTelemetry}
                onChange={(e) => onChangeStack({ ...stack, includeTelemetry: e.target.checked })}
                className="accent-[#0F766E]"
              />
              Metriche Prometheus
            </label>
          </div>
        </div>

        <div className="bg-white dark:bg-[#111822] border border-[#E2E6EC] dark:border-[#1F2937] rounded-lg p-5 space-y-4">
          <h2 className="text-sm font-semibold text-[#111827] dark:text-[#F1F5F9]">
            Libreria di machine learning
          </h2>
          <div className="grid grid-cols-1 sm:grid-cols-2 gap-2.5">
            {LIBRARIES.map((lib) => {
              const active = stack.library === lib.id;
              return (
                <InfoTooltip key={lib.id} title={lib.label} description={lib.desc} side="top" className="block w-full">
                  <button
                    type="button"
                    onClick={() => onChangeStack({ ...stack, library: lib.id })}
                    className={`w-full text-left p-3 rounded-md border transition-colors cursor-pointer ${
                      active
                        ? 'border-[#0F766E] bg-[#F0FDFA] dark:bg-[#0F766E]/15'
                        : 'border-[#E2E6EC] dark:border-[#1F2937] hover:border-[#CBD5E1] dark:hover:border-[#334155]'
                    }`}
                  >
                    <div className="text-xs font-semibold text-[#111827] dark:text-[#F1F5F9]">{lib.label}</div>
                    <div className="mt-0.5 text-[11px] text-[#6B7280] dark:text-[#94A3B8]">{lib.desc}</div>
                  </button>
                </InfoTooltip>
              );
            })}
          </div>

          <div className="pt-2 text-xs text-[#6B7280] dark:text-[#94A3B8] tabular-nums">
            Modello incluso: <span className="text-[#111827] dark:text-[#F1F5F9] font-medium">{model ? model.name : 'Configurazione base dataset'}</span>
            {model && (
              <>
                <span className="mx-1.5" aria-hidden="true">·</span>
                Miglior punteggio: <span className="font-mono text-[#0F766E] dark:text-[#2DD4BF]">{(model.metrics.primaryScore * 100).toFixed(2)}%</span>
              </>
            )}
          </div>
        </div>
      </div>

      {/* Generated Code Browser */}
      <div className="grid grid-cols-1 lg:grid-cols-12 bg-white dark:bg-[#111822] border border-[#E2E6EC] dark:border-[#1F2937] rounded-lg overflow-hidden">
        <div className="lg:col-span-3 border-b lg:border-b-0 lg:border-r border-[#E2E6EC] dark:border-[#1F2937] bg-[#F8FAFC] dark:bg-[#0D131C]">
          <div className="px-4 py-3 text-xs font-semibold text-[#4B5563] dark:text-[#94A3B8] border-b border-[#E2E6EC] dark:border-[#1F2937]">
            File generati ({files.length})
          </div>
          <div className="divide-y divide-[#E2E6EC]/70 dark:divide-[#1F2937]">
            {files.map((f) => {
              const active = f.path === activeFile?.path;
              return (
                <button
                  key={f.path}
                  type="button"
                  onClick={() => setSelectedPath(f.path)}
                  className={`w-full text-left px-4 py-2.5 text-xs font-mono transition-colors cursor-pointer truncate ${
                    active
                      ? 'bg-white dark:bg-[#111822] text-[#0F766E] dark:text-[#2DD4BF] font-medium'
                      : 'text-[#374151] dark:text-[#CBD5E1] hover:bg-white/60 dark:hover:bg-[#161F2C]'
                  }`}
                >
                  {f.path}
                </button>
              );
            })}
          </div>
        </div>

        <div className="lg:col-span-9 flex flex-col min-w-0">
          <div className="px-5 py-3 border-b border-[#E2E6EC] dark:border-[#1F2937] flex flex-wrap items-center justify-between gap-3">
            <div className="min-w-0">
              <div className="text-xs font-semibold font-mono text-[#111827] dark:text-[#F1F5F9] truncate">
                {activeFile?.path}
              </div>
              <div className="text-[11px] text-[#6B7280] dark:text-[#94A3B8] truncate">
                {activeFile?.description}
              </div>
            </div>
            <div className="flex items-center gap-2 shrink-0">
              <InfoTooltip
                title="Copia codice file"
                description="Copia negli appunti il contenuto completo del file attualmente selezionato."
                side="top"
              >
                <button
                  type="button"
                  onClick={handleCopy}
                  className="inline-flex items-center gap-1.5 px-3 py-1.5 text-xs font-medium rounded border border-[#D1D5DB] dark:border-[#334155] text-[#111827] dark:text-[#F1F5F9] hover:bg-[#F8FAFC] dark:hover:bg-[#1E293B] cursor-pointer whitespace-nowrap"
                >
                  {copied ? <Check className="w-3.5 h-3.5 text-emerald-600" /> : <Copy className="w-3.5 h-3.5" />}
                  {copied ? 'Copiato' : 'Copia'}
                </button>
              </InfoTooltip>
              <InfoTooltip
                title="Scarica file singolo"
                description="Salva localmente solo il file aperto nell'anteprima."
                side="top"
              >
                <button
                  type="button"
                  onClick={handleDownloadSingle}
                  className="inline-flex items-center gap-1.5 px-3 py-1.5 text-xs font-medium rounded border border-[#D1D5DB] dark:border-[#334155] text-[#111827] dark:text-[#F1F5F9] hover:bg-[#F8FAFC] dark:hover:bg-[#1E293B] cursor-pointer whitespace-nowrap"
                >
                  <Download className="w-3.5 h-3.5" />
                  Scarica file
                </button>
              </InfoTooltip>
            </div>
          </div>

          <pre className="p-5 text-xs font-mono leading-relaxed overflow-x-auto max-h-[460px] overflow-y-auto bg-[#0F172A] text-[#E2E8F0]">
            <code>{activeFile?.content}</code>
          </pre>
        </div>
      </div>
    </div>
  );
}
