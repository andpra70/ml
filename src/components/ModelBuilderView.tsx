import { useState } from 'react';
import {
  ResponsiveContainer,
  LineChart,
  Line,
  BarChart,
  Bar,
  ScatterChart,
  Scatter,
  XAxis,
  YAxis,
  CartesianGrid,
  Tooltip,
} from 'recharts';
import { Play, Square, GripVertical, Check, Trophy, X } from 'lucide-react';
import type {
  AcceleratorBackend,
  ActivationType,
  Dataset,
  EpochMetric,
  HardwareCapabilities,
  ModelArchitecture,
  OptimizerType,
  ScalingMethod,
  TrainedModelArtifact,
  TrainingConfig,
} from '../types/ml';
import { isRecurrentArch } from '../lib/rnnEngine';
import { InfoTooltip } from './InfoTooltip';

const ARCH_TOOLTIPS: Record<ModelArchitecture, { desc: string; hint: string }> = {
  mlp: {
    desc: 'Rete neurale feedforward a più strati nascosti completamente connessi. Cattura relazioni non lineari complesse tramite backpropagation.',
    hint: 'Ideale per: dati tabulari medio-complessi',
  },
  logistic_regression: {
    desc: 'Classificatore lineare con funzione Softmax e regolarizzazione L2. Veloce, stabile e facile da interpretare tramite il segno dei pesi.',
    hint: 'Ideale per: baseline rapide di classificazione',
  },
  linear_regression: {
    desc: 'Modello lineare con penalizzazione L2 (Ridge) per stimare valori continui riducendo l’overfitting tra feature correlate.',
    hint: 'Ideale per: baseline di regressione continua',
  },
  random_forest: {
    desc: 'Ensemble di alberi decisionali CART indipendenti addestrati su campioni bootstrap. Robusto a outlier e scale diverse.',
    hint: 'Ideale per: dati tabulari eterogenei',
  },
  knn: {
    desc: 'Classifica o stima cercando i K esempi di training più vicini per distanza euclidea pesata. Nessun addestramento parametrico richiesto.',
    hint: 'Ideale per: dataset piccoli con confini locali',
  },
  rnn_vanilla: {
    desc: 'Cella ricorrente classica Elman con stato nascosto tanh e addestramento BPTT. Elabora i passi in sequenza uno dopo l’altro.',
    hint: 'Ideale per: sequenze corte e confronto didattico',
  },
  lstm: {
    desc: 'Long Short-Term Memory con 4 porte (forget, input, candidate, output) e stato di cella c_t che riduce la scomparsa del gradiente.',
    hint: 'Ideale per: serie temporali e dipendenze lunghe',
  },
  gru: {
    desc: 'Gated Recurrent Unit a 2 porte (update e reset). Offre capacità di memoria simile alla LSTM con meno parametri e training più rapido.',
    hint: 'Ideale per: serie temporali con budget ridotto',
  },
  bilstm: {
    desc: 'Doppia rete LSTM che legge la sequenza sia in avanti che all’indietro, concatenando i due stati finali prima della previsione.',
    hint: 'Ideale per: pattern che dipendono da tutto il contesto',
  },
  stacked_lstm: {
    desc: 'Due strati LSTM impilati in profondità: il primo estrae rappresentazioni temporali intermedie elaborate dal secondo.',
    hint: 'Ideale per: dinamiche temporali gerarchiche',
  },
};

const SCALING_TOOLTIPS: Record<ScalingMethod, string> = {
  standard: 'Centra ogni feature su media 0 e deviazione standard 1 (Z-score). Consigliato per MLP, RNN/LSTM e modelli lineari.',
  minmax: 'Comprime ogni feature nell’intervallo [0, 1]. Utile quando tutte le variabili devono condividere gli stessi limiti.',
  robust: 'Scala usando mediana e range interquartile (IQR). Riduce l’influenza di outlier estremi.',
  none: 'Mantiene i valori numerici originali. Indicato soprattutto per Random Forest (i gradienti usano comunque StandardScaler di sicurezza).',
};

const ACCEL_TOOLTIPS: Record<AcceleratorBackend, string> = {
  webgpu: 'Profilo accelerazione GPU locale tramite API WebGPU. Usa shader WGSL nei file esportati.',
  webnn: 'Profilo accelerazione NPU/GPU nativa tramite standard W3C WebNN (navigator.ml).',
  wasm: 'Profilo esecuzione WebAssembly con vettorizzazione SIMD per portabilità cross-browser.',
  cpu: 'Esecuzione diretta CPU in TypeScript puro sul processore locale.',
};

interface ModelBuilderViewProps {
  dataset: Dataset;
  config: TrainingConfig;
  hardware: HardwareCapabilities | null;
  isTraining: boolean;
  trainProgress: number;
  liveHistory: EpochMetric[];
  lastRun: TrainedModelArtifact | null;
  trainError: string | null;
  onChangeConfig: (next: TrainingConfig) => void;
  onStartTraining: () => void;
  onStopTraining: () => void;
  onGoToMonitoring: () => void;
  onGoToExport: () => void;
}

type DragPayload =
  | { kind: 'feature'; name: string }
  | { kind: 'scaling'; value: ScalingMethod }
  | { kind: 'arch'; value: ModelArchitecture }
  | { kind: 'accel'; value: AcceleratorBackend };

const SCALING_OPTIONS: { value: ScalingMethod; label: string; desc: string }[] = [
  { value: 'standard', label: 'StandardScaler', desc: 'Media 0, deviazione standard 1' },
  { value: 'minmax', label: 'Min-Max [0, 1]', desc: 'Riscala nel range unitario' },
  { value: 'robust', label: 'RobustScaler', desc: 'Usa mediana e range IQR' },
  { value: 'none', label: 'Nessuno', desc: 'Valori grezzi invariati' },
];

const ACCEL_OPTIONS: { value: AcceleratorBackend; label: string; desc: string }[] = [
  { value: 'webgpu', label: 'WebGPU', desc: 'Compute shader GPU locale' },
  { value: 'webnn', label: 'WebNN', desc: 'Accelerazione NPU/GPU nativa' },
  { value: 'wasm', label: 'WASM SIMD', desc: 'Vettorizzazione WebAssembly' },
  { value: 'cpu', label: 'CPU Locale', desc: 'Esecuzione TypeScript diretta' },
];

export function ModelBuilderView({
  dataset,
  config,
  hardware,
  isTraining,
  trainProgress,
  liveHistory,
  lastRun,
  trainError,
  onChangeConfig,
  onStartTraining,
  onStopTraining,
  onGoToMonitoring,
  onGoToExport,
}: ModelBuilderViewProps) {
  const [dragPayload, setDragPayload] = useState<DragPayload | null>(null);
  const [dropZoneActive, setDropZoneActive] = useState<string | null>(null);

  const isClassification = config.taskType === 'classification';

  const tabularArchOptions: { value: ModelArchitecture; label: string; desc: string }[] = [
    { value: 'mlp', label: 'Rete Neurale MLP', desc: 'Percettrone multistrato con backprop' },
    isClassification
      ? { value: 'logistic_regression', label: 'Regressione Logistica', desc: 'Classificatore lineare Softmax L2' }
      : { value: 'linear_regression', label: 'Regressione Ridge', desc: 'Modello lineare con regolarizzazione L2' },
    { value: 'random_forest', label: 'Random Forest', desc: 'Ensemble bagging di alberi decisionali' },
    { value: 'knn', label: 'K-Nearest Neighbors', desc: 'Vicinanza euclidea pesata' },
  ];

  const recurrentArchOptions: { value: ModelArchitecture; label: string; desc: string }[] = [
    { value: 'lstm', label: 'LSTM', desc: 'Long Short-Term Memory a 4 porte' },
    { value: 'gru', label: 'GRU', desc: 'Gated Recurrent Unit (update / reset)' },
    { value: 'bilstm', label: 'Bi-LSTM Bidirezionale', desc: 'Doppia LSTM avanti e indietro' },
    { value: 'stacked_lstm', label: 'Stacked LSTM (2 Layer)', desc: 'Due celle LSTM impilate in profondità' },
    { value: 'rnn_vanilla', label: 'RNN Vanilla (Elman)', desc: 'Cella ricorrente classica tanh + BPTT' },
  ];

  const archOptions = [...tabularArchOptions, ...recurrentArchOptions];
  const isRnn = isRecurrentArch(config.architecture);

  const availableColumns = dataset.columns.filter((c) => c !== config.targetColumn);
  const inactiveFeatures = availableColumns.filter((c) => !config.featureColumns.includes(c));

  const handleDragStart = (payload: DragPayload) => (e: React.DragEvent) => {
    setDragPayload(payload);
    e.dataTransfer.setData('application/json', JSON.stringify(payload));
    e.dataTransfer.effectAllowed = 'move';
  };

  const readPayload = (e: React.DragEvent): DragPayload | null => {
    try {
      const raw = e.dataTransfer.getData('application/json');
      if (raw) return JSON.parse(raw) as DragPayload;
    } catch {
      // ignore parse errors
    }
    return dragPayload;
  };

  const handleDropOnZone = (zone: 'features' | 'pool' | 'scaling' | 'arch' | 'accel') => (e: React.DragEvent) => {
    e.preventDefault();
    setDropZoneActive(null);
    const p = readPayload(e);
    setDragPayload(null);
    if (!p) return;

    if (zone === 'features' && p.kind === 'feature') {
      if (!config.featureColumns.includes(p.name)) {
        onChangeConfig({ ...config, featureColumns: [...config.featureColumns, p.name] });
      }
    } else if (zone === 'pool' && p.kind === 'feature') {
      onChangeConfig({
        ...config,
        featureColumns: config.featureColumns.filter((c) => c !== p.name),
      });
    } else if (zone === 'scaling' && p.kind === 'scaling') {
      onChangeConfig({ ...config, scaling: p.value });
    } else if (zone === 'arch' && p.kind === 'arch') {
      onChangeConfig({ ...config, architecture: p.value });
    } else if (zone === 'accel' && p.kind === 'accel') {
      onChangeConfig({ ...config, accelerator: p.value });
    }
  };

  const toggleFeature = (name: string) => {
    if (config.featureColumns.includes(name)) {
      if (config.featureColumns.length > 1) {
        onChangeConfig({
          ...config,
          featureColumns: config.featureColumns.filter((c) => c !== name),
        });
      }
    } else {
      onChangeConfig({ ...config, featureColumns: [...config.featureColumns, name] });
    }
  };

  const chartData = isTraining || liveHistory.length > 0 ? liveHistory : lastRun?.history ?? [];

  const getHardwareStatus = (acc: AcceleratorBackend) => {
    if (!hardware) return { ok: true, note: 'Rilevamento...' };
    if (acc === 'webgpu') return { ok: hardware.webgpu, note: hardware.webgpu ? 'Disponibile' : 'Fallback CPU' };
    if (acc === 'webnn') return { ok: hardware.webnn, note: hardware.webnn ? 'Disponibile' : 'Fallback CPU' };
    if (acc === 'wasm') return { ok: hardware.wasm, note: hardware.wasmSimd ? 'SIMD attivo' : 'Standard' };
    return { ok: true, note: `${hardware.cpuCores} core` };
  };

  return (
    <div className="space-y-6">
      {/* Header */}
      <div className="flex flex-col lg:flex-row lg:items-center lg:justify-between gap-4 pb-5 border-b border-[#E2E6EC] dark:border-[#1F2937]">
        <div>
          <h1 className="text-xl font-semibold text-[#111827] dark:text-[#F1F5F9] tracking-tight">
            Costruttore modelli drag-and-drop
          </h1>
          <p className="mt-1 text-xs text-[#6B7280] dark:text-[#94A3B8]">
            Trascina feature, blocco di scaling, architettura e backend di calcolo negli slot della pipeline, poi avvia l’addestramento locale.
          </p>
        </div>

        <div className="flex items-center gap-2.5 shrink-0">
          {isTraining ? (
            <InfoTooltip
              title="Interrompi addestramento"
              description="Ferma in sicurezza il loop di training corrente senza chiudere la pagina."
              side="bottom"
            >
              <button
                type="button"
                onClick={onStopTraining}
                className="inline-flex items-center gap-2 px-4 py-2 text-xs font-medium text-white bg-red-700 hover:bg-red-800 rounded-md transition-colors cursor-pointer whitespace-nowrap"
              >
                <Square className="w-3.5 h-3.5" />
                Interrompi ({Math.round(trainProgress * 100)}%)
              </button>
            </InfoTooltip>
          ) : (
            <InfoTooltip
              title="Avvia addestramento locale"
              description="Esegue realmente l'addestramento nel browser sulle feature attive, aggiorna le curve di Loss/punteggio in diretta e salva automaticamente il modello se batte il record."
              side="bottom"
            >
              <button
                type="button"
                onClick={onStartTraining}
                disabled={config.featureColumns.length === 0}
                className="inline-flex items-center gap-2 px-5 py-2 text-xs font-medium text-white bg-[#0F766E] hover:bg-[#0D625B] dark:bg-[#0D9488] dark:hover:bg-[#0F766E] disabled:opacity-40 rounded-md transition-colors cursor-pointer whitespace-nowrap"
              >
                <Play className="w-3.5 h-3.5" />
                Avvia addestramento
              </button>
            </InfoTooltip>
          )}
        </div>
      </div>

      {trainError && (
        <div className="px-4 py-3 rounded-lg bg-red-50 dark:bg-red-950/30 border border-red-200 dark:border-red-900/60 text-xs text-red-800 dark:text-red-300">
          {trainError}
        </div>
      )}

      {/* Drag-and-Drop Pipeline Canvas */}
      <div className="grid grid-cols-1 xl:grid-cols-12 gap-6">
        {/* Left Palette: Draggable Building Blocks */}
        <aside className="xl:col-span-4 space-y-5 bg-white dark:bg-[#111822] border border-[#E2E6EC] dark:border-[#1F2937] rounded-lg p-5">
          <div>
            <h2 className="text-xs font-semibold text-[#111827] dark:text-[#F1F5F9] mb-2">
              Colonne disponibili ({inactiveFeatures.length})
            </h2>
            <div
              onDragOver={(e) => {
                e.preventDefault();
                setDropZoneActive('pool');
              }}
              onDragLeave={() => setDropZoneActive(null)}
              onDrop={handleDropOnZone('pool')}
              className={`min-h-[64px] rounded-md border border-dashed p-2.5 flex flex-wrap gap-2 transition-colors ${
                dropZoneActive === 'pool'
                  ? 'border-[#0F766E] bg-[#F0FDFA] dark:bg-[#0F766E]/15'
                  : 'border-[#CBD5E1] dark:border-[#334155]'
              }`}
            >
              {inactiveFeatures.length === 0 ? (
                <span className="text-xs text-[#9CA3AF] dark:text-[#64748B] px-1 py-2">
                  Tutte le feature sono attive nella pipeline.
                </span>
              ) : (
                inactiveFeatures.map((col) => (
                  <button
                    key={col}
                    type="button"
                    draggable
                    onDragStart={handleDragStart({ kind: 'feature', name: col })}
                    onClick={() => toggleFeature(col)}
                    className="inline-flex items-center gap-1.5 px-2.5 py-1.5 text-xs font-mono rounded border border-[#D1D5DB] dark:border-[#334155] bg-[#F8FAFC] dark:bg-[#0F172A] text-[#374151] dark:text-[#CBD5E1] hover:border-[#0F766E] cursor-grab active:cursor-grabbing"
                  >
                    <GripVertical className="w-3 h-3 text-[#9CA3AF]" />
                    {col}
                  </button>
                ))
              )}
            </div>
          </div>

          <div className="space-y-4">
            <div>
              <h2 className="text-xs font-semibold text-[#111827] dark:text-[#F1F5F9] mb-2">
                Modelli tabulari
              </h2>
              <div className="space-y-1.5">
                {tabularArchOptions.map((opt) => {
                  const active = config.architecture === opt.value;
                  const tip = ARCH_TOOLTIPS[opt.value];
                  return (
                    <InfoTooltip
                      key={opt.value}
                      title={opt.label}
                      description={tip.desc}
                      hint={tip.hint}
                      side="right"
                      className="block w-full"
                    >
                      <button
                        type="button"
                        draggable
                        onDragStart={handleDragStart({ kind: 'arch', value: opt.value })}
                        onClick={() => onChangeConfig({ ...config, architecture: opt.value })}
                        className={`w-full text-left px-3 py-2 rounded-md border flex items-start justify-between gap-2 transition-colors cursor-grab active:cursor-grabbing ${
                          active
                            ? 'border-[#0F766E] bg-[#F0FDFA] dark:bg-[#0F766E]/15'
                            : 'border-[#E2E6EC] dark:border-[#1F2937] hover:border-[#CBD5E1] dark:hover:border-[#334155]'
                        }`}
                      >
                        <div className="flex items-start gap-2 min-w-0">
                          <GripVertical className="w-3.5 h-3.5 text-[#9CA3AF] mt-0.5 shrink-0" />
                          <div className="min-w-0">
                            <div className="text-xs font-medium text-[#111827] dark:text-[#F1F5F9]">
                              {opt.label}
                            </div>
                            <div className="text-[11px] text-[#6B7280] dark:text-[#94A3B8] truncate">
                              {opt.desc}
                            </div>
                          </div>
                        </div>
                        {active && <Check className="w-3.5 h-3.5 text-[#0F766E] dark:text-[#2DD4BF] shrink-0 mt-0.5" />}
                      </button>
                    </InfoTooltip>
                  );
                })}
              </div>
            </div>

            <div>
              <h2 className="text-xs font-semibold text-[#111827] dark:text-[#F1F5F9] mb-2">
                Modelli ricorrenti (RNN / LSTM)
              </h2>
              <div className="space-y-1.5">
                {recurrentArchOptions.map((opt) => {
                  const active = config.architecture === opt.value;
                  const tip = ARCH_TOOLTIPS[opt.value];
                  return (
                    <InfoTooltip
                      key={opt.value}
                      title={opt.label}
                      description={tip.desc}
                      hint={tip.hint}
                      side="right"
                      className="block w-full"
                    >
                      <button
                        type="button"
                        draggable
                        onDragStart={handleDragStart({ kind: 'arch', value: opt.value })}
                        onClick={() => onChangeConfig({ ...config, architecture: opt.value })}
                        className={`w-full text-left px-3 py-2 rounded-md border flex items-start justify-between gap-2 transition-colors cursor-grab active:cursor-grabbing ${
                          active
                            ? 'border-[#0F766E] bg-[#F0FDFA] dark:bg-[#0F766E]/15'
                            : 'border-[#E2E6EC] dark:border-[#1F2937] hover:border-[#CBD5E1] dark:hover:border-[#334155]'
                        }`}
                      >
                        <div className="flex items-start gap-2 min-w-0">
                          <GripVertical className="w-3.5 h-3.5 text-[#9CA3AF] mt-0.5 shrink-0" />
                          <div className="min-w-0">
                            <div className="text-xs font-medium text-[#111827] dark:text-[#F1F5F9]">
                              {opt.label}
                            </div>
                            <div className="text-[11px] text-[#6B7280] dark:text-[#94A3B8] truncate">
                              {opt.desc}
                            </div>
                          </div>
                        </div>
                        {active && <Check className="w-3.5 h-3.5 text-[#0F766E] dark:text-[#2DD4BF] shrink-0 mt-0.5" />}
                      </button>
                    </InfoTooltip>
                  );
                })}
              </div>
            </div>
          </div>

          <div>
            <h2 className="text-xs font-semibold text-[#111827] dark:text-[#F1F5F9] mb-2">
              Preprocessing e scaling
            </h2>
            <div className="grid grid-cols-2 gap-2">
              {SCALING_OPTIONS.map((opt) => {
                const active = config.scaling === opt.value;
                return (
                  <InfoTooltip
                    key={opt.value}
                    title={opt.label}
                    description={SCALING_TOOLTIPS[opt.value]}
                    side="right"
                    className="block w-full"
                  >
                    <button
                      type="button"
                      draggable
                      onDragStart={handleDragStart({ kind: 'scaling', value: opt.value })}
                      onClick={() => onChangeConfig({ ...config, scaling: opt.value })}
                      className={`w-full text-left px-2.5 py-2 rounded-md border text-xs transition-colors cursor-grab active:cursor-grabbing ${
                        active
                          ? 'border-[#0F766E] bg-[#F0FDFA] dark:bg-[#0F766E]/15 font-medium text-[#0F766E] dark:text-[#2DD4BF]'
                          : 'border-[#E2E6EC] dark:border-[#1F2937] text-[#374151] dark:text-[#CBD5E1] hover:border-[#CBD5E1]'
                      }`}
                    >
                      {opt.label}
                    </button>
                  </InfoTooltip>
                );
              })}
            </div>
          </div>

          <div>
            <h2 className="text-xs font-semibold text-[#111827] dark:text-[#F1F5F9] mb-2">
              Acceleratore hardware locale
            </h2>
            <div className="grid grid-cols-2 gap-2">
              {ACCEL_OPTIONS.map((opt) => {
                const active = config.accelerator === opt.value;
                const status = getHardwareStatus(opt.value);
                return (
                  <InfoTooltip
                    key={opt.value}
                    title={opt.label}
                    description={ACCEL_TOOLTIPS[opt.value]}
                    hint={`Stato rilevato: ${status.note}`}
                    side="right"
                    className="block w-full"
                  >
                    <button
                      type="button"
                      draggable
                      onDragStart={handleDragStart({ kind: 'accel', value: opt.value })}
                      onClick={() => onChangeConfig({ ...config, accelerator: opt.value })}
                      className={`w-full text-left px-2.5 py-2 rounded-md border text-xs transition-colors cursor-grab active:cursor-grabbing ${
                        active
                          ? 'border-[#0F766E] bg-[#F0FDFA] dark:bg-[#0F766E]/15 text-[#111827] dark:text-[#F1F5F9]'
                          : 'border-[#E2E6EC] dark:border-[#1F2937] text-[#374151] dark:text-[#CBD5E1]'
                      }`}
                    >
                      <div className="font-medium">{opt.label}</div>
                      <div className="text-[10px] text-[#6B7280] dark:text-[#94A3B8] mt-0.5">
                        {status.note}
                      </div>
                    </button>
                  </InfoTooltip>
                );
              })}
            </div>
          </div>
        </aside>

        {/* Right Workspace: Pipeline Drop Slots + Hyperparameters */}
        <div className="xl:col-span-8 space-y-6">
          {/* Ordered Visual Pipeline Slots */}
          <div className="bg-white dark:bg-[#111822] border border-[#E2E6EC] dark:border-[#1F2937] rounded-lg p-5 space-y-4">
            <div className="flex items-center justify-between gap-2">
              <h2 className="text-sm font-semibold text-[#111827] dark:text-[#F1F5F9]">
                Pipeline di addestramento attiva
              </h2>
              <span className="text-xs text-[#6B7280] dark:text-[#94A3B8] tabular-nums">
                Target: <span className="font-mono text-[#111827] dark:text-[#F1F5F9]">{config.targetColumn}</span>
                <span className="mx-2" aria-hidden="true">·</span>
                {isClassification ? 'Classificazione' : 'Regressione'}
              </span>
            </div>

            {/* Step 1: Feature Drop Zone */}
            <div
              onDragOver={(e) => {
                e.preventDefault();
                setDropZoneActive('features');
              }}
              onDragLeave={() => setDropZoneActive(null)}
              onDrop={handleDropOnZone('features')}
              className={`rounded-md border border-dashed p-4 transition-colors ${
                dropZoneActive === 'features'
                  ? 'border-[#0F766E] bg-[#F0FDFA] dark:bg-[#0F766E]/15'
                  : 'border-[#CBD5E1] dark:border-[#334155] bg-[#F8FAFC] dark:bg-[#0D131C]'
              }`}
            >
              <div className="text-[11px] font-medium text-[#6B7280] dark:text-[#94A3B8] mb-2">
                01. Feature in ingresso ({config.featureColumns.length} selezionate — trascina qui o clicca per rimuovere)
              </div>
              <div className="flex flex-wrap gap-2">
                {config.featureColumns.map((col) => (
                  <button
                    key={col}
                    type="button"
                    draggable
                    onDragStart={handleDragStart({ kind: 'feature', name: col })}
                    onClick={() => toggleFeature(col)}
                    className="inline-flex items-center gap-1.5 px-2.5 py-1 text-xs font-mono rounded bg-white dark:bg-[#111822] border border-[#0F766E]/50 text-[#0F766E] dark:text-[#2DD4BF] hover:border-red-400 hover:text-red-600 transition-colors cursor-pointer"
                  >
                    {col}
                    <X className="w-3 h-3" />
                  </button>
                ))}
              </div>
            </div>

            {/* Steps 2, 3, 4: Scaling -> Architecture -> Accelerator */}
            <div className="grid grid-cols-1 md:grid-cols-3 gap-4">
              <div
                onDragOver={(e) => {
                  e.preventDefault();
                  setDropZoneActive('scaling');
                }}
                onDragLeave={() => setDropZoneActive(null)}
                onDrop={handleDropOnZone('scaling')}
                className={`rounded-md border border-dashed p-4 transition-colors ${
                  dropZoneActive === 'scaling'
                    ? 'border-[#0F766E] bg-[#F0FDFA] dark:bg-[#0F766E]/15'
                    : 'border-[#CBD5E1] dark:border-[#334155] bg-[#F8FAFC] dark:bg-[#0D131C]'
                }`}
              >
                <div className="text-[11px] text-[#6B7280] dark:text-[#94A3B8]">02. Scaling</div>
                <div className="mt-1 text-sm font-semibold text-[#111827] dark:text-[#F1F5F9]">
                  {SCALING_OPTIONS.find((s) => s.value === config.scaling)?.label}
                </div>
                <div className="mt-0.5 text-[11px] text-[#6B7280] dark:text-[#94A3B8]">
                  {SCALING_OPTIONS.find((s) => s.value === config.scaling)?.desc}
                </div>
              </div>

              <div
                onDragOver={(e) => {
                  e.preventDefault();
                  setDropZoneActive('arch');
                }}
                onDragLeave={() => setDropZoneActive(null)}
                onDrop={handleDropOnZone('arch')}
                className={`rounded-md border border-dashed p-4 transition-colors ${
                  dropZoneActive === 'arch'
                    ? 'border-[#0F766E] bg-[#F0FDFA] dark:bg-[#0F766E]/15'
                    : 'border-[#CBD5E1] dark:border-[#334155] bg-[#F8FAFC] dark:bg-[#0D131C]'
                }`}
              >
                <div className="text-[11px] text-[#6B7280] dark:text-[#94A3B8]">03. Modello predittivo</div>
                <div className="mt-1 text-sm font-semibold text-[#111827] dark:text-[#F1F5F9]">
                  {archOptions.find((a) => a.value === config.architecture)?.label}
                </div>
                <div className="mt-0.5 text-[11px] text-[#6B7280] dark:text-[#94A3B8]">
                  {archOptions.find((a) => a.value === config.architecture)?.desc}
                </div>
              </div>

              <div
                onDragOver={(e) => {
                  e.preventDefault();
                  setDropZoneActive('accel');
                }}
                onDragLeave={() => setDropZoneActive(null)}
                onDrop={handleDropOnZone('accel')}
                className={`rounded-md border border-dashed p-4 transition-colors ${
                  dropZoneActive === 'accel'
                    ? 'border-[#0F766E] bg-[#F0FDFA] dark:bg-[#0F766E]/15'
                    : 'border-[#CBD5E1] dark:border-[#334155] bg-[#F8FAFC] dark:bg-[#0D131C]'
                }`}
              >
                <div className="text-[11px] text-[#6B7280] dark:text-[#94A3B8]">04. Esecuzione locale</div>
                <div className="mt-1 text-sm font-semibold text-[#111827] dark:text-[#F1F5F9]">
                  {ACCEL_OPTIONS.find((a) => a.value === config.accelerator)?.label}
                </div>
                <div className="mt-0.5 text-[11px] text-[#6B7280] dark:text-[#94A3B8]">
                  {getHardwareStatus(config.accelerator).note}
                </div>
              </div>
            </div>

            {/* Hyperparameters Grid */}
            <div className="pt-4 border-t border-[#E2E6EC] dark:border-[#1F2937] grid grid-cols-2 sm:grid-cols-4 gap-4">
              <div>
                <label className="block text-[11px] font-medium text-[#6B7280] dark:text-[#94A3B8] mb-1">
                  Split validazione
                </label>
                <select
                  value={config.testSplit}
                  onChange={(e) => onChangeConfig({ ...config, testSplit: Number(e.target.value) })}
                  className="w-full px-2.5 py-1.5 text-xs font-mono rounded border border-[#D1D5DB] dark:border-[#334155] bg-white dark:bg-[#0F172A] text-[#111827] dark:text-[#F1F5F9]"
                >
                  <option value={0.15}>15%</option>
                  <option value={0.2}>20%</option>
                  <option value={0.25}>25%</option>
                  <option value={0.3}>30%</option>
                </select>
              </div>

              {(config.architecture === 'mlp' || config.architecture === 'logistic_regression' || config.architecture === 'linear_regression' || isRnn) && (
                <>
                  <div>
                    <label className="block text-[11px] font-medium text-[#6B7280] dark:text-[#94A3B8] mb-1">
                      Epoche
                    </label>
                    <input
                      type="number"
                      min={8}
                      max={isRnn ? 80 : 100}
                      value={config.epochs}
                      onChange={(e) => onChangeConfig({ ...config, epochs: Math.max(8, Math.min(isRnn ? 80 : 100, Number(e.target.value))) })}
                      className="w-full px-2.5 py-1.5 text-xs font-mono tabular-nums rounded border border-[#D1D5DB] dark:border-[#334155] bg-white dark:bg-[#0F172A] text-[#111827] dark:text-[#F1F5F9]"
                    />
                  </div>
                  <div>
                    <label className="block text-[11px] font-medium text-[#6B7280] dark:text-[#94A3B8] mb-1">
                      Learning rate
                    </label>
                    <select
                      value={config.learningRate}
                      onChange={(e) => onChangeConfig({ ...config, learningRate: Number(e.target.value) })}
                      className="w-full px-2.5 py-1.5 text-xs font-mono rounded border border-[#D1D5DB] dark:border-[#334155] bg-white dark:bg-[#0F172A] text-[#111827] dark:text-[#F1F5F9]"
                    >
                      <option value={0.002}>0.002</option>
                      <option value={0.005}>0.005</option>
                      <option value={0.01}>0.01</option>
                      <option value={0.03}>0.03</option>
                      <option value={0.05}>0.05</option>
                    </select>
                  </div>
                  <div>
                    <label className="block text-[11px] font-medium text-[#6B7280] dark:text-[#94A3B8] mb-1">
                      Batch size
                    </label>
                    <select
                      value={config.batchSize}
                      onChange={(e) => onChangeConfig({ ...config, batchSize: Number(e.target.value) })}
                      className="w-full px-2.5 py-1.5 text-xs font-mono rounded border border-[#D1D5DB] dark:border-[#334155] bg-white dark:bg-[#0F172A] text-[#111827] dark:text-[#F1F5F9]"
                    >
                      <option value={16}>16</option>
                      <option value={32}>32</option>
                      <option value={64}>64</option>
                    </select>
                  </div>
                </>
              )}

              {config.architecture === 'mlp' && (
                <>
                  <div>
                    <label className="block text-[11px] font-medium text-[#6B7280] dark:text-[#94A3B8] mb-1">
                      Layer nascosti
                    </label>
                    <select
                      value={config.hiddenLayers}
                      onChange={(e) => onChangeConfig({ ...config, hiddenLayers: Number(e.target.value) })}
                      className="w-full px-2.5 py-1.5 text-xs font-mono rounded border border-[#D1D5DB] dark:border-[#334155] bg-white dark:bg-[#0F172A] text-[#111827] dark:text-[#F1F5F9]"
                    >
                      <option value={1}>1 layer</option>
                      <option value={2}>2 layer</option>
                      <option value={3}>3 layer</option>
                    </select>
                  </div>
                  <div>
                    <label className="block text-[11px] font-medium text-[#6B7280] dark:text-[#94A3B8] mb-1">
                      Neuroni per layer
                    </label>
                    <select
                      value={config.hiddenUnits}
                      onChange={(e) => onChangeConfig({ ...config, hiddenUnits: Number(e.target.value) })}
                      className="w-full px-2.5 py-1.5 text-xs font-mono rounded border border-[#D1D5DB] dark:border-[#334155] bg-white dark:bg-[#0F172A] text-[#111827] dark:text-[#F1F5F9]"
                    >
                      <option value={8}>8</option>
                      <option value={16}>16</option>
                      <option value={24}>24</option>
                      <option value={32}>32</option>
                    </select>
                  </div>
                  <div>
                    <label className="block text-[11px] font-medium text-[#6B7280] dark:text-[#94A3B8] mb-1">
                      Attivazione
                    </label>
                    <select
                      value={config.activation}
                      onChange={(e) => onChangeConfig({ ...config, activation: e.target.value as ActivationType })}
                      className="w-full px-2.5 py-1.5 text-xs font-mono rounded border border-[#D1D5DB] dark:border-[#334155] bg-white dark:bg-[#0F172A] text-[#111827] dark:text-[#F1F5F9]"
                    >
                      <option value="relu">ReLU</option>
                      <option value="tanh">Tanh</option>
                      <option value="sigmoid">Sigmoid</option>
                    </select>
                  </div>
                  <div>
                    <label className="block text-[11px] font-medium text-[#6B7280] dark:text-[#94A3B8] mb-1">
                      Ottimizzatore
                    </label>
                    <select
                      value={config.optimizer}
                      onChange={(e) => onChangeConfig({ ...config, optimizer: e.target.value as OptimizerType })}
                      className="w-full px-2.5 py-1.5 text-xs font-mono rounded border border-[#D1D5DB] dark:border-[#334155] bg-white dark:bg-[#0F172A] text-[#111827] dark:text-[#F1F5F9]"
                    >
                      <option value="adam">Adam</option>
                      <option value="sgd">SGD</option>
                    </select>
                  </div>
                </>
              )}

              {isRnn && (
                <>
                  <div>
                    <label className="block text-[11px] font-medium text-[#6B7280] dark:text-[#94A3B8] mb-1">
                      Passi sequenza
                    </label>
                    <select
                      value={config.sequenceLength || 4}
                      onChange={(e) => onChangeConfig({ ...config, sequenceLength: Number(e.target.value) })}
                      className="w-full px-2.5 py-1.5 text-xs font-mono rounded border border-[#D1D5DB] dark:border-[#334155] bg-white dark:bg-[#0F172A] text-[#111827] dark:text-[#F1F5F9]"
                    >
                      <option value={2}>2 step</option>
                      <option value={3}>3 step</option>
                      <option value={4}>4 step</option>
                      <option value={6}>6 step</option>
                      <option value={8}>8 step</option>
                    </select>
                  </div>
                  <div>
                    <label className="block text-[11px] font-medium text-[#6B7280] dark:text-[#94A3B8] mb-1">
                      Unità ricorrenti
                    </label>
                    <select
                      value={config.hiddenUnits}
                      onChange={(e) => onChangeConfig({ ...config, hiddenUnits: Number(e.target.value) })}
                      className="w-full px-2.5 py-1.5 text-xs font-mono rounded border border-[#D1D5DB] dark:border-[#334155] bg-white dark:bg-[#0F172A] text-[#111827] dark:text-[#F1F5F9]"
                    >
                      <option value={8}>8 unità</option>
                      <option value={12}>12 unità</option>
                      <option value={16}>16 unità</option>
                      <option value={24}>24 unità</option>
                    </select>
                  </div>
                  <div>
                    <label className="block text-[11px] font-medium text-[#6B7280] dark:text-[#94A3B8] mb-1">
                      Gradient clip
                    </label>
                    <select
                      value={config.gradClip || 1}
                      onChange={(e) => onChangeConfig({ ...config, gradClip: Number(e.target.value) })}
                      className="w-full px-2.5 py-1.5 text-xs font-mono rounded border border-[#D1D5DB] dark:border-[#334155] bg-white dark:bg-[#0F172A] text-[#111827] dark:text-[#F1F5F9]"
                    >
                      <option value={0.5}>0.5</option>
                      <option value={1}>1.0</option>
                      <option value={2}>2.0</option>
                      <option value={5}>5.0</option>
                    </select>
                  </div>
                  <div>
                    <label className="block text-[11px] font-medium text-[#6B7280] dark:text-[#94A3B8] mb-1">
                      Ottimizzatore
                    </label>
                    <select
                      value={config.optimizer}
                      onChange={(e) => onChangeConfig({ ...config, optimizer: e.target.value as OptimizerType })}
                      className="w-full px-2.5 py-1.5 text-xs font-mono rounded border border-[#D1D5DB] dark:border-[#334155] bg-white dark:bg-[#0F172A] text-[#111827] dark:text-[#F1F5F9]"
                    >
                      <option value="adam">Adam</option>
                      <option value="sgd">SGD</option>
                    </select>
                  </div>
                </>
              )}

              {config.architecture === 'random_forest' && (
                <>
                  <div>
                    <label className="block text-[11px] font-medium text-[#6B7280] dark:text-[#94A3B8] mb-1">
                      Numero alberi
                    </label>
                    <input
                      type="number"
                      min={5}
                      max={35}
                      value={config.numTrees}
                      onChange={(e) => onChangeConfig({ ...config, numTrees: Math.max(5, Math.min(35, Number(e.target.value))) })}
                      className="w-full px-2.5 py-1.5 text-xs font-mono tabular-nums rounded border border-[#D1D5DB] dark:border-[#334155] bg-white dark:bg-[#0F172A] text-[#111827] dark:text-[#F1F5F9]"
                    />
                  </div>
                  <div>
                    <label className="block text-[11px] font-medium text-[#6B7280] dark:text-[#94A3B8] mb-1">
                      Profondità max
                    </label>
                    <input
                      type="number"
                      min={2}
                      max={9}
                      value={config.maxDepth}
                      onChange={(e) => onChangeConfig({ ...config, maxDepth: Math.max(2, Math.min(9, Number(e.target.value))) })}
                      className="w-full px-2.5 py-1.5 text-xs font-mono tabular-nums rounded border border-[#D1D5DB] dark:border-[#334155] bg-white dark:bg-[#0F172A] text-[#111827] dark:text-[#F1F5F9]"
                    />
                  </div>
                </>
              )}

              {config.architecture === 'knn' && (
                <div>
                  <label className="block text-[11px] font-medium text-[#6B7280] dark:text-[#94A3B8] mb-1">
                    Vicini (K)
                  </label>
                  <input
                    type="number"
                    min={1}
                    max={15}
                    value={config.kNeighbors}
                    onChange={(e) => onChangeConfig({ ...config, kNeighbors: Math.max(1, Math.min(15, Number(e.target.value))) })}
                    className="w-full px-2.5 py-1.5 text-xs font-mono tabular-nums rounded border border-[#D1D5DB] dark:border-[#334155] bg-white dark:bg-[#0F172A] text-[#111827] dark:text-[#F1F5F9]"
                  />
                </div>
              )}
            </div>

            {/* Training Progress Bar */}
            {isTraining && (
              <div className="pt-2">
                <div className="flex justify-between text-xs text-[#4B5563] dark:text-[#CBD5E1] mb-1.5 tabular-nums">
                  <span>Addestramento locale in corso...</span>
                  <span className="font-mono">{Math.round(trainProgress * 100)}%</span>
                </div>
                <div className="h-2 w-full bg-[#E5E7EB] dark:bg-[#1E293B] rounded overflow-hidden">
                  <div
                    className="h-full bg-[#0F766E] transition-all duration-150"
                    style={{ width: `${Math.round(trainProgress * 100)}%` }}
                  />
                </div>
              </div>
            )}
          </div>

          {/* Live Epoch Curves */}
          {chartData.length > 0 && (
            <div className="grid grid-cols-1 md:grid-cols-2 gap-5">
              <div className="bg-white dark:bg-[#111822] border border-[#E2E6EC] dark:border-[#1F2937] rounded-lg p-5">
                <h3 className="text-xs font-semibold text-[#111827] dark:text-[#F1F5F9] mb-3">
                  Curva Loss (training vs validazione)
                </h3>
                <div className="h-48 w-full">
                  <ResponsiveContainer width="100%" height="100%">
                    <LineChart data={chartData} margin={{ top: 6, right: 8, left: -16, bottom: 0 }}>
                      <CartesianGrid strokeDasharray="3 3" stroke="rgba(148,163,184,0.18)" vertical={false} />
                      <XAxis dataKey="epoch" tick={{ fontSize: 10, fill: '#64748B' }} axisLine={false} tickLine={false} />
                      <YAxis tick={{ fontSize: 10, fill: '#64748B' }} axisLine={false} tickLine={false} />
                      <Tooltip
                        contentStyle={{ backgroundColor: '#0F172A', border: '1px solid #334155', borderRadius: '6px', fontSize: '11px', color: '#F1F5F9' }}
                      />
                      <Line type="monotone" dataKey="trainLoss" name="Loss train" stroke="#0F766E" strokeWidth={2} dot={false} isAnimationActive={false} />
                      <Line type="monotone" dataKey="valLoss" name="Loss val" stroke="#D97706" strokeWidth={2} dot={false} isAnimationActive={false} />
                    </LineChart>
                  </ResponsiveContainer>
                </div>
              </div>

              <div className="bg-white dark:bg-[#111822] border border-[#E2E6EC] dark:border-[#1F2937] rounded-lg p-5">
                <h3 className="text-xs font-semibold text-[#111827] dark:text-[#F1F5F9] mb-3">
                  {isClassification ? 'Accuratezza' : 'R² Score'} (training vs validazione)
                </h3>
                <div className="h-48 w-full">
                  <ResponsiveContainer width="100%" height="100%">
                    <LineChart data={chartData} margin={{ top: 6, right: 8, left: -16, bottom: 0 }}>
                      <CartesianGrid strokeDasharray="3 3" stroke="rgba(148,163,184,0.18)" vertical={false} />
                      <XAxis dataKey="epoch" tick={{ fontSize: 10, fill: '#64748B' }} axisLine={false} tickLine={false} />
                      <YAxis domain={[0, 1]} tick={{ fontSize: 10, fill: '#64748B' }} axisLine={false} tickLine={false} />
                      <Tooltip
                        contentStyle={{ backgroundColor: '#0F172A', border: '1px solid #334155', borderRadius: '6px', fontSize: '11px', color: '#F1F5F9' }}
                        formatter={(v) => `${(Number(v) * 100).toFixed(1)}%`}
                      />
                      <Line type="monotone" dataKey="trainScore" name="Train" stroke="#1D4ED8" strokeWidth={2} dot={false} isAnimationActive={false} />
                      <Line type="monotone" dataKey="valScore" name="Validazione" stroke="#0F766E" strokeWidth={2} dot={false} isAnimationActive={false} />
                    </LineChart>
                  </ResponsiveContainer>
                </div>
              </div>
            </div>
          )}

          {/* Evaluation Summary of Last Run */}
          {lastRun && !isTraining && (
            <div className="bg-white dark:bg-[#111822] border border-[#E2E6EC] dark:border-[#1F2937] rounded-lg p-5 space-y-5">
              <div className="flex flex-col sm:flex-row sm:items-center sm:justify-between gap-3">
                <div>
                  <div className="flex items-center gap-2">
                    <h3 className="text-sm font-semibold text-[#111827] dark:text-[#F1F5F9]">
                      Esito ultimo addestramento
                    </h3>
                    {lastRun.isBest && (
                      <span className="inline-flex items-center gap-1 text-xs font-semibold text-[#0F766E] dark:text-[#2DD4BF]">
                        <Trophy className="w-3.5 h-3.5" />
                        Nuovo miglior punteggio
                      </span>
                    )}
                  </div>
                  <p className="text-xs text-[#6B7280] dark:text-[#94A3B8] mt-0.5 tabular-nums">
                    Durata: {lastRun.metrics.trainDurationMs} ms
                    <span className="mx-1.5" aria-hidden="true">·</span>
                    Campioni train: {lastRun.metrics.sampleCountTrain}
                    <span className="mx-1.5" aria-hidden="true">·</span>
                    Validazione: {lastRun.metrics.sampleCountVal}
                  </p>
                </div>

                <div className="flex items-center gap-2">
                  <InfoTooltip
                    title="Apri monitoraggio live"
                    description="Passa alla dashboard in tempo reale per osservare accuratezza, latenza e deriva PSI di questo modello."
                    side="top"
                  >
                    <button
                      type="button"
                      onClick={onGoToMonitoring}
                      className="px-3 py-1.5 text-xs font-medium rounded-md border border-[#D1D5DB] dark:border-[#334155] text-[#111827] dark:text-[#F1F5F9] hover:bg-[#F8FAFC] dark:hover:bg-[#1E293B] cursor-pointer whitespace-nowrap"
                    >
                      Monitora live
                    </button>
                  </InfoTooltip>
                  <InfoTooltip
                    title="Esporta stack e codice"
                    description="Genera il pacchetto completo Bun, Vite, WebGPU/WebNN o Python CUDA v13 con i pesi appena addestrati."
                    side="top"
                  >
                    <button
                      type="button"
                      onClick={onGoToExport}
                      className="px-3 py-1.5 text-xs font-medium rounded-md bg-[#0F766E] text-white hover:bg-[#0D625B] cursor-pointer whitespace-nowrap"
                    >
                      Esporta codice
                    </button>
                  </InfoTooltip>
                </div>
              </div>

              <div className="grid grid-cols-2 sm:grid-cols-4 gap-4 py-3 border-y border-[#E2E6EC] dark:border-[#1F2937] text-xs tabular-nums">
                <div>
                  <div className="text-[#6B7280] dark:text-[#94A3B8]">{lastRun.metrics.primaryLabel}</div>
                  <div className="mt-0.5 text-lg font-semibold font-mono text-[#0F766E] dark:text-[#2DD4BF]">
                    {(lastRun.metrics.primaryScore * 100).toFixed(2)}%
                  </div>
                </div>
                {lastRun.config.taskType === 'classification' ? (
                  <>
                    <div>
                      <div className="text-[#6B7280] dark:text-[#94A3B8]">F1 Macro</div>
                      <div className="mt-0.5 text-lg font-semibold font-mono text-[#111827] dark:text-[#F1F5F9]">
                        {((lastRun.metrics.f1 ?? 0) * 100).toFixed(1)}%
                      </div>
                    </div>
                    <div>
                      <div className="text-[#6B7280] dark:text-[#94A3B8]">Precisione / Recall</div>
                      <div className="mt-0.5 text-sm font-semibold font-mono text-[#111827] dark:text-[#F1F5F9]">
                        {((lastRun.metrics.precision ?? 0) * 100).toFixed(1)}% / {((lastRun.metrics.recall ?? 0) * 100).toFixed(1)}%
                      </div>
                    </div>
                  </>
                ) : (
                  <>
                    <div>
                      <div className="text-[#6B7280] dark:text-[#94A3B8]">RMSE</div>
                      <div className="mt-0.5 text-lg font-semibold font-mono text-[#111827] dark:text-[#F1F5F9]">
                        {(lastRun.metrics.rmse ?? 0).toLocaleString('it-IT', { maximumFractionDigits: 1 })}
                      </div>
                    </div>
                    <div>
                      <div className="text-[#6B7280] dark:text-[#94A3B8]">MAE</div>
                      <div className="mt-0.5 text-lg font-semibold font-mono text-[#111827] dark:text-[#F1F5F9]">
                        {(lastRun.metrics.mae ?? 0).toLocaleString('it-IT', { maximumFractionDigits: 1 })}
                      </div>
                    </div>
                  </>
                )}
                <div>
                  <div className="text-[#6B7280] dark:text-[#94A3B8]">Latenza media</div>
                  <div className="mt-0.5 text-lg font-semibold font-mono text-[#111827] dark:text-[#F1F5F9]">
                    {lastRun.metrics.avgLatencyMs.toFixed(2)} ms
                  </div>
                </div>
              </div>

              <div className="grid grid-cols-1 md:grid-cols-2 gap-5">
                {/* Feature Importance */}
                <div>
                  <h4 className="text-xs font-medium text-[#4B5563] dark:text-[#CBD5E1] mb-2">
                    Importanza feature
                  </h4>
                  <div className="h-48 w-full">
                    <ResponsiveContainer width="100%" height="100%">
                      <BarChart
                        data={lastRun.metrics.featureImportances.slice(0, 7)}
                        layout="vertical"
                        margin={{ top: 2, right: 16, left: 10, bottom: 2 }}
                      >
                        <CartesianGrid strokeDasharray="3 3" stroke="rgba(148,163,184,0.16)" horizontal={false} />
                        <XAxis type="number" tick={{ fontSize: 10, fill: '#64748B' }} axisLine={false} tickLine={false} />
                        <YAxis type="category" dataKey="feature" width={108} tick={{ fontSize: 10, fill: '#64748B' }} axisLine={false} tickLine={false} />
                        <Tooltip
                          contentStyle={{ backgroundColor: '#0F172A', border: '1px solid #334155', borderRadius: '6px', fontSize: '11px', color: '#F1F5F9' }}
                          formatter={(v) => `${(Number(v) * 100).toFixed(1)}%`}
                        />
                        <Bar dataKey="importance" name="Peso relativo" fill="#0F766E" radius={[0, 3, 3, 0]} />
                      </BarChart>
                    </ResponsiveContainer>
                  </div>
                </div>

                {/* Confusion Matrix or Residuals Scatter */}
                {lastRun.metrics.confusionMatrix ? (
                  <div>
                    <h4 className="text-xs font-medium text-[#4B5563] dark:text-[#CBD5E1] mb-2">
                      Matrice di confusione (reale × predetto)
                    </h4>
                    <div className="overflow-x-auto">
                      <table className="w-full text-xs border-collapse border border-[#E2E6EC] dark:border-[#1F2937]">
                        <thead>
                          <tr className="bg-[#F8FAFC] dark:bg-[#0D131C]">
                            <th className="p-2 border border-[#E2E6EC] dark:border-[#1F2937] text-left text-[#6B7280] dark:text-[#94A3B8]">
                              Reale \ Pred.
                            </th>
                            {lastRun.metrics.confusionMatrix.labels.map((l) => (
                              <th key={l} className="p-2 border border-[#E2E6EC] dark:border-[#1F2937] text-center font-mono text-[#111827] dark:text-[#F1F5F9]">
                                {l}
                              </th>
                            ))}
                          </tr>
                        </thead>
                        <tbody>
                          {lastRun.metrics.confusionMatrix.matrix.map((row, ri) => (
                            <tr key={ri}>
                              <th className="p-2 border border-[#E2E6EC] dark:border-[#1F2937] text-left font-mono bg-[#F8FAFC] dark:bg-[#0D131C] text-[#111827] dark:text-[#F1F5F9]">
                                {lastRun.metrics.confusionMatrix!.labels[ri]}
                              </th>
                              {row.map((val, ci) => (
                                <td
                                  key={ci}
                                  className={`p-3 border border-[#E2E6EC] dark:border-[#1F2937] text-center font-mono tabular-nums font-semibold ${
                                    ri === ci
                                      ? 'bg-[#0F766E]/15 text-[#0F766E] dark:text-[#2DD4BF]'
                                      : val > 0
                                        ? 'bg-amber-50 dark:bg-amber-950/30 text-amber-800 dark:text-amber-300'
                                        : 'text-[#9CA3AF]'
                                  }`}
                                >
                                  {val}
                                </td>
                              ))}
                            </tr>
                          ))}
                        </tbody>
                      </table>
                    </div>
                  </div>
                ) : (
                  <div>
                    <h4 className="text-xs font-medium text-[#4B5563] dark:text-[#CBD5E1] mb-2">
                      Valori reali vs previsti
                    </h4>
                    <div className="h-48 w-full">
                      <ResponsiveContainer width="100%" height="100%">
                        <ScatterChart margin={{ top: 6, right: 12, left: -12, bottom: 0 }}>
                          <CartesianGrid strokeDasharray="3 3" stroke="rgba(148,163,184,0.16)" />
                          <XAxis type="number" dataKey="actual" name="Reale" tick={{ fontSize: 10, fill: '#64748B' }} />
                          <YAxis type="number" dataKey="predicted" name="Previsto" tick={{ fontSize: 10, fill: '#64748B' }} />
                          <Tooltip
                            cursor={{ strokeDasharray: '3 3' }}
                            contentStyle={{ backgroundColor: '#0F172A', border: '1px solid #334155', borderRadius: '6px', fontSize: '11px', color: '#F1F5F9' }}
                          />
                          <Scatter data={lastRun.metrics.residuals || []} fill="#0F766E" />
                        </ScatterChart>
                      </ResponsiveContainer>
                    </div>
                  </div>
                )}
              </div>
            </div>
          )}
        </div>
      </div>
    </div>
  );
}
