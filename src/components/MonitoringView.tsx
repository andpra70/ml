import { useMemo } from 'react';
import {
  ResponsiveContainer,
  LineChart,
  Line,
  AreaChart,
  Area,
  XAxis,
  YAxis,
  CartesianGrid,
  Tooltip,
  ReferenceLine,
} from 'recharts';
import { Play, Pause, RotateCcw, ArrowUpRight, AlertTriangle } from 'lucide-react';
import type {
  FeatureDriftReport,
  HardwareCapabilities,
  LogEntry,
  MonitoringPoint,
  TrainedModelArtifact,
} from '../types/ml';
import { InfoTooltip } from './InfoTooltip';

interface MonitoringViewProps {
  bestModel: TrainedModelArtifact | null;
  activeModel: TrainedModelArtifact | null;
  allRuns: TrainedModelArtifact[];
  monitoringData: MonitoringPoint[];
  featureDrifts: FeatureDriftReport[];
  isStreaming: boolean;
  driftIntensity: number;
  hardware: HardwareCapabilities | null;
  recentLogs: LogEntry[];
  onToggleStream: () => void;
  onDriftIntensityChange: (val: number) => void;
  onResetMonitoring: () => void;
  onNavigateBuilder: () => void;
  onNavigateRegistry: () => void;
  onSelectModel: (modelId: string) => void;
}

export function MonitoringView({
  bestModel,
  activeModel,
  allRuns,
  monitoringData,
  featureDrifts,
  isStreaming,
  driftIntensity,
  hardware,
  recentLogs,
  onToggleStream,
  onDriftIntensityChange,
  onResetMonitoring,
  onNavigateBuilder,
  onNavigateRegistry,
  onSelectModel,
}: MonitoringViewProps) {
  const latest = monitoringData[monitoringData.length - 1] ?? null;
  const baselineBestPct = bestModel ? Math.round(bestModel.metrics.primaryScore * 1000) / 10 : 0;

  const isClassification = (activeModel?.config.taskType ?? bestModel?.config.taskType ?? 'classification') === 'classification';
  const metricLabel = isClassification ? 'Accuratezza' : 'R² Normalizzato';

  const currentDriftStatus = useMemo(() => {
    const psi = latest?.driftPsi ?? 0;
    if (psi >= 0.25) return { label: 'Critico', cls: 'text-red-700 dark:text-red-400' };
    if (psi >= 0.1) return { label: 'Attenzione', cls: 'text-amber-700 dark:text-amber-400' };
    return { label: 'Normale', cls: 'text-emerald-700 dark:text-emerald-400' };
  }, [latest]);

  const topModels = useMemo(() => {
    return [...allRuns].sort((a, b) => b.metrics.primaryScore - a.metrics.primaryScore).slice(0, 5);
  }, [allRuns]);

  if (!activeModel) {
    return (
      <div className="bg-white dark:bg-[#111822] border border-[#E2E6EC] dark:border-[#1F2937] rounded-lg p-12 text-center max-w-2xl mx-auto mt-10">
        <h2 className="text-xl font-semibold text-[#111827] dark:text-[#F1F5F9]">
          Nessun modello addestrato per il monitoraggio
        </h2>
        <p className="mt-2 text-sm text-[#4B5563] dark:text-[#94A3B8]">
          Carica o seleziona un dataset e avvia il primo addestramento per tracciare accuratezza, latenza di inferenza e deriva dei dati in tempo reale.
        </p>
        <button
          type="button"
          onClick={onNavigateBuilder}
          className="mt-6 px-5 py-2.5 text-sm font-medium text-white bg-[#0F766E] hover:bg-[#0D625B] dark:bg-[#0D9488] dark:hover:bg-[#0F766E] rounded-md transition-colors cursor-pointer"
        >
          Apri costruttore modelli
        </button>
      </div>
    );
  }

  return (
    <div className="space-y-6">
      {/* Control Strip */}
      <div className="flex flex-col lg:flex-row lg:items-center lg:justify-between gap-4 pb-5 border-b border-[#E2E6EC] dark:border-[#1F2937]">
        <div>
          <div className="flex items-center gap-2.5 flex-wrap">
            <h1 className="text-xl font-semibold text-[#111827] dark:text-[#F1F5F9] tracking-tight">
              Monitoraggio prestazioni in tempo reale
            </h1>
            {isStreaming && (
              <span className="inline-flex items-center gap-1.5 text-xs font-medium text-emerald-700 dark:text-emerald-400">
                <span className="w-2 h-2 rounded-full bg-emerald-600 dark:bg-emerald-400" aria-hidden="true" />
                Flusso attivo
              </span>
            )}
          </div>
          <p className="mt-1 text-xs text-[#6B7280] dark:text-[#94A3B8] tabular-nums">
            Modello attivo: {activeModel.name}
            <span className="mx-2" aria-hidden="true">·</span>
            Target: {activeModel.config.targetColumn}
            <span className="mx-2" aria-hidden="true">·</span>
            Backend: {hardware?.webgpu && activeModel.config.accelerator === 'webgpu' ? 'WebGPU' : activeModel.config.accelerator.toUpperCase()}
          </p>
        </div>

        <div className="flex flex-wrap items-center gap-4">
          <InfoTooltip
            title="Simulatore deriva dati (Covariate Drift)"
            description="Aumenta gradualmente lo scostamento delle feature numeriche in ingresso rispetto alla distribuzione del training set per osservare l’impatto su accuratezza, latenza e PSI."
            side="bottom"
          >
            <div className="flex items-center gap-3 min-w-[220px]">
              <label htmlFor="drift-slider" className="text-xs font-medium text-[#4B5563] dark:text-[#CBD5E1] whitespace-nowrap shrink-0">
                Deriva in ingresso
              </label>
              <input
                id="drift-slider"
                type="range"
                min={0}
                max={100}
                value={Math.round(driftIntensity * 100)}
                onChange={(e) => onDriftIntensityChange(Number(e.target.value) / 100)}
                className="w-24 accent-[#0F766E] cursor-pointer"
              />
              <span className="text-xs font-mono tabular-nums text-[#111827] dark:text-[#F1F5F9] w-9 text-right">
                {Math.round(driftIntensity * 100)}%
              </span>
            </div>
          </InfoTooltip>

          <div className="flex items-center gap-2 shrink-0">
            <InfoTooltip
              title={isStreaming ? 'Metti in pausa il monitoraggio' : 'Avvia monitoraggio live'}
              description={
                isStreaming
                  ? 'Sospende temporaneamente la generazione dei nuovi batch di valutazione.'
                  : 'Riprende il campionamento periodico ogni 1,8 secondi sui pesi reali del modello attivo.'
              }
              side="bottom"
            >
              <button
                type="button"
                onClick={onToggleStream}
                className={`inline-flex items-center gap-2 px-4 py-2 text-xs font-medium rounded-md transition-colors whitespace-nowrap shrink-0 cursor-pointer ${
                  isStreaming
                    ? 'bg-white dark:bg-[#1E293B] border border-[#CBD5E1] dark:border-[#334155] text-[#111827] dark:text-[#F1F5F9] hover:bg-[#F1F5F9] dark:hover:bg-[#334155]'
                    : 'bg-[#0F766E] hover:bg-[#0D625B] dark:bg-[#0D9488] dark:hover:bg-[#0F766E] text-white'
                }`}
              >
                {isStreaming ? <Pause className="w-3.5 h-3.5" /> : <Play className="w-3.5 h-3.5" />}
                {isStreaming ? 'Pausa flusso' : 'Avvia flusso'}
              </button>
            </InfoTooltip>
            <InfoTooltip
              title="Azzera serie temporali"
              description="Svuota i punti accumulati nei grafici live e nella tabella PSI senza eliminare i modelli salvati."
              side="bottom"
            >
              <button
                type="button"
                onClick={onResetMonitoring}
                className="inline-flex items-center gap-1.5 px-3 py-2 text-xs font-medium rounded-md border border-[#E2E6EC] dark:border-[#1F2937] bg-white dark:bg-[#111822] text-[#4B5563] dark:text-[#CBD5E1] hover:bg-[#F8FAFC] dark:hover:bg-[#1E293B] transition-colors whitespace-nowrap shrink-0 cursor-pointer"
              >
                <RotateCcw className="w-3.5 h-3.5" />
                Azzera
              </button>
            </InfoTooltip>
          </div>
        </div>
      </div>

      {/* KPI Strip — Flat single-level hairline cells */}
      <div className="grid grid-cols-1 sm:grid-cols-2 xl:grid-cols-4 bg-white dark:bg-[#111822] border border-[#E2E6EC] dark:border-[#1F2937] rounded-lg divide-y sm:divide-y-0 sm:divide-x divide-[#E2E6EC] dark:divide-[#1F2937]">
        <div className="p-5">
          <div className="text-xs font-medium text-[#6B7280] dark:text-[#94A3B8]">
            {metricLabel} live
          </div>
          <div className="mt-2 flex items-baseline gap-2">
            <span className="text-2xl font-semibold font-mono tabular-nums text-[#111827] dark:text-[#F1F5F9]">
              {latest ? `${latest.accuracy.toFixed(1)}%` : `${(activeModel.metrics.primaryScore * 100).toFixed(1)}%`}
            </span>
            {latest && (
              <span
                className={`text-xs font-mono tabular-nums ${
                  latest.accuracy >= baselineBestPct - 4
                    ? 'text-emerald-700 dark:text-emerald-400'
                    : latest.accuracy >= baselineBestPct - 12
                      ? 'text-amber-700 dark:text-amber-400'
                      : 'text-red-700 dark:text-red-400'
                }`}
              >
                {latest.accuracy - baselineBestPct >= 0 ? '+' : ''}
                {(latest.accuracy - baselineBestPct).toFixed(1)} pp
              </span>
            )}
          </div>
          <div className="mt-1.5 text-xs text-[#6B7280] dark:text-[#94A3B8] tabular-nums">
            Tasso errore batch: {latest ? `${latest.errorRate.toFixed(1)}%` : '—'}
          </div>
        </div>

        <div className="p-5">
          <div className="text-xs font-medium text-[#6B7280] dark:text-[#94A3B8]">
            Latenza inferenza
          </div>
          <div className="mt-2 flex items-baseline gap-2">
            <span className="text-2xl font-semibold font-mono tabular-nums text-[#111827] dark:text-[#F1F5F9]">
              {latest ? `${latest.latencyMs.toFixed(2)} ms` : `${activeModel.metrics.avgLatencyMs.toFixed(2)} ms`}
            </span>
          </div>
          <div className="mt-1.5 text-xs text-[#6B7280] dark:text-[#94A3B8] tabular-nums">
            p95: {latest ? `${latest.p95LatencyMs.toFixed(2)} ms` : `${activeModel.metrics.p95LatencyMs.toFixed(2)} ms`}
            <span className="mx-1.5" aria-hidden="true">·</span>
            {activeModel.metrics.throughputPerSec.toLocaleString('it-IT')} pred/s
          </div>
        </div>

        <div className="p-5">
          <div className="text-xs font-medium text-[#6B7280] dark:text-[#94A3B8]">
            Deriva dati (PSI medio)
          </div>
          <div className="mt-2 flex items-baseline gap-2.5">
            <span className="text-2xl font-semibold font-mono tabular-nums text-[#111827] dark:text-[#F1F5F9]">
              {latest ? latest.driftPsi.toFixed(3) : '0.000'}
            </span>
            <span className={`text-xs font-medium ${currentDriftStatus.cls}`}>
              {currentDriftStatus.label}
            </span>
          </div>
          <div className="mt-1.5 text-xs text-[#6B7280] dark:text-[#94A3B8] tabular-nums">
            Soglia attenzione 0.10 · critica 0.25
          </div>
        </div>

        <div className="p-5">
          <div className="text-xs font-medium text-[#6B7280] dark:text-[#94A3B8]">
            Miglior punteggio salvato
          </div>
          <div className="mt-2 flex items-baseline gap-2">
            <span className="text-2xl font-semibold font-mono tabular-nums text-[#0F766E] dark:text-[#2DD4BF]">
              {bestModel ? `${(bestModel.metrics.primaryScore * 100).toFixed(1)}%` : '—'}
            </span>
          </div>
          <div className="mt-1.5 text-xs text-[#6B7280] dark:text-[#94A3B8] truncate" title={bestModel?.name}>
            {bestModel ? bestModel.name : 'In attesa di addestramento'}
          </div>
        </div>
      </div>

      {/* Real-time drift warning banner when PSI >= 0.25 */}
      {latest && latest.driftPsi >= 0.25 && (
        <div className="flex flex-col sm:flex-row sm:items-center sm:justify-between gap-3 px-4 py-3 rounded-lg bg-amber-50 dark:bg-amber-950/30 border border-amber-200 dark:border-amber-800/60 text-amber-900 dark:text-amber-200 text-xs">
          <div className="flex items-center gap-2.5">
            <AlertTriangle className="w-4 h-4 shrink-0 text-amber-700 dark:text-amber-400" />
            <span>
              Deriva significativa rilevata (PSI <span className="font-mono font-medium tabular-nums">{latest.driftPsi.toFixed(3)}</span>). La distribuzione in ingresso si sta scostando dal training baseline: si consiglia il riaddestramento sul dataset aggiornato.
            </span>
          </div>
          <button
            type="button"
            onClick={onNavigateBuilder}
            className="text-xs font-semibold underline underline-offset-2 whitespace-nowrap shrink-0 cursor-pointer"
          >
            Riaddestra modello
          </button>
        </div>
      )}

      {/* Primary Charts Grid */}
      <div className="grid grid-cols-1 xl:grid-cols-2 gap-6">
        <section className="bg-white dark:bg-[#111822] border border-[#E2E6EC] dark:border-[#1F2937] rounded-lg p-5">
          <div className="flex items-baseline justify-between gap-4 mb-4">
            <div>
              <h2 className="text-sm font-semibold text-[#111827] dark:text-[#F1F5F9]">
                Andamento {metricLabel.toLowerCase()}
              </h2>
              <p className="text-xs text-[#6B7280] dark:text-[#94A3B8]">
                Valutazione continua sui batch in ingresso vs soglia miglior modello
              </p>
            </div>
            <span className="text-xs font-mono tabular-nums text-[#6B7280] dark:text-[#94A3B8] whitespace-nowrap">
              Baseline: {baselineBestPct.toFixed(1)}%
            </span>
          </div>
          <div className="h-[260px] w-full">
            <ResponsiveContainer width="100%" height="100%">
              <AreaChart data={monitoringData} margin={{ top: 8, right: 12, left: -12, bottom: 0 }}>
                <defs>
                  <linearGradient id="accFill" x1="0" y1="0" x2="0" y2="1">
                    <stop offset="5%" stopColor="#0F766E" stopOpacity={0.18} />
                    <stop offset="95%" stopColor="#0F766E" stopOpacity={0} />
                  </linearGradient>
                </defs>
                <CartesianGrid strokeDasharray="3 3" stroke="rgba(148,163,184,0.18)" vertical={false} />
                <XAxis dataKey="time" tick={{ fontSize: 11, fill: '#64748B' }} axisLine={false} tickLine={false} minTickGap={24} />
                <YAxis domain={[0, 100]} tick={{ fontSize: 11, fill: '#64748B' }} axisLine={false} tickLine={false} unit="%" />
                <Tooltip
                  contentStyle={{
                    backgroundColor: '#0F172A',
                    border: '1px solid #334155',
                    borderRadius: '6px',
                    fontSize: '12px',
                    color: '#F1F5F9',
                  }}
                  formatter={(v) => [`${Number(v).toFixed(1)}%`, metricLabel]}
                />
                {bestModel && (
                  <ReferenceLine
                    y={baselineBestPct}
                    stroke="#0F766E"
                    strokeDasharray="4 4"
                    strokeOpacity={0.6}
                  />
                )}
                <Area
                  type="monotone"
                  dataKey="accuracy"
                  stroke="#0F766E"
                  strokeWidth={2}
                  fill="url(#accFill)"
                  isAnimationActive={false}
                />
              </AreaChart>
            </ResponsiveContainer>
          </div>
        </section>

        <section className="bg-white dark:bg-[#111822] border border-[#E2E6EC] dark:border-[#1F2937] rounded-lg p-5">
          <div className="flex items-baseline justify-between gap-4 mb-4">
            <div>
              <h2 className="text-sm font-semibold text-[#111827] dark:text-[#F1F5F9]">
                Latenza e deriva dati (PSI)
              </h2>
              <p className="text-xs text-[#6B7280] dark:text-[#94A3B8]">
                Latenza media e p95 (ms) affiancata all’indice di stabilità popolazione
              </p>
            </div>
            <div className="flex items-center gap-3 text-xs text-[#6B7280] dark:text-[#94A3B8] whitespace-nowrap">
              <span className="inline-flex items-center gap-1.5">
                <span className="w-2.5 h-0.5 bg-[#1D4ED8]" aria-hidden="true" />
                Latenza
              </span>
              <span className="inline-flex items-center gap-1.5">
                <span className="w-2.5 h-0.5 bg-[#D97706]" aria-hidden="true" />
                PSI
              </span>
            </div>
          </div>
          <div className="h-[260px] w-full">
            <ResponsiveContainer width="100%" height="100%">
              <LineChart data={monitoringData} margin={{ top: 8, right: 8, left: -12, bottom: 0 }}>
                <CartesianGrid strokeDasharray="3 3" stroke="rgba(148,163,184,0.18)" vertical={false} />
                <XAxis dataKey="time" tick={{ fontSize: 11, fill: '#64748B' }} axisLine={false} tickLine={false} minTickGap={24} />
                <YAxis yAxisId="lat" tick={{ fontSize: 11, fill: '#64748B' }} axisLine={false} tickLine={false} unit="ms" />
                <YAxis yAxisId="psi" orientation="right" domain={[0, 'auto']} tick={{ fontSize: 11, fill: '#D97706' }} axisLine={false} tickLine={false} />
                <Tooltip
                  contentStyle={{
                    backgroundColor: '#0F172A',
                    border: '1px solid #334155',
                    borderRadius: '6px',
                    fontSize: '12px',
                    color: '#F1F5F9',
                  }}
                />
                <Line
                  yAxisId="lat"
                  type="monotone"
                  dataKey="latencyMs"
                  name="Latenza media (ms)"
                  stroke="#1D4ED8"
                  strokeWidth={2}
                  dot={false}
                  isAnimationActive={false}
                />
                <Line
                  yAxisId="lat"
                  type="monotone"
                  dataKey="p95LatencyMs"
                  name="Latenza p95 (ms)"
                  stroke="#60A5FA"
                  strokeWidth={1.5}
                  strokeDasharray="4 3"
                  dot={false}
                  isAnimationActive={false}
                />
                <Line
                  yAxisId="psi"
                  type="monotone"
                  dataKey="driftPsi"
                  name="Deriva PSI"
                  stroke="#D97706"
                  strokeWidth={2}
                  dot={false}
                  isAnimationActive={false}
                />
              </LineChart>
            </ResponsiveContainer>
          </div>
        </section>
      </div>

      {/* Drift Analysis + Best Score Leaderboard */}
      <div className="grid grid-cols-1 xl:grid-cols-3 gap-6">
        <section className="xl:col-span-2 bg-white dark:bg-[#111822] border border-[#E2E6EC] dark:border-[#1F2937] rounded-lg overflow-hidden">
          <div className="px-5 py-4 border-b border-[#E2E6EC] dark:border-[#1F2937] flex items-center justify-between gap-4">
            <div>
              <h2 className="text-sm font-semibold text-[#111827] dark:text-[#F1F5F9]">
                Analisi deriva per feature
              </h2>
              <p className="text-xs text-[#6B7280] dark:text-[#94A3B8]">
                Confronto statistico (PSI e scostamento in deviazioni standard) rispetto al training set
              </p>
            </div>
          </div>
          <div className="overflow-x-auto">
            <table className="w-full text-left border-collapse">
              <thead>
                <tr className="border-b border-[#E2E6EC] dark:border-[#1F2937] bg-[#F8FAFC] dark:bg-[#0D131C] text-xs font-medium text-[#6B7280] dark:text-[#94A3B8]">
                  <th className="py-2.5 px-5">Feature</th>
                  <th className="py-2.5 px-4 text-right">Media base</th>
                  <th className="py-2.5 px-4 text-right">Media live</th>
                  <th className="py-2.5 px-4 text-right">Shift (σ)</th>
                  <th className="py-2.5 px-4 text-right">PSI</th>
                  <th className="py-2.5 px-5 text-right">Stato</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-[#E2E6EC] dark:divide-[#1F2937] text-xs">
                {featureDrifts.length === 0 ? (
                  <tr>
                    <td colSpan={6} className="py-8 px-5 text-center text-[#6B7280] dark:text-[#94A3B8]">
                      Avvia il flusso live per calcolare la deriva per ciascuna feature.
                    </td>
                  </tr>
                ) : (
                  featureDrifts.map((row) => (
                    <tr key={row.feature} className="hover:bg-[#F8FAFC] dark:hover:bg-[#161F2C] transition-colors">
                      <td className="py-2.5 px-5 font-medium text-[#111827] dark:text-[#F1F5F9] font-mono">
                        {row.feature}
                      </td>
                      <td className="py-2.5 px-4 text-right font-mono tabular-nums text-[#4B5563] dark:text-[#CBD5E1]">
                        {row.baselineMean.toFixed(2)}
                      </td>
                      <td className="py-2.5 px-4 text-right font-mono tabular-nums text-[#111827] dark:text-[#F1F5F9]">
                        {row.liveMean.toFixed(2)}
                      </td>
                      <td className="py-2.5 px-4 text-right font-mono tabular-nums text-[#4B5563] dark:text-[#CBD5E1]">
                        {row.meanShiftSigma.toFixed(2)}σ
                      </td>
                      <td className="py-2.5 px-4 text-right font-mono tabular-nums font-medium text-[#111827] dark:text-[#F1F5F9]">
                        {row.psi.toFixed(3)}
                      </td>
                      <td className="py-2.5 px-5 text-right font-medium">
                        <span
                          className={
                            row.status === 'critico'
                              ? 'text-red-700 dark:text-red-400'
                              : row.status === 'attenzione'
                                ? 'text-amber-700 dark:text-amber-400'
                                : 'text-emerald-700 dark:text-emerald-400'
                          }
                        >
                          {row.status === 'critico' ? 'Critico' : row.status === 'attenzione' ? 'Attenzione' : 'Normale'}
                        </span>
                      </td>
                    </tr>
                  ))
                )}
              </tbody>
            </table>
          </div>
        </section>

        <section className="bg-white dark:bg-[#111822] border border-[#E2E6EC] dark:border-[#1F2937] rounded-lg flex flex-col">
          <div className="px-5 py-4 border-b border-[#E2E6EC] dark:border-[#1F2937] flex items-center justify-between gap-2">
            <h2 className="text-sm font-semibold text-[#111827] dark:text-[#F1F5F9]">
              Classifica modelli migliori
            </h2>
            <button
              type="button"
              onClick={onNavigateRegistry}
              className="inline-flex items-center gap-1 text-xs font-medium text-[#0F766E] dark:text-[#2DD4BF] hover:underline whitespace-nowrap shrink-0 cursor-pointer"
            >
              Vedi registro
              <ArrowUpRight className="w-3.5 h-3.5" />
            </button>
          </div>
          <div className="divide-y divide-[#E2E6EC] dark:divide-[#1F2937] flex-1">
            {topModels.map((run, idx) => {
              const isSelected = run.id === activeModel.id;
              return (
                <button
                  key={run.id}
                  type="button"
                  onClick={() => onSelectModel(run.id)}
                  className={`w-full text-left px-5 py-3 flex items-center justify-between gap-3 transition-colors cursor-pointer ${
                    isSelected
                      ? 'bg-[#F0FDFA] dark:bg-[#0F766E]/15'
                      : 'hover:bg-[#F8FAFC] dark:hover:bg-[#161F2C]'
                  }`}
                >
                  <div className="min-w-0">
                    <div className="flex items-center gap-2 text-xs font-medium text-[#111827] dark:text-[#F1F5F9] truncate">
                      <span className="font-mono text-[#6B7280] dark:text-[#94A3B8] tabular-nums">
                        {idx + 1}.
                      </span>
                      <span className="truncate">{run.name}</span>
                    </div>
                    <div className="mt-0.5 text-[11px] text-[#6B7280] dark:text-[#94A3B8] tabular-nums">
                      {run.metrics.avgLatencyMs.toFixed(2)} ms
                      <span className="mx-1.5" aria-hidden="true">·</span>
                      {run.config.accelerator.toUpperCase()}
                      {run.isBest && (
                        <>
                          <span className="mx-1.5" aria-hidden="true">·</span>
                          <span className="text-[#0F766E] dark:text-[#2DD4BF] font-medium">Migliore</span>
                        </>
                      )}
                    </div>
                  </div>
                  <div className="text-sm font-semibold font-mono tabular-nums text-[#111827] dark:text-[#F1F5F9] shrink-0">
                    {(run.metrics.primaryScore * 100).toFixed(1)}%
                  </div>
                </button>
              );
            })}
          </div>
        </section>
      </div>

      {/* Recent Logs */}
      <section className="bg-white dark:bg-[#111822] border border-[#E2E6EC] dark:border-[#1F2937] rounded-lg overflow-hidden">
        <div className="px-5 py-3.5 border-b border-[#E2E6EC] dark:border-[#1F2937] flex items-center justify-between gap-4">
          <h2 className="text-sm font-semibold text-[#111827] dark:text-[#F1F5F9]">
            Eventi e log recenti
          </h2>
          <button
            type="button"
            onClick={onNavigateRegistry}
            className="text-xs font-medium text-[#0F766E] dark:text-[#2DD4BF] hover:underline cursor-pointer whitespace-nowrap"
          >
            Apri log completi
          </button>
        </div>
        <div className="divide-y divide-[#E2E6EC] dark:divide-[#1F2937] max-h-56 overflow-y-auto">
          {recentLogs.slice(0, 8).map((log) => (
            <div key={log.id} className="px-5 py-2.5 flex items-start gap-4 text-xs">
              <span className="font-mono tabular-nums text-[#6B7280] dark:text-[#94A3B8] shrink-0 w-16">
                {log.timestamp}
              </span>
              <span
                className={`font-medium shrink-0 w-16 ${
                  log.level === 'error'
                    ? 'text-red-700 dark:text-red-400'
                    : log.level === 'warning'
                      ? 'text-amber-700 dark:text-amber-400'
                      : log.level === 'success'
                        ? 'text-emerald-700 dark:text-emerald-400'
                        : 'text-[#4B5563] dark:text-[#94A3B8]'
                }`}
              >
                {log.level === 'error' ? 'Errore' : log.level === 'warning' ? 'Avviso' : log.level === 'success' ? 'Successo' : 'Info'}
              </span>
              <span className="text-[#111827] dark:text-[#E2E8F0] flex-1 min-w-0">
                {log.message}
              </span>
              <span className="text-[#6B7280] dark:text-[#94A3B8] shrink-0 hidden sm:inline">
                {log.category}
              </span>
            </div>
          ))}
        </div>
      </section>
    </div>
  );
}
