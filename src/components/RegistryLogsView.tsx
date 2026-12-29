import { useEffect, useMemo, useState } from 'react';
import { Download, Trash2, Search, Trophy, Play } from 'lucide-react';
import type { DataRow, Dataset, LogEntry, LogLevel, TrainedModelArtifact } from '../types/ml';
import { inferColumnType, triggerFileDownload } from '../lib/datasetUtils';
import { predictSingleRow } from '../lib/mlEngine';
import { InfoTooltip } from './InfoTooltip';

interface RegistryLogsViewProps {
  runs: TrainedModelArtifact[];
  activeModelId: string | null;
  datasets: Dataset[];
  logs: LogEntry[];
  onSelectModel: (id: string) => void;
  onDeleteRun: (id: string) => void;
  onClearLogs: () => void;
  onLogPrediction: (msg: string) => void;
}

export function RegistryLogsView({
  runs,
  activeModelId,
  datasets,
  logs,
  onSelectModel,
  onDeleteRun,
  onClearLogs,
  onLogPrediction,
}: RegistryLogsViewProps) {
  const [logLevel, setLogLevel] = useState<'tutti' | LogLevel>('tutti');
  const [logSearch, setLogSearch] = useState('');
  const [sandboxInput, setSandboxInput] = useState<DataRow>({});
  const [predictionResult, setPredictionResult] = useState<{
    label: string;
    confidence?: number;
    probabilities?: { label: string; prob: number }[];
    latencyMs: number;
  } | null>(null);

  const selectedModel = useMemo(
    () => runs.find((r) => r.id === activeModelId) ?? runs[0] ?? null,
    [runs, activeModelId],
  );

  const matchingDataset = useMemo(
    () => datasets.find((d) => d.id === selectedModel?.datasetId) ?? datasets[0] ?? null,
    [datasets, selectedModel],
  );

  useEffect(() => {
    if (!selectedModel || !matchingDataset) return;
    const sample = matchingDataset.rows.find((r) =>
      selectedModel.config.featureColumns.every((c) => r[c] !== null && r[c] !== undefined),
    ) ?? matchingDataset.rows[0];
    if (sample) {
      const init: DataRow = {};
      selectedModel.config.featureColumns.forEach((c) => {
        init[c] = sample[c] ?? '';
      });
      setSandboxInput(init);
      setPredictionResult(null);
    }
  }, [selectedModel?.id, matchingDataset?.id]);

  const filteredLogs = useMemo(() => {
    const q = logSearch.trim().toLowerCase();
    return logs.filter((l) => {
      if (logLevel !== 'tutti' && l.level !== logLevel) return false;
      if (!q) return true;
      return (
        l.message.toLowerCase().includes(q) ||
        l.category.toLowerCase().includes(q) ||
        (l.details?.toLowerCase().includes(q) ?? false)
      );
    });
  }, [logs, logLevel, logSearch]);

  const handleRunSandbox = () => {
    if (!selectedModel) return;
    const result = predictSingleRow(selectedModel, sandboxInput);
    setPredictionResult(result);
    onLogPrediction(
      `Inferenza sandbox su ${selectedModel.name}: risultato "${result.label}" (${result.latencyMs.toFixed(2)} ms)`,
    );
  };

  const handleExportWeights = (run: TrainedModelArtifact) => {
    triggerFileDownload(
      JSON.stringify(run, null, 2),
      `${run.id}_checkpoint.json`,
      'application/json;charset=utf-8',
    );
  };

  const handleExportLogs = () => {
    const csvHeader = 'timestamp,level,category,message';
    const csvRows = filteredLogs.map(
      (l) => `"${l.timestamp}","${l.level}","${l.category}","${l.message.replace(/"/g, '""')}"`,
    );
    triggerFileDownload([csvHeader, ...csvRows].join('\n'), 'modula_ml_logs.csv', 'text/csv;charset=utf-8');
  };

  const sortedRuns = useMemo(
    () => [...runs].sort((a, b) => b.metrics.primaryScore - a.metrics.primaryScore),
    [runs],
  );

  return (
    <div className="space-y-6">
      <div className="pb-5 border-b border-[#E2E6EC] dark:border-[#1F2937]">
        <h1 className="text-xl font-semibold text-[#111827] dark:text-[#F1F5F9] tracking-tight">
          Registro migliori punteggi, inferenza e log
        </h1>
        <p className="mt-1 text-xs text-[#6B7280] dark:text-[#94A3B8]">
          Archivio persistente locale di tutti gli addestramenti, sandbox per testare previsioni singole ed esportazione log.
        </p>
      </div>

      {/* Model Registry Table */}
      <section className="bg-white dark:bg-[#111822] border border-[#E2E6EC] dark:border-[#1F2937] rounded-lg overflow-hidden">
        <div className="px-5 py-4 border-b border-[#E2E6EC] dark:border-[#1F2937] flex items-center justify-between gap-4">
          <h2 className="text-sm font-semibold text-[#111827] dark:text-[#F1F5F9]">
            Storico modelli salvati ({sortedRuns.length})
          </h2>
          <span className="text-xs text-[#6B7280] dark:text-[#94A3B8]">
            Salvato automaticamente in locale
          </span>
        </div>

        <div className="overflow-x-auto">
          <table className="w-full text-left border-collapse">
            <thead>
              <tr className="border-b border-[#E2E6EC] dark:border-[#1F2937] bg-[#F8FAFC] dark:bg-[#0D131C] text-xs font-medium text-[#6B7280] dark:text-[#94A3B8]">
                <th className="py-2.5 px-5">Modello</th>
                <th className="py-2.5 px-4">Compito</th>
                <th className="py-2.5 px-4 text-right">Punteggio</th>
                <th className="py-2.5 px-4 text-right">Latenza</th>
                <th className="py-2.5 px-4 text-right">Backend</th>
                <th className="py-2.5 px-5 text-right">Azioni</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-[#E2E6EC] dark:divide-[#1F2937] text-xs">
              {sortedRuns.length === 0 ? (
                <tr>
                  <td colSpan={6} className="py-10 text-center text-[#6B7280] dark:text-[#94A3B8]">
                    Nessun addestramento registrato finora.
                  </td>
                </tr>
              ) : (
                sortedRuns.map((run) => {
                  const isActive = run.id === activeModelId;
                  return (
                    <tr
                      key={run.id}
                      className={
                        isActive
                          ? 'bg-[#F0FDFA]/70 dark:bg-[#0F766E]/10'
                          : 'hover:bg-[#F8FAFC] dark:hover:bg-[#161F2C]'
                      }
                    >
                      <td className="py-3 px-5">
                        <div className="flex items-center gap-2 font-medium text-[#111827] dark:text-[#F1F5F9]">
                          {run.isBest && <Trophy className="w-3.5 h-3.5 text-[#0F766E] dark:text-[#2DD4BF] shrink-0" />}
                          <span className="truncate max-w-[260px]">{run.name}</span>
                        </div>
                        <div className="text-[11px] text-[#6B7280] dark:text-[#94A3B8] mt-0.5 tabular-nums">
                          {new Date(run.createdAt).toLocaleString('it-IT', { dateStyle: 'short', timeStyle: 'short' })}
                          <span className="mx-1.5" aria-hidden="true">·</span>
                          {run.config.featureColumns.length} feature
                        </div>
                      </td>
                      <td className="py-3 px-4 text-[#4B5563] dark:text-[#CBD5E1]">
                        {run.config.taskType === 'classification' ? 'Classificazione' : 'Regressione'}
                      </td>
                      <td className="py-3 px-4 text-right font-mono tabular-nums font-semibold text-[#111827] dark:text-[#F1F5F9]">
                        {(run.metrics.primaryScore * 100).toFixed(2)}%
                      </td>
                      <td className="py-3 px-4 text-right font-mono tabular-nums text-[#4B5563] dark:text-[#CBD5E1]">
                        {run.metrics.avgLatencyMs.toFixed(2)} ms
                      </td>
                      <td className="py-3 px-4 text-right font-mono text-[#6B7280] dark:text-[#94A3B8]">
                        {run.config.accelerator.toUpperCase()}
                      </td>
                      <td className="py-3 px-5 text-right whitespace-nowrap">
                        <div className="inline-flex items-center gap-2">
                          <InfoTooltip
                            title={isActive ? 'Modello attivo' : 'Attiva modello'}
                            description="Imposta questo modello come riferimento per il monitoraggio live, il grafo architetturale e la sandbox."
                            side="left"
                          >
                            <button
                              type="button"
                              onClick={() => onSelectModel(run.id)}
                              className={`text-xs font-medium cursor-pointer ${
                                isActive
                                  ? 'text-[#0F766E] dark:text-[#2DD4BF]'
                                  : 'text-[#374151] dark:text-[#CBD5E1] hover:underline'
                              }`}
                            >
                              {isActive ? 'Attivo' : 'Seleziona'}
                            </button>
                          </InfoTooltip>
                          <InfoTooltip
                            title="Scarica checkpoint JSON"
                            description="Esporta i pesi serializzati, lo scaler, la baseline PSI e tutte le metriche di questa esecuzione."
                            side="top"
                          >
                            <button
                              type="button"
                              onClick={() => handleExportWeights(run)}
                              aria-label="Scarica pesi JSON"
                              className="p-1 text-[#6B7280] hover:text-[#111827] dark:hover:text-[#F1F5F9] cursor-pointer"
                            >
                              <Download className="w-3.5 h-3.5" />
                            </button>
                          </InfoTooltip>
                          {runs.length > 1 && (
                            <InfoTooltip
                              title="Elimina esecuzione"
                              description="Rimuove definitivamente questo modello dallo storico salvato in locale."
                              side="top"
                            >
                              <button
                                type="button"
                                onClick={() => onDeleteRun(run.id)}
                                aria-label="Elimina esecuzione"
                                className="p-1 text-[#6B7280] hover:text-red-600 dark:hover:text-red-400 cursor-pointer"
                              >
                                <Trash2 className="w-3.5 h-3.5" />
                              </button>
                            </InfoTooltip>
                          )}
                        </div>
                      </td>
                    </tr>
                  );
                })
              )}
            </tbody>
          </table>
        </div>
      </section>

      {/* Interactive Inference Sandbox */}
      {selectedModel && matchingDataset && (
        <section className="bg-white dark:bg-[#111822] border border-[#E2E6EC] dark:border-[#1F2937] rounded-lg p-5 space-y-4">
          <div className="flex flex-col sm:flex-row sm:items-center sm:justify-between gap-3">
            <div>
              <h2 className="text-sm font-semibold text-[#111827] dark:text-[#F1F5F9]">
                Sandbox di previsione singola
              </h2>
              <p className="text-xs text-[#6B7280] dark:text-[#94A3B8]">
                Testa direttamente i pesi di <span className="font-medium text-[#111827] dark:text-[#F1F5F9]">{selectedModel.name}</span> su un nuovo caso di ingresso.
              </p>
            </div>
            <InfoTooltip
              title="Esegui inferenza nella sandbox"
              description="Elabora i valori inseriti tramite i pesi reali del modello selezionato, restituendo previsione, probabilità per classe e latenza locale."
              side="top"
            >
              <button
                type="button"
                onClick={handleRunSandbox}
                className="inline-flex items-center gap-2 px-4 py-2 text-xs font-medium text-white bg-[#0F766E] hover:bg-[#0D625B] rounded-md cursor-pointer whitespace-nowrap self-start sm:self-auto"
              >
                <Play className="w-3.5 h-3.5" />
                Calcola previsione
              </button>
            </InfoTooltip>
          </div>

          <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-3">
            {selectedModel.config.featureColumns.map((col) => {
              const type = inferColumnType(matchingDataset.rows, col);
              const uniqueVals =
                type !== 'numeric'
                  ? Array.from(
                      new Set(
                        matchingDataset.rows
                          .map((r) => r[col])
                          .filter((v) => v !== null && v !== undefined && v !== '')
                          .map(String),
                      ),
                    ).slice(0, 15)
                  : [];

              return (
                <div key={col}>
                  <label className="block text-[11px] font-mono text-[#6B7280] dark:text-[#94A3B8] mb-1 truncate">
                    {col}
                  </label>
                  {type !== 'numeric' && uniqueVals.length > 0 ? (
                    <select
                      value={String(sandboxInput[col] ?? uniqueVals[0])}
                      onChange={(e) => setSandboxInput((prev) => ({ ...prev, [col]: e.target.value }))}
                      className="w-full px-2.5 py-1.5 text-xs rounded border border-[#D1D5DB] dark:border-[#334155] bg-white dark:bg-[#0F172A] text-[#111827] dark:text-[#F1F5F9]"
                    >
                      {uniqueVals.map((v) => (
                        <option key={v} value={v}>
                          {v}
                        </option>
                      ))}
                    </select>
                  ) : (
                    <input
                      type="number"
                      step="any"
                      value={sandboxInput[col] === null || sandboxInput[col] === undefined ? '' : String(sandboxInput[col])}
                      onChange={(e) =>
                        setSandboxInput((prev) => ({
                          ...prev,
                          [col]: e.target.value === '' ? null : Number(e.target.value),
                        }))
                      }
                      className="w-full px-2.5 py-1.5 text-xs font-mono tabular-nums rounded border border-[#D1D5DB] dark:border-[#334155] bg-white dark:bg-[#0F172A] text-[#111827] dark:text-[#F1F5F9]"
                    />
                  )}
                </div>
              );
            })}
          </div>

          {predictionResult && (
            <div className="pt-4 border-t border-[#E2E6EC] dark:border-[#1F2937] flex flex-col sm:flex-row sm:items-center gap-6">
              <div>
                <div className="text-[11px] text-[#6B7280] dark:text-[#94A3B8]">
                  Previsione ({selectedModel.config.targetColumn})
                </div>
                <div className="mt-0.5 text-2xl font-semibold font-mono text-[#0F766E] dark:text-[#2DD4BF]">
                  {predictionResult.label}
                </div>
                <div className="text-xs text-[#6B7280] dark:text-[#94A3B8] tabular-nums mt-0.5">
                  Latenza locale: {predictionResult.latencyMs.toFixed(3)} ms
                  {predictionResult.confidence !== undefined && (
                    <>
                      <span className="mx-1.5" aria-hidden="true">·</span>
                      Confidenza: {predictionResult.confidence.toFixed(1)}%
                    </>
                  )}
                </div>
              </div>

              {predictionResult.probabilities && (
                <div className="flex-1 max-w-sm space-y-1.5">
                  {predictionResult.probabilities.map((p) => (
                    <div key={p.label} className="text-xs">
                      <div className="flex justify-between tabular-nums">
                        <span className="font-mono text-[#111827] dark:text-[#F1F5F9]">{p.label}</span>
                        <span className="font-mono text-[#4B5563] dark:text-[#CBD5E1]">{p.prob.toFixed(1)}%</span>
                      </div>
                      <div className="h-1.5 w-full bg-[#E5E7EB] dark:bg-[#1E293B] rounded overflow-hidden mt-0.5">
                        <div className="h-full bg-[#0F766E]" style={{ width: `${p.prob}%` }} />
                      </div>
                    </div>
                  ))}
                </div>
              )}
            </div>
          )}
        </section>
      )}

      {/* Full Log Viewer */}
      <section className="bg-white dark:bg-[#111822] border border-[#E2E6EC] dark:border-[#1F2937] rounded-lg overflow-hidden">
        <div className="px-5 py-3.5 border-b border-[#E2E6EC] dark:border-[#1F2937] flex flex-wrap items-center justify-between gap-3">
          <div className="flex items-center gap-1 p-1 bg-[#E5E7EB]/70 dark:bg-[#1E293B] rounded-lg">
            {(['tutti', 'info', 'success', 'warning', 'error'] as const).map((lvl) => (
              <button
                key={lvl}
                type="button"
                onClick={() => setLogLevel(lvl)}
                className={`px-2.5 py-1 text-xs font-medium rounded-md transition-colors cursor-pointer whitespace-nowrap ${
                  logLevel === lvl
                    ? 'bg-white dark:bg-[#0F172A] text-[#111827] dark:text-[#F1F5F9] shadow-sm'
                    : 'text-[#4B5563] dark:text-[#94A3B8]'
                }`}
              >
                {lvl === 'tutti' ? 'Tutti' : lvl === 'info' ? 'Info' : lvl === 'success' ? 'Successo' : lvl === 'warning' ? 'Avvisi' : 'Errori'}
              </button>
            ))}
          </div>

          <div className="flex items-center gap-2">
            <div className="relative">
              <Search className="w-3.5 h-3.5 text-[#6B7280] absolute left-2.5 top-1/2 -translate-y-1/2 pointer-events-none" />
              <input
                type="text"
                value={logSearch}
                onChange={(e) => setLogSearch(e.target.value)}
                placeholder="Filtra log..."
                className="pl-8 pr-3 py-1.5 text-xs rounded-md border border-[#D1D5DB] dark:border-[#334155] bg-white dark:bg-[#0F172A] text-[#111827] dark:text-[#F1F5F9] w-44"
              />
            </div>
            <InfoTooltip
              title="Esporta log CSV"
              description="Scarica in formato CSV tutti i log attualmente visibili secondo il filtro e la ricerca attivi."
              side="top"
            >
              <button
                type="button"
                onClick={handleExportLogs}
                className="inline-flex items-center gap-1.5 px-3 py-1.5 text-xs font-medium rounded border border-[#D1D5DB] dark:border-[#334155] text-[#374151] dark:text-[#CBD5E1] hover:bg-[#F8FAFC] dark:hover:bg-[#1E293B] cursor-pointer whitespace-nowrap"
              >
                <Download className="w-3.5 h-3.5" />
                CSV
              </button>
            </InfoTooltip>
            <InfoTooltip
              title="Svuota registro log"
              description="Cancella tutti gli eventi registrati finora dalla cronologia locale."
              side="top"
            >
              <button
                type="button"
                onClick={onClearLogs}
                className="px-2.5 py-1.5 text-xs font-medium text-[#6B7280] hover:text-red-600 dark:hover:text-red-400 cursor-pointer whitespace-nowrap"
              >
                Pulisci
              </button>
            </InfoTooltip>
          </div>
        </div>

        <div className="max-h-80 overflow-y-auto divide-y divide-[#E2E6EC] dark:divide-[#1F2937] font-mono text-xs">
          {filteredLogs.length === 0 ? (
            <div className="py-10 text-center font-sans text-xs text-[#6B7280] dark:text-[#94A3B8]">
              Nessun evento corrispondente ai filtri attuali.
            </div>
          ) : (
            filteredLogs.map((log) => (
              <div key={log.id} className="px-5 py-2.5 flex items-start gap-4">
                <span className="tabular-nums text-[#6B7280] dark:text-[#94A3B8] shrink-0 w-16">
                  {log.timestamp}
                </span>
                <span
                  className={`font-sans font-medium shrink-0 w-16 ${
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
                <span className="font-sans text-[#6B7280] dark:text-[#94A3B8] shrink-0 w-24 hidden sm:inline">
                  {log.category}
                </span>
                <span className="font-sans text-[#111827] dark:text-[#E2E8F0] flex-1 min-w-0">
                  {log.message}
                  {log.details && (
                    <span className="block text-[11px] text-[#6B7280] dark:text-[#94A3B8] mt-0.5 font-mono">
                      {log.details}
                    </span>
                  )}
                </span>
              </div>
            ))
          )}
        </div>
      </section>
    </div>
  );
}
