import { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import {
  Activity,
  Database,
  Layers,
  Network,
  Code2,
  ClipboardList,
  Sun,
  Moon,
  Menu,
  X,
} from 'lucide-react';
import type {
  Dataset,
  EpochMetric,
  ExportStackConfig,
  FeatureDriftReport,
  HardwareCapabilities,
  LogCategory,
  LogEntry,
  LogLevel,
  MissingStrategy,
  MonitoringPoint,
  NavSection,
  OutlierMethod,
  TrainedModelArtifact,
  TrainingConfig,
} from './types/ml';
import {
  cleanMissingValues,
  createSampleDatasets,
  dropDatasetColumn,
  handleOutliers,
  normalizeNumericColumns,
  removeDuplicateRows,
  resetDatasetToOriginal,
} from './lib/datasetUtils';
import { detectHardwareCapabilities } from './lib/hardware';
import { computeMonitoringBatch, trainModelInBrowser } from './lib/mlEngine';
import { MonitoringView } from './components/MonitoringView';
import { DatasetView } from './components/DatasetView';
import { ModelBuilderView } from './components/ModelBuilderView';
import { ExportStackView } from './components/ExportStackView';
import { RegistryLogsView } from './components/RegistryLogsView';
import { ModelGraphView } from './components/ModelGraphView';
import { InfoTooltip } from './components/InfoTooltip';

const STORAGE_RUNS_KEY = 'modula_ml_runs_v1';
const STORAGE_LOGS_KEY = 'modula_ml_logs_v1';
const STORAGE_THEME_KEY = 'modula_ml_theme_v1';

const NAV_ITEMS: { id: NavSection; label: string; icon: typeof Activity; tooltipTitle: string; tooltipDesc: string }[] = [
  {
    id: 'monitoring',
    label: 'Monitoraggio',
    icon: Activity,
    tooltipTitle: 'Monitoraggio in tempo reale',
    tooltipDesc: 'Traccia accuratezza/R², latenza media e p95, deriva statistica PSI per feature e classifica dei modelli migliori.',
  },
  {
    id: 'dataset',
    label: 'Dataset e Pulizia',
    icon: Database,
    tooltipTitle: 'Ingestione e preparazione dati',
    tooltipDesc: 'Importa CSV, TSV, JSON o JSONL, ispeziona profili statistici ed elimina mancanti, duplicati e outlier IQR.',
  },
  {
    id: 'builder',
    label: 'Costruttore Modelli',
    icon: Layers,
    tooltipTitle: 'Pipeline drag-and-drop e training',
    tooltipDesc: 'Componi feature, scaling, architetture tabulari o RNN/LSTM e addestra realmente il modello nel browser.',
  },
  {
    id: 'graph',
    label: 'Grafo Modello',
    icon: Network,
    tooltipTitle: 'Grafo topologico e previsione',
    tooltipDesc: 'Visualizza ingressi, strati/celle/alberi interni e uscite del modello attivo ed esegui previsioni dal vivo.',
  },
  {
    id: 'export',
    label: 'Stack ed Export',
    icon: Code2,
    tooltipTitle: 'Scelta stack ed export codice',
    tooltipDesc: 'Genera e scarica in .zip il progetto pronto per Bun, Vite, WebGPU/WGSL, WebNN e Python FastAPI CUDA v13.',
  },
  {
    id: 'registry',
    label: 'Registro e Log',
    icon: ClipboardList,
    tooltipTitle: 'Archivio esperimenti e log',
    tooltipDesc: 'Confronta tutti i migliori punteggi salvati in locale, prova la sandbox di inferenza ed esporta i log in CSV.',
  },
];

function makeLog(level: LogLevel, category: LogCategory, message: string, details?: string): LogEntry {
  return {
    id: `log-${Date.now()}-${Math.random().toString(36).slice(2, 6)}`,
    timestamp: new Date().toLocaleTimeString('it-IT', { hour12: false }),
    level,
    category,
    message,
    details,
  };
}

function defaultTrainingConfig(ds: Dataset): TrainingConfig {
  const isEnergy = ds.id === 'sample-energy';
  return {
    architecture: isEnergy ? 'lstm' : ds.taskType === 'classification' ? 'mlp' : 'linear_regression',
    taskType: ds.taskType,
    featureColumns: ds.columns.filter((c) => c !== ds.targetColumn),
    targetColumn: ds.targetColumn,
    testSplit: 0.2,
    scaling: 'standard',
    epochs: isEnergy ? 26 : 36,
    learningRate: isEnergy ? 0.01 : 0.015,
    batchSize: 32,
    hiddenUnits: 16,
    hiddenLayers: 2,
    activation: 'relu',
    optimizer: 'adam',
    l2Reg: 0.001,
    dropout: 0,
    numTrees: 14,
    maxDepth: 6,
    kNeighbors: 5,
    sequenceLength: 4,
    gradClip: 1.0,
    accelerator: 'webgpu',
    seed: 42,
  };
}

function loadSavedRuns(): TrainedModelArtifact[] {
  try {
    const raw = localStorage.getItem(STORAGE_RUNS_KEY);
    if (!raw) return [];
    const parsed = JSON.parse(raw) as TrainedModelArtifact[];
    return Array.isArray(parsed) ? parsed : [];
  } catch {
    return [];
  }
}

function loadSavedLogs(): LogEntry[] {
  try {
    const raw = localStorage.getItem(STORAGE_LOGS_KEY);
    if (!raw) return [];
    const parsed = JSON.parse(raw) as LogEntry[];
    return Array.isArray(parsed) ? parsed : [];
  } catch {
    return [];
  }
}

export default function App() {
  const [darkMode, setDarkMode] = useState<boolean>(() => {
    try {
      return localStorage.getItem(STORAGE_THEME_KEY) === 'dark';
    } catch {
      return false;
    }
  });
  const [section, setSection] = useState<NavSection>('monitoring');
  const [mobileMenuOpen, setMobileMenuOpen] = useState(false);

  const [datasets, setDatasets] = useState<Dataset[]>(() => createSampleDatasets());
  const [activeDatasetId, setActiveDatasetId] = useState<string>('sample-churn');

  const activeDataset = useMemo(
    () => datasets.find((d) => d.id === activeDatasetId) ?? datasets[0],
    [datasets, activeDatasetId],
  );

  const [trainConfig, setTrainConfig] = useState<TrainingConfig>(() =>
    defaultTrainingConfig(datasets[0]),
  );

  const [runs, setRuns] = useState<TrainedModelArtifact[]>(() => loadSavedRuns());
  const [activeModelId, setActiveModelId] = useState<string | null>(() => {
    const saved = loadSavedRuns();
    return saved.find((r) => r.isBest)?.id ?? saved[0]?.id ?? null;
  });

  const [logs, setLogs] = useState<LogEntry[]>(() => loadSavedLogs());
  const [hardware, setHardware] = useState<HardwareCapabilities | null>(null);

  const [isTraining, setIsTraining] = useState(false);
  const [trainProgress, setTrainProgress] = useState(0);
  const [liveHistory, setLiveHistory] = useState<EpochMetric[]>([]);
  const [trainError, setTrainError] = useState<string | null>(null);
  const abortRef = useRef<AbortController | null>(null);

  const [isStreaming, setIsStreaming] = useState(true);
  const [driftIntensity, setDriftIntensity] = useState(0.12);
  const [monitoringData, setMonitoringData] = useState<MonitoringPoint[]>([]);
  const [featureDrifts, setFeatureDrifts] = useState<FeatureDriftReport[]>([]);
  const streamStepRef = useRef(0);
  const bootInitializedRef = useRef(false);

  const [stackConfig, setStackConfig] = useState<ExportStackConfig>({
    runtime: 'hybrid-full',
    library: 'pytorch-cuda13',
    accelerator: 'cuda13',
    includeDocker: true,
    includeFastApi: true,
    includeTelemetry: true,
    quantization: 'fp16',
    port: 8000,
  });

  const addLog = useCallback((level: LogLevel, category: LogCategory, message: string, details?: string) => {
    setLogs((prev) => [makeLog(level, category, message, details), ...prev].slice(0, 200));
  }, []);

  // Theme sync
  useEffect(() => {
    const root = document.documentElement;
    if (darkMode) root.classList.add('dark');
    else root.classList.remove('dark');
    try {
      localStorage.setItem(STORAGE_THEME_KEY, darkMode ? 'dark' : 'light');
    } catch {
      // ignore storage quota errors
    }
  }, [darkMode]);

  // Persist runs & logs
  useEffect(() => {
    try {
      localStorage.setItem(STORAGE_RUNS_KEY, JSON.stringify(runs.slice(0, 20)));
    } catch {
      // ignore storage quota errors
    }
  }, [runs]);

  useEffect(() => {
    try {
      localStorage.setItem(STORAGE_LOGS_KEY, JSON.stringify(logs.slice(0, 120)));
    } catch {
      // ignore storage quota errors
    }
  }, [logs]);

  // Keep training config aligned when switching dataset
  const handleSelectDataset = useCallback(
    (id: string) => {
      setActiveDatasetId(id);
      const ds = datasets.find((d) => d.id === id);
      if (ds) {
        setTrainConfig(defaultTrainingConfig(ds));
        addLog('info', 'dataset', `Dataset attivo selezionato: ${ds.name}`, `${ds.rows.length} righe · ${ds.columns.length} colonne`);
      }
    },
    [datasets, addLog],
  );

  // Sync feature list if dataset columns change
  const updateActiveDataset = useCallback(
    (nextDs: Dataset, logMessage?: string) => {
      setDatasets((prev) => prev.map((d) => (d.id === nextDs.id ? nextDs : d)));
      setTrainConfig((prev) => {
        const validCols = prev.featureColumns.filter((c) => nextDs.columns.includes(c) && c !== nextDs.targetColumn);
        return {
          ...prev,
          targetColumn: nextDs.targetColumn,
          taskType: nextDs.taskType,
          featureColumns: validCols.length > 0 ? validCols : nextDs.columns.filter((c) => c !== nextDs.targetColumn),
        };
      });
      if (logMessage) addLog('info', 'dataset', logMessage);
    },
    [addLog],
  );

  const registerModelRun = useCallback(
    (artifact: TrainedModelArtifact) => {
      setRuns((prev) => {
        const sameDatasetRuns = prev.filter((r) => r.datasetId === artifact.datasetId);
        const currentBest = sameDatasetRuns.reduce((best, r) => Math.max(best, r.metrics.primaryScore), -Infinity);
        const isNewBest = artifact.metrics.primaryScore >= currentBest;
        const tagged: TrainedModelArtifact = { ...artifact, isBest: isNewBest };

        const updated = [
          tagged,
          ...prev.map((r) =>
            isNewBest && r.datasetId === artifact.datasetId ? { ...r, isBest: false } : r,
          ),
        ].slice(0, 20);

        if (isNewBest) {
          addLog(
            'success',
            'training',
            `Nuovo miglior punteggio registrato: ${(artifact.metrics.primaryScore * 100).toFixed(2)}%`,
            artifact.name,
          );
        } else {
          addLog(
            'info',
            'training',
            `Addestramento completato: ${(artifact.metrics.primaryScore * 100).toFixed(2)}%`,
            artifact.name,
          );
        }
        return updated;
      });
      setActiveModelId(artifact.id);
    },
    [addLog],
  );

  // Boot sequence: real hardware detection + initial baseline model training
  useEffect(() => {
    if (bootInitializedRef.current) return;
    bootInitializedRef.current = true;

    (async () => {
      const caps = await detectHardwareCapabilities();
      setHardware(caps);
      addLog(
        'info',
        'sistema',
        `Rilevamento hardware locale completato`,
        `WebGPU: ${caps.webgpu ? 'si' : 'no'} · WebNN: ${caps.webnn ? 'si' : 'no'} · WASM SIMD: ${caps.wasmSimd ? 'si' : 'no'} · Core CPU: ${caps.cpuCores}`,
      );

      if (loadSavedRuns().length === 0) {
        const initialDs = datasets[0];
        const baseCfg: TrainingConfig = {
          ...defaultTrainingConfig(initialDs),
          epochs: 28,
          accelerator: caps.webgpu ? 'webgpu' : caps.webnn ? 'webnn' : 'cpu',
        };
        try {
          const cleaned = cleanMissingValues(removeDuplicateRows(initialDs), 'median');
          const artifact = await trainModelInBrowser(cleaned, baseCfg);
          registerModelRun(artifact);

          // Pre-seed 8 genuine monitoring ticks so charts are immediately populated
          const seedPoints: MonitoringPoint[] = [];
          let lastDrifts: FeatureDriftReport[] = [];
          for (let i = 1; i <= 8; i++) {
            const batch = computeMonitoringBatch(artifact, cleaned, i, 0.08 + i * 0.01);
            seedPoints.push(batch.point);
            lastDrifts = batch.featureDrifts;
          }
          streamStepRef.current = 8;
          setMonitoringData(seedPoints);
          setFeatureDrifts(lastDrifts);
        } catch (err) {
          addLog('error', 'training', err instanceof Error ? err.message : 'Errore inizializzazione modello base');
        }
      }
    })();
  }, []);

  const activeModel = useMemo(
    () => runs.find((r) => r.id === activeModelId) ?? runs[0] ?? null,
    [runs, activeModelId],
  );

  const bestModel = useMemo(() => {
    if (runs.length === 0) return null;
    const sameDs = runs.filter((r) => activeModel && r.datasetId === activeModel.datasetId);
    const pool = sameDs.length > 0 ? sameDs : runs;
    return pool.reduce((best, r) => (r.metrics.primaryScore > best.metrics.primaryScore ? r : best), pool[0]);
  }, [runs, activeModel]);

  // Real-time monitoring loop using actual trained model weights
  useEffect(() => {
    if (!isStreaming || !activeModel) return;
    const ds = datasets.find((d) => d.id === activeModel.datasetId) ?? activeDataset;
    if (!ds) return;

    const timer = window.setInterval(() => {
      streamStepRef.current += 1;
      const step = streamStepRef.current;
      const { point, featureDrifts: drifts } = computeMonitoringBatch(
        activeModel,
        ds,
        step,
        driftIntensity,
      );
      setMonitoringData((prev) => [...prev.slice(-29), point]);
      setFeatureDrifts(drifts);

      if (point.driftPsi >= 0.25 && step % 3 === 0) {
        addLog(
          'error',
          'monitoraggio',
          `Allerta deriva critica: PSI ${point.driftPsi.toFixed(3)} · Accuratezza ${point.accuracy.toFixed(1)}%`,
          drifts[0] ? `Feature più impattata: ${drifts[0].feature} (${drifts[0].meanShiftSigma}σ)` : undefined,
        );
      } else if (point.driftPsi >= 0.12 && step % 4 === 0) {
        addLog(
          'warning',
          'monitoraggio',
          `Deriva moderata rilevata: PSI ${point.driftPsi.toFixed(3)}`,
          `Latenza media batch: ${point.latencyMs.toFixed(2)} ms`,
        );
      }
    }, 1800);

    return () => window.clearInterval(timer);
  }, [isStreaming, activeModel, datasets, activeDataset, driftIntensity, addLog]);

  // Start real browser-based training
  const handleStartTraining = async () => {
    if (isTraining) return;
    setTrainError(null);
    setLiveHistory([]);
    setTrainProgress(0);
    setIsTraining(true);

    const controller = new AbortController();
    abortRef.current = controller;

    addLog(
      'info',
      'training',
      `Avvio addestramento ${trainConfig.architecture} su "${activeDataset.name}"`,
      `Backend: ${trainConfig.accelerator.toUpperCase()} · Feature: ${trainConfig.featureColumns.length} · Scaling: ${trainConfig.scaling}`,
    );

    try {
      const artifact = await trainModelInBrowser(activeDataset, trainConfig, {
        signal: controller.signal,
        onEpoch: (metric, progress) => {
          setTrainProgress(progress);
          setLiveHistory((prev) => [...prev, metric]);
        },
      });
      registerModelRun(artifact);

      // Refresh monitoring baseline with newly trained model
      const batch = computeMonitoringBatch(artifact, activeDataset, streamStepRef.current + 1, driftIntensity);
      streamStepRef.current += 1;
      setMonitoringData([batch.point]);
      setFeatureDrifts(batch.featureDrifts);
    } catch (err) {
      const msg = err instanceof Error ? err.message : 'Errore durante l’addestramento.';
      setTrainError(msg);
      addLog('error', 'training', msg);
    } finally {
      setIsTraining(false);
      abortRef.current = null;
    }
  };

  const handleStopTraining = () => {
    abortRef.current?.abort();
  };

  const handleAddDataset = (ds: Dataset) => {
    setDatasets((prev) => [ds, ...prev]);
    setActiveDatasetId(ds.id);
    setTrainConfig(defaultTrainingConfig(ds));
    addLog('success', 'dataset', `Importato dataset "${ds.name}" (${ds.sourceFormat.toUpperCase()})`, `${ds.rows.length} righe · ${ds.columns.length} colonne`);
  };

  const handleCleanMissing = (strategy: MissingStrategy) => {
    const next = cleanMissingValues(activeDataset, strategy);
    updateActiveDataset(next, next.cleaningHistory[0]?.details);
  };

  const handleRemoveDuplicates = () => {
    const next = removeDuplicateRows(activeDataset);
    updateActiveDataset(next, next.cleaningHistory[0]?.details);
  };

  const handleHandleOutliers = (method: OutlierMethod) => {
    const next = handleOutliers(activeDataset, method);
    updateActiveDataset(next, next.cleaningHistory[0]?.details);
  };

  const handleNormalize = (method: 'standard' | 'minmax') => {
    const next = normalizeNumericColumns(activeDataset, method);
    updateActiveDataset(next, next.cleaningHistory[0]?.details);
  };

  const handleDropColumn = (col: string) => {
    const next = dropDatasetColumn(activeDataset, col);
    updateActiveDataset(next, `Rimossa colonna "${col}" dal dataset`);
  };

  const handleResetOriginal = () => {
    const next = resetDatasetToOriginal(activeDataset);
    updateActiveDataset(next, `Dataset "${activeDataset.name}" ripristinato allo stato originale`);
  };

  const handleDeleteRun = (id: string) => {
    setRuns((prev) => {
      const next = prev.filter((r) => r.id !== id);
      if (activeModelId === id) setActiveModelId(next[0]?.id ?? null);
      return next;
    });
    addLog('info', 'sistema', `Esecuzione modello rimossa dal registro (${id})`);
  };

  const handleResetMonitoring = () => {
    setMonitoringData([]);
    setFeatureDrifts([]);
    streamStepRef.current = 0;
    addLog('info', 'monitoraggio', 'Serie temporali di monitoraggio azzerate');
  };

  const currentNavLabel = NAV_ITEMS.find((n) => n.id === section)?.label ?? 'Monitoraggio';

  const topAction = useMemo(() => {
    if (section === 'monitoring')
      return {
        label: 'Nuovo training',
        onClick: () => setSection('builder'),
        desc: 'Apre il costruttore drag-and-drop per configurare e addestrare un nuovo modello.',
      };
    if (section === 'dataset')
      return {
        label: 'Costruisci modello',
        onClick: () => setSection('builder'),
        desc: 'Passa al training utilizzando il dataset appena ispezionato e pulito.',
      };
    if (section === 'builder')
      return {
        label: 'Vedi grafo',
        onClick: () => setSection('graph'),
        desc: 'Ispeziona graficamente ingressi, architettura interna e uscite ed esegui previsioni.',
      };
    if (section === 'graph')
      return {
        label: 'Esporta codice',
        onClick: () => setSection('export'),
        desc: 'Configura lo stack Bun/Vite/WebGPU/CUDA v13 ed esporta il progetto completo.',
      };
    if (section === 'export')
      return {
        label: 'Vedi monitoraggio',
        onClick: () => setSection('monitoring'),
        desc: 'Torna ai grafici live di accuratezza, latenza e deriva dati PSI.',
      };
    return {
      label: 'Nuovo training',
      onClick: () => setSection('builder'),
      desc: 'Apre il costruttore drag-and-drop per avviare una nuova esecuzione.',
    };
  }, [section]);

  return (
    <div className="min-h-screen flex bg-[#F6F7F9] dark:bg-[#0B0F14] text-[#111827] dark:text-[#F1F5F9]">
      {/* Mobile Sidebar Backdrop */}
      {mobileMenuOpen && (
        <div
          className="fixed inset-0 z-30 bg-black/40 lg:hidden"
          onClick={() => setMobileMenuOpen(false)}
          aria-hidden="true"
        />
      )}

      {/* Sidebar */}
      <aside
        className={`fixed lg:sticky top-0 left-0 z-40 h-screen w-[248px] shrink-0 bg-white dark:bg-[#0F151E] border-r border-[#E2E6EC] dark:border-[#1F2937] flex flex-col transition-transform duration-200 lg:translate-x-0 ${
          mobileMenuOpen ? 'translate-x-0' : '-translate-x-full'
        }`}
      >
        <div className="h-16 px-5 flex items-center justify-between border-b border-[#E2E6EC] dark:border-[#1F2937]">
          <button
            type="button"
            onClick={() => setSection('monitoring')}
            className="text-lg font-display font-bold tracking-tight text-[#111827] dark:text-[#F1F5F9] whitespace-nowrap cursor-pointer"
          >
            Modula ML
          </button>
          <button
            type="button"
            onClick={() => setMobileMenuOpen(false)}
            className="lg:hidden p-1.5 text-[#6B7280] hover:text-[#111827] dark:hover:text-[#F1F5F9] cursor-pointer"
            aria-label="Chiudi menu"
          >
            <X className="w-4 h-4" />
          </button>
        </div>

        <nav className="flex-1 px-3 py-4 space-y-1 overflow-y-auto" aria-label="Navigazione principale">
          {NAV_ITEMS.map((item) => {
            const Icon = item.icon;
            const active = section === item.id;
            return (
              <InfoTooltip
                key={item.id}
                title={item.tooltipTitle}
                description={item.tooltipDesc}
                side="right"
                className="block w-full"
              >
                <button
                  type="button"
                  onClick={() => {
                    setSection(item.id);
                    setMobileMenuOpen(false);
                  }}
                  className={`w-full flex items-center gap-3 px-3 py-2.5 text-sm font-medium rounded-md transition-colors whitespace-nowrap cursor-pointer ${
                    active
                      ? 'bg-[#F0FDFA] dark:bg-[#0F766E]/20 text-[#0F766E] dark:text-[#2DD4BF]'
                      : 'text-[#4B5563] dark:text-[#94A3B8] hover:bg-[#F3F4F6] dark:hover:bg-[#161F2C] hover:text-[#111827] dark:hover:text-[#F1F5F9]'
                  }`}
                >
                  <Icon className="w-4 h-4 shrink-0" />
                  <span className="truncate">{item.label}</span>
                </button>
              </InfoTooltip>
            );
          })}
        </nav>

        {/* Quiet Hardware Summary & Theme Switch */}
        <div className="p-4 border-t border-[#E2E6EC] dark:border-[#1F2937] space-y-3">
          {hardware && (
            <div className="text-[11px] text-[#6B7280] dark:text-[#94A3B8] space-y-1 tabular-nums">
              <div className="font-medium text-[#374151] dark:text-[#CBD5E1]">Capacità locali</div>
              <div>
                WebGPU: {hardware.webgpu ? 'Attivo' : 'Non disponibile'}
                <span className="mx-1.5" aria-hidden="true">·</span>
                WebNN: {hardware.webnn ? 'Attivo' : 'No'}
              </div>
              <div>
                CPU: {hardware.cpuCores} core
                <span className="mx-1.5" aria-hidden="true">·</span>
                WASM: {hardware.wasmSimd ? 'SIMD' : hardware.wasm ? 'Si' : 'No'}
              </div>
            </div>
          )}

          <InfoTooltip
            title={darkMode ? 'Passa al tema chiaro' : 'Passa al tema scuro'}
            description="Cambia la palette dell'interfaccia salvando la preferenza localmente nel browser."
            side="right"
            className="block w-full"
          >
            <button
              type="button"
              onClick={() => setDarkMode((d) => !d)}
              className="w-full flex items-center justify-between px-3 py-2 text-xs font-medium rounded-md border border-[#E2E6EC] dark:border-[#1F2937] text-[#374151] dark:text-[#CBD5E1] hover:bg-[#F8FAFC] dark:hover:bg-[#161F2C] transition-colors cursor-pointer"
            >
              <span>{darkMode ? 'Tema chiaro' : 'Tema scuro'}</span>
              {darkMode ? <Sun className="w-3.5 h-3.5" /> : <Moon className="w-3.5 h-3.5" />}
            </button>
          </InfoTooltip>
        </div>
      </aside>

      {/* Main Content Shell */}
      <div className="flex-1 flex flex-col min-w-0">
        {/* Top Bar Contract: Breadcrumb on left, 1 primary action on right */}
        <header className="sticky top-0 z-20 h-16 px-4 sm:px-8 bg-white/95 dark:bg-[#0F151E]/95 backdrop-blur-sm border-b border-[#E2E6EC] dark:border-[#1F2937] flex items-center justify-between gap-6">
          <div className="flex items-center gap-3 min-w-0">
            <button
              type="button"
              onClick={() => setMobileMenuOpen(true)}
              className="lg:hidden p-2 -ml-2 text-[#4B5563] dark:text-[#CBD5E1] hover:text-[#111827] dark:hover:text-[#F1F5F9] cursor-pointer"
              aria-label="Apri menu"
            >
              <Menu className="w-5 h-5" />
            </button>
            <div className="flex items-center gap-2 text-sm min-w-0">
              <span className="text-[#6B7280] dark:text-[#94A3B8] whitespace-nowrap shrink-0 hidden sm:inline">
                Modula ML
              </span>
              <span className="text-[#9CA3AF] dark:text-[#475569] hidden sm:inline" aria-hidden="true">
                /
              </span>
              <span className="font-semibold text-[#111827] dark:text-[#F1F5F9] truncate">
                {currentNavLabel}
              </span>
            </div>
          </div>

          <InfoTooltip title={topAction.label} description={topAction.desc} side="bottom">
            <button
              type="button"
              onClick={topAction.onClick}
              className="px-4 py-2 text-xs font-medium text-white bg-[#0F766E] hover:bg-[#0D625B] dark:bg-[#0D9488] dark:hover:bg-[#0F766E] rounded-md transition-colors whitespace-nowrap shrink-0 cursor-pointer"
            >
              {topAction.label}
            </button>
          </InfoTooltip>
        </header>

        {/* Active View Viewport */}
        <main className="flex-1 p-4 sm:p-8 max-w-[1440px] w-full mx-auto">
          {section === 'monitoring' && (
            <MonitoringView
              bestModel={bestModel}
              activeModel={activeModel}
              allRuns={runs}
              monitoringData={monitoringData}
              featureDrifts={featureDrifts}
              isStreaming={isStreaming}
              driftIntensity={driftIntensity}
              hardware={hardware}
              recentLogs={logs}
              onToggleStream={() => setIsStreaming((v) => !v)}
              onDriftIntensityChange={(v) => setDriftIntensity(v)}
              onResetMonitoring={handleResetMonitoring}
              onNavigateBuilder={() => setSection('builder')}
              onNavigateRegistry={() => setSection('registry')}
              onSelectModel={(id) => {
                setActiveModelId(id);
                const m = runs.find((r) => r.id === id);
                if (m) addLog('info', 'monitoraggio', `Modello monitorato cambiato: ${m.name}`);
              }}
            />
          )}

          {section === 'dataset' && (
            <DatasetView
              datasets={datasets}
              activeDataset={activeDataset}
              onSelectDataset={handleSelectDataset}
              onAddDataset={handleAddDataset}
              onUpdateDataset={updateActiveDataset}
              onCleanMissing={handleCleanMissing}
              onRemoveDuplicates={handleRemoveDuplicates}
              onHandleOutliers={handleHandleOutliers}
              onNormalize={handleNormalize}
              onDropColumn={handleDropColumn}
              onResetOriginal={handleResetOriginal}
              onProceedToBuilder={() => setSection('builder')}
            />
          )}

          {section === 'builder' && (
            <ModelBuilderView
              dataset={activeDataset}
              config={trainConfig}
              hardware={hardware}
              isTraining={isTraining}
              trainProgress={trainProgress}
              liveHistory={liveHistory}
              lastRun={activeModel}
              trainError={trainError}
              onChangeConfig={setTrainConfig}
              onStartTraining={handleStartTraining}
              onStopTraining={handleStopTraining}
              onGoToMonitoring={() => setSection('monitoring')}
              onGoToExport={() => setSection('export')}
            />
          )}

          {section === 'graph' && (
            <ModelGraphView
              models={runs}
              activeModel={activeModel}
              datasets={datasets}
              onSelectModel={(id) => {
                setActiveModelId(id);
                const m = runs.find((r) => r.id === id);
                if (m) addLog('info', 'sistema', `Ispezione grafo modello: ${m.name}`);
              }}
              onNavigateBuilder={() => setSection('builder')}
              onLogPrediction={(msg) => addLog('info', 'monitoraggio', msg)}
            />
          )}

          {section === 'export' && (
            <ExportStackView
              dataset={activeDataset}
              model={bestModel ?? activeModel}
              stack={stackConfig}
              onChangeStack={setStackConfig}
              onLogExport={(msg) => addLog('success', 'export', msg)}
            />
          )}

          {section === 'registry' && (
            <RegistryLogsView
              runs={runs}
              activeModelId={activeModelId}
              datasets={datasets}
              logs={logs}
              onSelectModel={(id) => {
                setActiveModelId(id);
                const m = runs.find((r) => r.id === id);
                if (m) addLog('info', 'sistema', `Selezionato modello attivo: ${m.name}`);
              }}
              onDeleteRun={handleDeleteRun}
              onClearLogs={() => setLogs([makeLog('info', 'sistema', 'Log operativi azzerati')])}
              onLogPrediction={(msg) => addLog('info', 'monitoraggio', msg)}
            />
          )}
        </main>
      </div>
    </div>
  );
}
