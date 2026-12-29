import { useMemo, useRef, useState } from 'react';
import {
  ResponsiveContainer,
  BarChart,
  Bar,
  XAxis,
  YAxis,
  Tooltip,
  CartesianGrid,
} from 'recharts';
import { Upload, Download, RotateCcw, Trash2, Search, CheckCircle2, FileText } from 'lucide-react';
import type { Dataset, MissingStrategy, OutlierMethod, TaskType } from '../types/ml';
import {
  countDuplicates,
  countMissingCells,
  exportDatasetToCSV,
  parseDatasetContent,
  profileDataset,
  triggerFileDownload,
} from '../lib/datasetUtils';
import { InfoTooltip } from './InfoTooltip';

interface DatasetViewProps {
  datasets: Dataset[];
  activeDataset: Dataset;
  onSelectDataset: (id: string) => void;
  onAddDataset: (ds: Dataset) => void;
  onUpdateDataset: (ds: Dataset, logMessage?: string) => void;
  onCleanMissing: (strategy: MissingStrategy) => void;
  onRemoveDuplicates: () => void;
  onHandleOutliers: (method: OutlierMethod) => void;
  onNormalize: (method: 'standard' | 'minmax') => void;
  onDropColumn: (col: string) => void;
  onResetOriginal: () => void;
  onProceedToBuilder: () => void;
}

export function DatasetView({
  datasets,
  activeDataset,
  onSelectDataset,
  onAddDataset,
  onUpdateDataset,
  onCleanMissing,
  onRemoveDuplicates,
  onHandleOutliers,
  onNormalize,
  onDropColumn,
  onResetOriginal,
  onProceedToBuilder,
}: DatasetViewProps) {
  const fileInputRef = useRef<HTMLInputElement>(null);
  const [subTab, setSubTab] = useState<'table' | 'profile' | 'history'>('table');
  const [isDragging, setIsDragging] = useState(false);
  const [uploadError, setUploadError] = useState<string | null>(null);
  const [search, setSearch] = useState('');
  const [page, setPage] = useState(0);
  const [missingStrategy, setMissingStrategy] = useState<MissingStrategy>('median');
  const [showPasteModal, setShowPasteModal] = useState(false);
  const [pasteText, setPasteText] = useState('');
  const [pasteName, setPasteName] = useState('dataset_incollato.csv');

  const pageSize = 18;

  const profiles = useMemo(() => profileDataset(activeDataset), [activeDataset]);
  const missingCount = useMemo(
    () => countMissingCells(activeDataset.rows, activeDataset.columns),
    [activeDataset],
  );
  const duplicateCount = useMemo(
    () => countDuplicates(activeDataset.rows, activeDataset.columns),
    [activeDataset],
  );
  const outlierTotal = useMemo(
    () => profiles.reduce((acc, p) => acc + (p.outlierCount || 0), 0),
    [profiles],
  );

  const filteredRows = useMemo(() => {
    const q = search.trim().toLowerCase();
    if (!q) return activeDataset.rows;
    return activeDataset.rows.filter((r) =>
      activeDataset.columns.some((c) => String(r[c] ?? '').toLowerCase().includes(q)),
    );
  }, [activeDataset, search]);

  const totalPages = Math.max(1, Math.ceil(filteredRows.length / pageSize));
  const safePage = Math.min(page, totalPages - 1);
  const visibleRows = filteredRows.slice(safePage * pageSize, (safePage + 1) * pageSize);

  const handleFiles = async (fileList: FileList | null) => {
    if (!fileList || fileList.length === 0) return;
    setUploadError(null);
    const file = fileList[0];
    try {
      const text = await file.text();
      const parsed = parseDatasetContent(text, file.name);
      onAddDataset(parsed);
      setPage(0);
    } catch (err) {
      setUploadError(err instanceof Error ? err.message : 'Formato file non supportato o non valido.');
    }
  };

  const handlePasteImport = () => {
    setUploadError(null);
    try {
      const parsed = parseDatasetContent(pasteText, pasteName || 'dataset.csv');
      onAddDataset(parsed);
      setShowPasteModal(false);
      setPasteText('');
      setPage(0);
    } catch (err) {
      setUploadError(err instanceof Error ? err.message : 'Impossibile leggere i dati incollati.');
    }
  };

  const handleExportCSV = () => {
    const csv = exportDatasetToCSV(activeDataset);
    triggerFileDownload(csv, `${activeDataset.name.toLowerCase().replace(/\s+/g, '_')}_pulito.csv`, 'text/csv;charset=utf-8');
  };

  const handleExportJSON = () => {
    triggerFileDownload(
      JSON.stringify(activeDataset.rows, null, 2),
      `${activeDataset.name.toLowerCase().replace(/\s+/g, '_')}_pulito.json`,
      'application/json;charset=utf-8',
    );
  };

  return (
    <div className="space-y-6">
      {/* Header & Dataset Switcher */}
      <div className="flex flex-col lg:flex-row lg:items-end lg:justify-between gap-4 pb-5 border-b border-[#E2E6EC] dark:border-[#1F2937]">
        <div>
          <h1 className="text-xl font-semibold text-[#111827] dark:text-[#F1F5F9] tracking-tight">
            Dataset e pulizia dei dati
          </h1>
          <p className="mt-1 text-xs text-[#6B7280] dark:text-[#94A3B8]">
            Importa file CSV, TSV, JSON o JSONL, correggi valori mancanti, outlier e duplicati prima dell’addestramento.
          </p>
        </div>

        <div className="flex flex-wrap items-center gap-2 shrink-0">
          <InfoTooltip
            title="Esporta dataset CSV"
            description="Scarica la versione corrente (dopo le operazioni di pulizia applicate) in formato CSV standard."
            side="bottom"
          >
            <button
              type="button"
              onClick={handleExportCSV}
              className="inline-flex items-center gap-1.5 px-3 py-2 text-xs font-medium rounded-md border border-[#E2E6EC] dark:border-[#1F2937] bg-white dark:bg-[#111822] text-[#374151] dark:text-[#CBD5E1] hover:bg-[#F8FAFC] dark:hover:bg-[#1E293B] transition-colors cursor-pointer whitespace-nowrap"
            >
              <Download className="w-3.5 h-3.5" />
              Esporta CSV
            </button>
          </InfoTooltip>
          <InfoTooltip
            title="Esporta dataset JSON"
            description="Scarica tutte le righe del dataset pulito come array JSON strutturato."
            side="bottom"
          >
            <button
              type="button"
              onClick={handleExportJSON}
              className="inline-flex items-center gap-1.5 px-3 py-2 text-xs font-medium rounded-md border border-[#E2E6EC] dark:border-[#1F2937] bg-white dark:bg-[#111822] text-[#374151] dark:text-[#CBD5E1] hover:bg-[#F8FAFC] dark:hover:bg-[#1E293B] transition-colors cursor-pointer whitespace-nowrap"
            >
              <Download className="w-3.5 h-3.5" />
              JSON
            </button>
          </InfoTooltip>
          <InfoTooltip
            title="Vai al costruttore modelli"
            description="Apre la pipeline drag-and-drop usando il dataset attivo appena preparato."
            side="bottom"
          >
            <button
              type="button"
              onClick={onProceedToBuilder}
              className="px-4 py-2 text-xs font-medium text-white bg-[#0F766E] hover:bg-[#0D625B] dark:bg-[#0D9488] dark:hover:bg-[#0F766E] rounded-md transition-colors cursor-pointer whitespace-nowrap"
            >
              Vai al training
            </button>
          </InfoTooltip>
        </div>
      </div>

      {/* Upload Dropzone + Dataset Selector */}
      <div className="grid grid-cols-1 xl:grid-cols-3 gap-6">
        <div
          onDragOver={(e) => {
            e.preventDefault();
            setIsDragging(true);
          }}
          onDragLeave={() => setIsDragging(false)}
          onDrop={(e) => {
            e.preventDefault();
            setIsDragging(false);
            handleFiles(e.dataTransfer.files);
          }}
          className={`xl:col-span-2 rounded-lg border-2 border-dashed p-6 transition-colors flex flex-col sm:flex-row sm:items-center sm:justify-between gap-4 ${
            isDragging
              ? 'border-[#0F766E] bg-[#F0FDFA] dark:bg-[#0F766E]/15'
              : 'border-[#CBD5E1] dark:border-[#334155] bg-white dark:bg-[#111822]'
          }`}
        >
          <div className="flex items-start gap-3.5">
            <Upload className="w-5 h-5 text-[#0F766E] dark:text-[#2DD4BF] mt-0.5 shrink-0" />
            <div>
              <div className="text-sm font-medium text-[#111827] dark:text-[#F1F5F9]">
                Trascina qui un dataset per importarlo
              </div>
              <div className="mt-0.5 text-xs text-[#6B7280] dark:text-[#94A3B8]">
                Formati supportati: CSV (virgola o punto e virgola), TSV, JSON e JSONL/NDJSON. Elaborazione interamente locale.
              </div>
              {uploadError && (
                <div className="mt-2 text-xs font-medium text-red-700 dark:text-red-400">
                  {uploadError}
                </div>
              )}
            </div>
          </div>

          <div className="flex items-center gap-2 shrink-0">
            <input
              ref={fileInputRef}
              type="file"
              accept=".csv,.tsv,.json,.jsonl,.ndjson,.txt"
              className="hidden"
              onChange={(e) => handleFiles(e.target.files)}
            />
            <InfoTooltip
              title="Carica file locale"
              description="Apre il selettore di file per importare dataset CSV, TSV, JSON o JSONL elaborati interamente nel browser."
              side="top"
            >
              <button
                type="button"
                onClick={() => fileInputRef.current?.click()}
                className="px-3.5 py-2 text-xs font-medium rounded-md bg-[#111827] dark:bg-[#F1F5F9] text-white dark:text-[#0F172A] hover:opacity-90 transition-opacity cursor-pointer whitespace-nowrap"
              >
                Sfoglia file
              </button>
            </InfoTooltip>
            <InfoTooltip
              title="Incolla dati grezzi"
              description="Apre un pannello dove incollare direttamente righe CSV, TSV o JSON dagli appunti."
              side="top"
            >
              <button
                type="button"
                onClick={() => setShowPasteModal((v) => !v)}
                className="inline-flex items-center gap-1.5 px-3 py-2 text-xs font-medium rounded-md border border-[#E2E6EC] dark:border-[#1F2937] text-[#374151] dark:text-[#CBD5E1] hover:bg-[#F8FAFC] dark:hover:bg-[#1E293B] transition-colors cursor-pointer whitespace-nowrap"
              >
                <FileText className="w-3.5 h-3.5" />
                Incolla dati
              </button>
            </InfoTooltip>
          </div>
        </div>

        {/* Active Dataset & Target Selector */}
        <div className="bg-white dark:bg-[#111822] border border-[#E2E6EC] dark:border-[#1F2937] rounded-lg p-5 space-y-3">
          <div>
            <label htmlFor="ds-select" className="block text-xs font-medium text-[#6B7280] dark:text-[#94A3B8] mb-1">
              Dataset attivo
            </label>
            <select
              id="ds-select"
              value={activeDataset.id}
              onChange={(e) => {
                onSelectDataset(e.target.value);
                setPage(0);
              }}
              className="w-full px-3 py-2 text-xs rounded-md border border-[#D1D5DB] dark:border-[#334155] bg-white dark:bg-[#0F172A] text-[#111827] dark:text-[#F1F5F9] focus:outline-none focus:ring-2 focus:ring-[#0F766E]/40"
            >
              {datasets.map((d) => (
                <option key={d.id} value={d.id}>
                  {d.name} ({d.rows.length} righe)
                </option>
              ))}
            </select>
          </div>

          <div className="grid grid-cols-2 gap-3">
            <div>
              <label htmlFor="target-select" className="block text-xs font-medium text-[#6B7280] dark:text-[#94A3B8] mb-1">
                Colonna target
              </label>
              <select
                id="target-select"
                value={activeDataset.targetColumn}
                onChange={(e) =>
                  onUpdateDataset(
                    { ...activeDataset, targetColumn: e.target.value },
                    `Target impostato su "${e.target.value}"`,
                  )
                }
                className="w-full px-2.5 py-1.5 text-xs rounded-md border border-[#D1D5DB] dark:border-[#334155] bg-white dark:bg-[#0F172A] text-[#111827] dark:text-[#F1F5F9]"
              >
                {activeDataset.columns.map((c) => (
                  <option key={c} value={c}>
                    {c}
                  </option>
                ))}
              </select>
            </div>
            <div>
              <label htmlFor="task-select" className="block text-xs font-medium text-[#6B7280] dark:text-[#94A3B8] mb-1">
                Compito ML
              </label>
              <select
                id="task-select"
                value={activeDataset.taskType}
                onChange={(e) =>
                  onUpdateDataset(
                    { ...activeDataset, taskType: e.target.value as TaskType },
                    `Compito ML impostato su ${e.target.value === 'classification' ? 'Classificazione' : 'Regressione'}`,
                  )
                }
                className="w-full px-2.5 py-1.5 text-xs rounded-md border border-[#D1D5DB] dark:border-[#334155] bg-white dark:bg-[#0F172A] text-[#111827] dark:text-[#F1F5F9]"
              >
                <option value="classification">Classificazione</option>
                <option value="regression">Regressione</option>
              </select>
            </div>
          </div>
        </div>
      </div>

      {/* Paste Raw Data Drawer */}
      {showPasteModal && (
        <div className="bg-white dark:bg-[#111822] border border-[#E2E6EC] dark:border-[#1F2937] rounded-lg p-5 space-y-3">
          <div className="flex items-center justify-between gap-4">
            <h3 className="text-sm font-semibold text-[#111827] dark:text-[#F1F5F9]">
              Incolla dataset CSV, TSV o JSON
            </h3>
            <input
              type="text"
              value={pasteName}
              onChange={(e) => setPasteName(e.target.value)}
              className="px-2.5 py-1 text-xs rounded border border-[#D1D5DB] dark:border-[#334155] bg-white dark:bg-[#0F172A] text-[#111827] dark:text-[#F1F5F9]"
              placeholder="nome_dataset.csv"
            />
          </div>
          <textarea
            value={pasteText}
            onChange={(e) => setPasteText(e.target.value)}
            rows={5}
            placeholder="eta,reddito,punteggio,acquisto&#10;32,42000,7.5,Si&#10;48,68000,4.2,No"
            className="w-full p-3 text-xs font-mono rounded-md border border-[#D1D5DB] dark:border-[#334155] bg-[#F8FAFC] dark:bg-[#0B0F14] text-[#111827] dark:text-[#F1F5F9] focus:outline-none focus:ring-2 focus:ring-[#0F766E]/40"
          />
          <div className="flex items-center justify-end gap-2">
            <button
              type="button"
              onClick={() => setShowPasteModal(false)}
              className="px-3 py-1.5 text-xs font-medium text-[#4B5563] dark:text-[#CBD5E1] hover:underline cursor-pointer"
            >
              Annulla
            </button>
            <button
              type="button"
              onClick={handlePasteImport}
              className="px-4 py-1.5 text-xs font-medium text-white bg-[#0F766E] hover:bg-[#0D625B] rounded-md cursor-pointer"
            >
              Importa dataset
            </button>
          </div>
        </div>
      )}

      {/* Data Quality Metrics Strip */}
      <div className="grid grid-cols-2 sm:grid-cols-5 bg-white dark:bg-[#111822] border border-[#E2E6EC] dark:border-[#1F2937] rounded-lg divide-y sm:divide-y-0 sm:divide-x divide-[#E2E6EC] dark:divide-[#1F2937]">
        <div className="px-4 py-3.5">
          <div className="text-[11px] text-[#6B7280] dark:text-[#94A3B8]">Righe</div>
          <div className="mt-0.5 text-lg font-semibold font-mono tabular-nums text-[#111827] dark:text-[#F1F5F9]">
            {activeDataset.rows.length}
          </div>
        </div>
        <div className="px-4 py-3.5">
          <div className="text-[11px] text-[#6B7280] dark:text-[#94A3B8]">Colonne</div>
          <div className="mt-0.5 text-lg font-semibold font-mono tabular-nums text-[#111827] dark:text-[#F1F5F9]">
            {activeDataset.columns.length}
          </div>
        </div>
        <div className="px-4 py-3.5">
          <div className="text-[11px] text-[#6B7280] dark:text-[#94A3B8]">Celle mancanti</div>
          <div
            className={`mt-0.5 text-lg font-semibold font-mono tabular-nums ${
              missingCount > 0 ? 'text-amber-700 dark:text-amber-400' : 'text-emerald-700 dark:text-emerald-400'
            }`}
          >
            {missingCount}
          </div>
        </div>
        <div className="px-4 py-3.5">
          <div className="text-[11px] text-[#6B7280] dark:text-[#94A3B8]">Duplicati esatti</div>
          <div
            className={`mt-0.5 text-lg font-semibold font-mono tabular-nums ${
              duplicateCount > 0 ? 'text-amber-700 dark:text-amber-400' : 'text-emerald-700 dark:text-emerald-400'
            }`}
          >
            {duplicateCount}
          </div>
        </div>
        <div className="px-4 py-3.5 col-span-2 sm:col-span-1">
          <div className="text-[11px] text-[#6B7280] dark:text-[#94A3B8]">Outlier IQR</div>
          <div
            className={`mt-0.5 text-lg font-semibold font-mono tabular-nums ${
              outlierTotal > 0 ? 'text-amber-700 dark:text-amber-400' : 'text-emerald-700 dark:text-emerald-400'
            }`}
          >
            {outlierTotal}
          </div>
        </div>
      </div>

      {/* Cleaning Pipeline Controls */}
      <div className="bg-white dark:bg-[#111822] border border-[#E2E6EC] dark:border-[#1F2937] rounded-lg p-4 flex flex-wrap items-center justify-between gap-3">
        <div className="flex flex-wrap items-center gap-2">
          <div className="inline-flex items-center border border-[#D1D5DB] dark:border-[#334155] rounded-md overflow-hidden">
            <select
              aria-label="Strategia valori mancanti"
              value={missingStrategy}
              onChange={(e) => setMissingStrategy(e.target.value as MissingStrategy)}
              className="px-2.5 py-1.5 text-xs bg-[#F8FAFC] dark:bg-[#0F172A] text-[#374151] dark:text-[#CBD5E1] border-r border-[#D1D5DB] dark:border-[#334155] focus:outline-none"
            >
              <option value="median">Mediana</option>
              <option value="mean">Media</option>
              <option value="mode">Moda</option>
              <option value="drop">Elimina righe</option>
            </select>
            <InfoTooltip
              title="Correggi valori mancanti"
              description="Sostituisce le celle vuote/NULL con mediana, media o moda della colonna, oppure elimina interamente le righe incomplete."
              side="top"
            >
              <button
                type="button"
                onClick={() => onCleanMissing(missingStrategy)}
                className="px-3 py-1.5 text-xs font-medium bg-white dark:bg-[#111822] text-[#111827] dark:text-[#F1F5F9] hover:bg-[#F0FDFA] dark:hover:bg-[#0F766E]/20 transition-colors cursor-pointer whitespace-nowrap"
              >
                Correggi mancanti
              </button>
            </InfoTooltip>
          </div>

          <InfoTooltip
            title="Rimuovi duplicati esatti"
            description="Individua ed elimina le righe completamente identiche su tutte le colonne per evitare sbilanciamenti durante il training."
            side="top"
          >
            <button
              type="button"
              onClick={onRemoveDuplicates}
              className="px-3 py-1.5 text-xs font-medium rounded-md border border-[#D1D5DB] dark:border-[#334155] bg-white dark:bg-[#111822] text-[#111827] dark:text-[#F1F5F9] hover:bg-[#F0FDFA] dark:hover:bg-[#0F766E]/20 transition-colors cursor-pointer whitespace-nowrap"
            >
              Rimuovi duplicati
            </button>
          </InfoTooltip>
          <InfoTooltip
            title="Clip outlier IQR"
            description="Riporta i valori estremi delle feature numeriche entro i limiti statistici [Q1 − 1.5·IQR, Q3 + 1.5·IQR] senza perdere righe."
            side="top"
          >
            <button
              type="button"
              onClick={() => onHandleOutliers('clip_iqr')}
              className="px-3 py-1.5 text-xs font-medium rounded-md border border-[#D1D5DB] dark:border-[#334155] bg-white dark:bg-[#111822] text-[#111827] dark:text-[#F1F5F9] hover:bg-[#F0FDFA] dark:hover:bg-[#0F766E]/20 transition-colors cursor-pointer whitespace-nowrap"
            >
              Clip outlier IQR
            </button>
          </InfoTooltip>
          <InfoTooltip
            title="Standardizza Z-score"
            description="Trasforma ogni colonna numerica non-target affinché abbia media 0 e deviazione standard 1."
            side="top"
          >
            <button
              type="button"
              onClick={() => onNormalize('standard')}
              className="px-3 py-1.5 text-xs font-medium rounded-md border border-[#D1D5DB] dark:border-[#334155] bg-white dark:bg-[#111822] text-[#111827] dark:text-[#F1F5F9] hover:bg-[#F0FDFA] dark:hover:bg-[#0F766E]/20 transition-colors cursor-pointer whitespace-nowrap"
            >
              Standardizza Z-score
            </button>
          </InfoTooltip>
          <InfoTooltip
            title="Scala Min-Max [0, 1]"
            description="Riscala linearmente ogni colonna numerica non-target tra il valore minimo (0) e massimo (1)."
            side="top"
          >
            <button
              type="button"
              onClick={() => onNormalize('minmax')}
              className="px-3 py-1.5 text-xs font-medium rounded-md border border-[#D1D5DB] dark:border-[#334155] bg-white dark:bg-[#111822] text-[#111827] dark:text-[#F1F5F9] hover:bg-[#F0FDFA] dark:hover:bg-[#0F766E]/20 transition-colors cursor-pointer whitespace-nowrap"
            >
              Scala Min-Max [0,1]
            </button>
          </InfoTooltip>
        </div>

        <InfoTooltip
          title="Ripristina dataset originale"
          description="Annulla tutte le operazioni di pulizia applicate riportando righe e colonne allo stato di importazione iniziale."
          side="top"
        >
          <button
            type="button"
            onClick={onResetOriginal}
            className="inline-flex items-center gap-1.5 px-3 py-1.5 text-xs font-medium text-[#6B7280] dark:text-[#94A3B8] hover:text-[#111827] dark:hover:text-[#F1F5F9] cursor-pointer whitespace-nowrap"
          >
            <RotateCcw className="w-3.5 h-3.5" />
            Ripristina originale
          </button>
        </InfoTooltip>
      </div>

      {/* Sub-navigation Tabs */}
      <div className="flex flex-col sm:flex-row sm:items-center sm:justify-between gap-3">
        <div className="inline-flex items-center gap-1 p-1 bg-[#E5E7EB]/70 dark:bg-[#1E293B] rounded-lg self-start">
          <button
            type="button"
            onClick={() => setSubTab('table')}
            className={`px-3 py-1.5 text-xs font-medium rounded-md transition-colors cursor-pointer whitespace-nowrap ${
              subTab === 'table'
                ? 'bg-white dark:bg-[#0F172A] text-[#111827] dark:text-[#F1F5F9] shadow-sm'
                : 'text-[#4B5563] dark:text-[#94A3B8] hover:text-[#111827] dark:hover:text-[#F1F5F9]'
            }`}
          >
            Tabella dati
          </button>
          <button
            type="button"
            onClick={() => setSubTab('profile')}
            className={`px-3 py-1.5 text-xs font-medium rounded-md transition-colors cursor-pointer whitespace-nowrap ${
              subTab === 'profile'
                ? 'bg-white dark:bg-[#0F172A] text-[#111827] dark:text-[#F1F5F9] shadow-sm'
                : 'text-[#4B5563] dark:text-[#94A3B8] hover:text-[#111827] dark:hover:text-[#F1F5F9]'
            }`}
          >
            Profilo colonne
          </button>
          <button
            type="button"
            onClick={() => setSubTab('history')}
            className={`px-3 py-1.5 text-xs font-medium rounded-md transition-colors cursor-pointer whitespace-nowrap ${
              subTab === 'history'
                ? 'bg-white dark:bg-[#0F172A] text-[#111827] dark:text-[#F1F5F9] shadow-sm'
                : 'text-[#4B5563] dark:text-[#94A3B8] hover:text-[#111827] dark:hover:text-[#F1F5F9]'
            }`}
          >
            Operazioni ({activeDataset.cleaningHistory.length})
          </button>
        </div>

        {subTab === 'table' && (
          <div className="relative w-full sm:w-64">
            <Search className="w-3.5 h-3.5 text-[#6B7280] absolute left-3 top-1/2 -translate-y-1/2 pointer-events-none" />
            <input
              type="text"
              value={search}
              onChange={(e) => {
                setSearch(e.target.value);
                setPage(0);
              }}
              placeholder="Cerca nel dataset..."
              className="w-full pl-8 pr-3 py-1.5 text-xs rounded-md border border-[#D1D5DB] dark:border-[#334155] bg-white dark:bg-[#111822] text-[#111827] dark:text-[#F1F5F9] focus:outline-none focus:ring-2 focus:ring-[#0F766E]/40"
            />
          </div>
        )}
      </div>

      {/* Data Table View */}
      {subTab === 'table' && (
        <div className="bg-white dark:bg-[#111822] border border-[#E2E6EC] dark:border-[#1F2937] rounded-lg overflow-hidden">
          <div className="overflow-x-auto">
            <table className="w-full text-left border-collapse">
              <thead>
                <tr className="border-b border-[#E2E6EC] dark:border-[#1F2937] bg-[#F8FAFC] dark:bg-[#0D131C] text-xs font-medium text-[#4B5563] dark:text-[#94A3B8]">
                  <th className="py-2.5 px-3 text-right w-12 font-mono">#</th>
                  {activeDataset.columns.map((col) => {
                    const isTarget = col === activeDataset.targetColumn;
                    return (
                      <th key={col} className="py-2.5 px-3 whitespace-nowrap">
                        <div className="flex items-center justify-between gap-2">
                          <span className={isTarget ? 'text-[#0F766E] dark:text-[#2DD4BF] font-semibold' : ''}>
                            {col}
                            {isTarget ? ' (target)' : ''}
                          </span>
                          {activeDataset.columns.length > 2 && !isTarget && (
                            <button
                              type="button"
                              onClick={() => onDropColumn(col)}
                              title={`Elimina colonna ${col}`}
                              className="text-[#9CA3AF] hover:text-red-600 dark:hover:text-red-400 transition-colors cursor-pointer"
                            >
                              <Trash2 className="w-3 h-3" />
                            </button>
                          )}
                        </div>
                      </th>
                    );
                  })}
                </tr>
              </thead>
              <tbody className="divide-y divide-[#E2E6EC] dark:divide-[#1F2937] text-xs">
                {visibleRows.map((row, idx) => (
                  <tr key={safePage * pageSize + idx} className="hover:bg-[#F8FAFC] dark:hover:bg-[#161F2C]">
                    <td className="py-2 px-3 text-right font-mono tabular-nums text-[#9CA3AF]">
                      {safePage * pageSize + idx + 1}
                    </td>
                    {activeDataset.columns.map((col) => {
                      const val = row[col];
                      const isMissing = val === null || val === undefined || val === '';
                      const isNum = typeof val === 'number';
                      return (
                        <td
                          key={col}
                          className={`py-2 px-3 whitespace-nowrap ${
                            isMissing
                              ? 'bg-amber-50/80 dark:bg-amber-950/30 text-amber-700 dark:text-amber-400 font-mono'
                              : isNum
                                ? 'font-mono tabular-nums text-[#111827] dark:text-[#E2E8F0]'
                                : 'text-[#374151] dark:text-[#CBD5E1]'
                          }`}
                        >
                          {isMissing ? 'NULL' : String(val)}
                        </td>
                      );
                    })}
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
          <div className="px-4 py-3 border-t border-[#E2E6EC] dark:border-[#1F2937] flex items-center justify-between text-xs text-[#6B7280] dark:text-[#94A3B8]">
            <span className="tabular-nums">
              Visualizzate {visibleRows.length} di {filteredRows.length} righe
            </span>
            <div className="flex items-center gap-2">
              <button
                type="button"
                disabled={safePage === 0}
                onClick={() => setPage((p) => Math.max(0, p - 1))}
                className="px-2.5 py-1 rounded border border-[#D1D5DB] dark:border-[#334155] disabled:opacity-40 cursor-pointer"
              >
                Prec
              </button>
              <span className="font-mono tabular-nums">
                {safePage + 1} / {totalPages}
              </span>
              <button
                type="button"
                disabled={safePage + 1 >= totalPages}
                onClick={() => setPage((p) => Math.min(totalPages - 1, p + 1))}
                className="px-2.5 py-1 rounded border border-[#D1D5DB] dark:border-[#334155] disabled:opacity-40 cursor-pointer"
              >
                Succ
              </button>
            </div>
          </div>
        </div>
      )}

      {/* Column Profile View */}
      {subTab === 'profile' && (
        <div className="grid grid-cols-1 md:grid-cols-2 xl:grid-cols-3 gap-5">
          {profiles.map((prof) => (
            <div
              key={prof.name}
              className="bg-white dark:bg-[#111822] border border-[#E2E6EC] dark:border-[#1F2937] rounded-lg p-5 flex flex-col justify-between"
            >
              <div>
                <div className="flex items-baseline justify-between gap-2">
                  <h3 className="text-sm font-semibold font-mono text-[#111827] dark:text-[#F1F5F9] truncate">
                    {prof.name}
                  </h3>
                  <span className="text-[11px] text-[#6B7280] dark:text-[#94A3B8] shrink-0">
                    {prof.type === 'numeric' ? 'Numerica' : prof.type === 'boolean' ? 'Booleana' : 'Categorica'}
                  </span>
                </div>
                <div className="mt-1 text-xs text-[#6B7280] dark:text-[#94A3B8] tabular-nums">
                  Unici: {prof.uniqueCount}
                  <span className="mx-1.5" aria-hidden="true">·</span>
                  Mancanti: {prof.missingCount}
                  {prof.type === 'numeric' && (
                    <>
                      <span className="mx-1.5" aria-hidden="true">·</span>
                      Outlier: {prof.outlierCount ?? 0}
                    </>
                  )}
                </div>

                {prof.type === 'numeric' && (
                  <div className="mt-3 grid grid-cols-3 gap-2 text-xs tabular-nums">
                    <div>
                      <div className="text-[10px] text-[#6B7280] dark:text-[#94A3B8]">Media</div>
                      <div className="font-mono text-[#111827] dark:text-[#F1F5F9]">{prof.mean}</div>
                    </div>
                    <div>
                      <div className="text-[10px] text-[#6B7280] dark:text-[#94A3B8]">Mediana</div>
                      <div className="font-mono text-[#111827] dark:text-[#F1F5F9]">{prof.median}</div>
                    </div>
                    <div>
                      <div className="text-[10px] text-[#6B7280] dark:text-[#94A3B8]">Std</div>
                      <div className="font-mono text-[#111827] dark:text-[#F1F5F9]">{prof.std}</div>
                    </div>
                  </div>
                )}
              </div>

              <div className="mt-4">
                {prof.type === 'numeric' && prof.histogram ? (
                  <div className="h-28 w-full">
                    <ResponsiveContainer width="100%" height="100%">
                      <BarChart data={prof.histogram} margin={{ top: 4, right: 2, left: -24, bottom: 0 }}>
                        <CartesianGrid strokeDasharray="2 2" stroke="rgba(148,163,184,0.16)" vertical={false} />
                        <XAxis dataKey="bin" tick={{ fontSize: 10, fill: '#64748B' }} axisLine={false} tickLine={false} />
                        <YAxis tick={{ fontSize: 10, fill: '#64748B' }} axisLine={false} tickLine={false} />
                        <Tooltip
                          contentStyle={{
                            backgroundColor: '#0F172A',
                            border: '1px solid #334155',
                            borderRadius: '6px',
                            fontSize: '11px',
                            color: '#F1F5F9',
                          }}
                        />
                        <Bar dataKey="count" name="Frequenza" fill="#0F766E" radius={[2, 2, 0, 0]} />
                      </BarChart>
                    </ResponsiveContainer>
                  </div>
                ) : (
                  <div className="space-y-1.5">
                    {prof.topValues.slice(0, 4).map((tv) => {
                      const pct = Math.round((tv.count / Math.max(1, prof.totalCount)) * 100);
                      return (
                        <div key={tv.value} className="text-xs">
                          <div className="flex justify-between text-[#374151] dark:text-[#CBD5E1] tabular-nums">
                            <span className="truncate">{tv.value}</span>
                            <span className="font-mono">{pct}%</span>
                          </div>
                          <div className="mt-0.5 h-1.5 w-full bg-[#E5E7EB] dark:bg-[#1E293B] rounded overflow-hidden">
                            <div className="h-full bg-[#0F766E]" style={{ width: `${pct}%` }} />
                          </div>
                        </div>
                      );
                    })}
                  </div>
                )}
              </div>
            </div>
          ))}
        </div>
      )}

      {/* Cleaning Operations History */}
      {subTab === 'history' && (
        <div className="bg-white dark:bg-[#111822] border border-[#E2E6EC] dark:border-[#1F2937] rounded-lg divide-y divide-[#E2E6EC] dark:divide-[#1F2937]">
          {activeDataset.cleaningHistory.length === 0 ? (
            <div className="p-10 text-center text-xs text-[#6B7280] dark:text-[#94A3B8]">
              Nessuna operazione di pulizia applicata. Usa la barra strumenti sopra per correggere valori mancanti, duplicati o outlier.
            </div>
          ) : (
            activeDataset.cleaningHistory.map((action) => (
              <div key={action.id} className="px-5 py-3.5 flex items-center justify-between gap-4 text-xs">
                <div className="flex items-start gap-3">
                  <CheckCircle2 className="w-4 h-4 text-emerald-600 dark:text-emerald-400 shrink-0 mt-0.5" />
                  <div>
                    <div className="font-medium text-[#111827] dark:text-[#F1F5F9]">
                      {action.operation}
                    </div>
                    <div className="text-[#6B7280] dark:text-[#94A3B8] mt-0.5">{action.details}</div>
                  </div>
                </div>
                <span className="font-mono tabular-nums text-[#6B7280] dark:text-[#94A3B8] shrink-0">
                  {action.timestamp}
                </span>
              </div>
            ))
          )}
        </div>
      )}
    </div>
  );
}
