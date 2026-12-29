import { useEffect, useMemo, useState } from 'react';
import { Play, RefreshCw, ArrowRight } from 'lucide-react';
import type {
  DataRow,
  Dataset,
  DecisionTreeNode,
  TrainedModelArtifact,
} from '../types/ml';
import { inferColumnType } from '../lib/datasetUtils';
import { predictSingleRow } from '../lib/mlEngine';
import { InfoTooltip } from './InfoTooltip';

interface ModelGraphViewProps {
  models: TrainedModelArtifact[];
  activeModel: TrainedModelArtifact | null;
  datasets: Dataset[];
  onSelectModel: (id: string) => void;
  onNavigateBuilder: () => void;
  onLogPrediction: (msg: string) => void;
}

const ARCH_EXPLANATION: Record<string, { short: string; how: string }> = {
  mlp: {
    short: 'Rete Neurale Multistrato (MLP)',
    how: 'I segnali di ingresso attraversano strati nascosti completamente connessi con funzione di attivazione non lineare per catturare relazioni complesse.',
  },
  logistic_regression: {
    short: 'Regressione Logistica / Softmax',
    how: 'Ogni feature contribuisce linearmente tramite un peso appreso al punteggio di ciascuna classe; la funzione Softmax converte i logit in probabilità.',
  },
  linear_regression: {
    short: 'Regressione Lineare Ridge',
    how: 'Combina linearmente le feature scalate con regolarizzazione L2 per produrre la stima continua finale.',
  },
  random_forest: {
    short: 'Ensemble Random Forest',
    how: 'Ogni albero CART valuta soglie binarie sulle feature e produce un voto; l’uscita finale è la media o la maggioranza pesata di tutti gli alberi.',
  },
  knn: {
    short: 'K-Nearest Neighbors (KNN)',
    how: 'Calcola la distanza euclidea dal punto di ingresso rispetto ai campioni di training memorizzati e aggrega i K vicini più prossimi.',
  },
  rnn_vanilla: {
    short: 'RNN Vanilla (Elman)',
    how: 'Elabora la sequenza passo dopo passo aggiornando uno stato nascosto ricorrente h_t con attivazione tanh.',
  },
  lstm: {
    short: 'LSTM (Long Short-Term Memory)',
    how: 'Usa quattro porte (forget, input, candidate, output) e una cella di memoria c_t per preservare dipendenze lungo i passi temporali.',
  },
  gru: {
    short: 'GRU (Gated Recurrent Unit)',
    how: 'Combina la memoria storica e il nuovo ingresso con due porte compatte: update (z_t) e reset (r_t).',
  },
  bilstm: {
    short: 'Bi-LSTM Bidirezionale',
    how: 'Due reti LSTM indipendenti leggono la sequenza avanti e indietro; gli stati finali vengono concatenati nel layer di uscita.',
  },
  stacked_lstm: {
    short: 'Stacked LSTM (2 Layer)',
    how: 'Due strati LSTM impilati in profondità: il primo estrae sequenze astratte che alimentano il secondo prima della testa decisionale.',
  },
};

function weightColor(w: number, maxAbs: number): string {
  const norm = maxAbs > 0 ? Math.min(1, Math.abs(w) / maxAbs) : 0.2;
  const alpha = (0.18 + norm * 0.72).toFixed(2);
  return w >= 0 ? `rgba(15, 118, 110, ${alpha})` : `rgba(220, 38, 38, ${alpha})`;
}

export function ModelGraphView({
  models,
  activeModel,
  datasets,
  onSelectModel,
  onNavigateBuilder,
  onLogPrediction,
}: ModelGraphViewProps) {
  const [inputRow, setInputRow] = useState<DataRow>({});
  const [prediction, setPrediction] = useState<{
    label: string;
    confidence?: number;
    probabilities?: { label: string; prob: number }[];
    latencyMs: number;
  } | null>(null);
  const [pulseSeq, setPulseSeq] = useState(0);
  const [selectedTreeIdx, setSelectedTreeIdx] = useState(0);

  const matchingDataset = useMemo(
    () => datasets.find((d) => d.id === activeModel?.datasetId) ?? datasets[0] ?? null,
    [datasets, activeModel],
  );

  // Pre-fill prediction inputs with a real valid row when switching model
  useEffect(() => {
    if (!activeModel || !matchingDataset) return;
    const valid =
      matchingDataset.rows.find((r) =>
        activeModel.config.featureColumns.every((c) => r[c] !== null && r[c] !== undefined),
      ) ?? matchingDataset.rows[0];
    if (valid) {
      const next: DataRow = {};
      activeModel.config.featureColumns.forEach((c) => {
        next[c] = valid[c] ?? '';
      });
      setInputRow(next);
      setPrediction(null);
      setSelectedTreeIdx(0);
    }
  }, [activeModel?.id, matchingDataset?.id]);

  const handleLoadRandomSample = () => {
    if (!activeModel || !matchingDataset || matchingDataset.rows.length === 0) return;
    const idx = Math.floor(Math.random() * matchingDataset.rows.length);
    const sample = matchingDataset.rows[idx];
    const next: DataRow = {};
    activeModel.config.featureColumns.forEach((c) => {
      next[c] = sample[c] ?? '';
    });
    setInputRow(next);
    setPrediction(null);
  };

  const handlePredict = () => {
    if (!activeModel) return;
    const res = predictSingleRow(activeModel, inputRow);
    setPrediction(res);
    setPulseSeq((s) => s + 1);
    onLogPrediction(
      `Previsione da Grafo Modello (${activeModel.name}): "${res.label}" in ${res.latencyMs.toFixed(3)} ms`,
    );
  };

  if (!activeModel || !matchingDataset) {
    return (
      <div className="bg-white dark:bg-[#111822] border border-[#E2E6EC] dark:border-[#1F2937] rounded-lg p-12 text-center max-w-2xl mx-auto mt-10">
        <h2 className="text-xl font-semibold text-[#111827] dark:text-[#F1F5F9]">
          Nessun modello disponibile per il grafico
        </h2>
        <p className="mt-2 text-sm text-[#4B5563] dark:text-[#94A3B8]">
          Addestra almeno un modello nel costruttore per visualizzarne la topologia interna (ingressi, strati, uscite) ed eseguire previsioni interattive.
        </p>
        <button
          type="button"
          onClick={onNavigateBuilder}
          className="mt-6 px-5 py-2.5 text-sm font-medium text-white bg-[#0F766E] hover:bg-[#0D625B] rounded-md transition-colors cursor-pointer"
        >
          Apri costruttore modelli
        </button>
      </div>
    );
  }

  const archInfo = ARCH_EXPLANATION[activeModel.config.architecture] ?? {
    short: activeModel.name,
    how: 'Flusso dai dati in ingresso al modello predittivo fino alla stima finale.',
  };
  const inputs = activeModel.featureSpecs.map((f) => f.encodedName);
  const outputs =
    activeModel.config.taskType === 'classification' && activeModel.targetClasses
      ? activeModel.targetClasses
      : [activeModel.config.targetColumn];
  const activeOutputLabel = prediction?.label ?? null;

  return (
    <div className="space-y-6">
      {/* Header & Model Switcher */}
      <div className="flex flex-col lg:flex-row lg:items-center lg:justify-between gap-4 pb-5 border-b border-[#E2E6EC] dark:border-[#1F2937]">
        <div>
          <h1 className="text-xl font-semibold text-[#111827] dark:text-[#F1F5F9] tracking-tight">
            Grafo del modello e previsione dal vivo
          </h1>
          <p className="mt-1 text-xs text-[#6B7280] dark:text-[#94A3B8]">
            {archInfo.short}
            <span className="mx-2" aria-hidden="true">·</span>
            Ingressi: {inputs.length}
            <span className="mx-2" aria-hidden="true">·</span>
            Uscite: {outputs.length}
            <span className="mx-2" aria-hidden="true">·</span>
            Punteggio: {(activeModel.metrics.primaryScore * 100).toFixed(1)}%
          </p>
        </div>

        <div className="flex flex-wrap items-center gap-2.5 shrink-0">
          <InfoTooltip
            title="Cambia modello visualizzato"
            description="Seleziona uno qualsiasi dei modelli salvati nel registro locale per ispezionarne architettura, pesi e previsioni."
            side="bottom"
          >
            <select
              aria-label="Seleziona modello"
              value={activeModel.id}
              onChange={(e) => onSelectModel(e.target.value)}
              className="px-3 py-2 text-xs rounded-md border border-[#D1D5DB] dark:border-[#334155] bg-white dark:bg-[#111822] text-[#111827] dark:text-[#F1F5F9] max-w-[260px]"
            >
              {models.map((m) => (
                <option key={m.id} value={m.id}>
                  {m.name} ({(m.metrics.primaryScore * 100).toFixed(1)}%)
                </option>
              ))}
            </select>
          </InfoTooltip>

          <InfoTooltip
            title="Esegui previsione reale"
            description="Invia i valori inseriti sotto attraverso i pesi reali del modello selezionato, evidenzia il percorso di uscita sul grafo e misura la latenza in ms."
            side="bottom"
          >
            <button
              type="button"
              onClick={handlePredict}
              className="inline-flex items-center gap-2 px-4 py-2 text-xs font-medium text-white bg-[#0F766E] hover:bg-[#0D625B] dark:bg-[#0D9488] dark:hover:bg-[#0F766E] rounded-md transition-colors cursor-pointer whitespace-nowrap"
            >
              <Play className="w-3.5 h-3.5" />
              Fai previsione
            </button>
          </InfoTooltip>
        </div>
      </div>

      {/* Main Architecture Graph Canvas */}
      <section className="bg-white dark:bg-[#111822] border border-[#E2E6EC] dark:border-[#1F2937] rounded-lg overflow-hidden">
        <div className="px-5 py-3.5 border-b border-[#E2E6EC] dark:border-[#1F2937] flex flex-wrap items-center justify-between gap-3">
          <div>
            <h2 className="text-sm font-semibold text-[#111827] dark:text-[#F1F5F9]">
              Topologia: Ingressi → Modello → Uscite
            </h2>
            <p className="text-xs text-[#6B7280] dark:text-[#94A3B8] mt-0.5 max-w-3xl">
              {archInfo.how}
            </p>
          </div>
          <div className="flex items-center gap-4 text-[11px] text-[#6B7280] dark:text-[#94A3B8] shrink-0">
            <span className="inline-flex items-center gap-1.5">
              <span className="w-3 h-0.5 bg-[#0F766E]" aria-hidden="true" />
              Peso positivo
            </span>
            <span className="inline-flex items-center gap-1.5">
              <span className="w-3 h-0.5 bg-[#DC2626]" aria-hidden="true" />
              Peso negativo
            </span>
            {activeModel.weights.kind === 'forest' && activeModel.weights.trees.length > 1 && (
              <InfoTooltip
                title="Albero dell'ensemble"
                description="Scegli quale albero decisionale CART ispezionare all'interno del Random Forest."
                side="bottom"
              >
                <select
                  aria-label="Seleziona albero Random Forest"
                  value={selectedTreeIdx}
                  onChange={(e) => setSelectedTreeIdx(Number(e.target.value))}
                  className="px-2 py-1 text-[11px] font-mono rounded border border-[#D1D5DB] dark:border-[#334155] bg-white dark:bg-[#0F172A] text-[#111827] dark:text-[#F1F5F9]"
                >
                  {activeModel.weights.trees.map((_, i) => (
                    <option key={i} value={i}>
                      Albero {i + 1} / {(activeModel.weights as { kind: 'forest'; trees: DecisionTreeNode[] }).trees.length}
                    </option>
                  ))}
                </select>
              </InfoTooltip>
            )}
          </div>
        </div>

        <div className="p-4 sm:p-6 overflow-x-auto bg-[#FAFBFC] dark:bg-[#0C1119]">
          <ModelSvgDiagram
            key={`${activeModel.id}-${pulseSeq}-${selectedTreeIdx}`}
            model={activeModel}
            inputRow={inputRow}
            outputs={outputs}
            activeOutputLabel={activeOutputLabel}
            probabilities={prediction?.probabilities}
            selectedTreeIdx={selectedTreeIdx}
          />
        </div>
      </section>

      {/* Interactive Prediction Inputs + Result Card */}
      <div className="grid grid-cols-1 xl:grid-cols-12 gap-6">
        <section className="xl:col-span-8 bg-white dark:bg-[#111822] border border-[#E2E6EC] dark:border-[#1F2937] rounded-lg p-5 space-y-4">
          <div className="flex flex-wrap items-center justify-between gap-3">
            <div>
              <h2 className="text-sm font-semibold text-[#111827] dark:text-[#F1F5F9]">
                Valori in ingresso per la previsione
              </h2>
              <p className="text-xs text-[#6B7280] dark:text-[#94A3B8]">
                Modifica le feature del caso in ingresso e premi «Fai previsione col modello».
              </p>
            </div>
            <InfoTooltip
              title="Carica campione casuale"
              description="Estrae una riga reale dal dataset associato al modello e popola automaticamente tutti gli ingressi."
              side="top"
            >
              <button
                type="button"
                onClick={handleLoadRandomSample}
                className="inline-flex items-center gap-1.5 px-3 py-1.5 text-xs font-medium rounded-md border border-[#D1D5DB] dark:border-[#334155] text-[#374151] dark:text-[#CBD5E1] hover:bg-[#F8FAFC] dark:hover:bg-[#1E293B] cursor-pointer whitespace-nowrap"
              >
                <RefreshCw className="w-3.5 h-3.5" />
                Campione casuale
              </button>
            </InfoTooltip>
          </div>

          <div className="grid grid-cols-1 sm:grid-cols-2 md:grid-cols-3 gap-3.5">
            {activeModel.config.featureColumns.map((col) => {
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
                      value={String(inputRow[col] ?? uniqueVals[0])}
                      onChange={(e) => setInputRow((prev) => ({ ...prev, [col]: e.target.value }))}
                      className="w-full px-2.5 py-2 text-xs rounded-md border border-[#D1D5DB] dark:border-[#334155] bg-white dark:bg-[#0F172A] text-[#111827] dark:text-[#F1F5F9]"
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
                      value={inputRow[col] === null || inputRow[col] === undefined ? '' : String(inputRow[col])}
                      onChange={(e) =>
                        setInputRow((prev) => ({
                          ...prev,
                          [col]: e.target.value === '' ? null : Number(e.target.value),
                        }))
                      }
                      className="w-full px-2.5 py-2 text-xs font-mono tabular-nums rounded-md border border-[#D1D5DB] dark:border-[#334155] bg-white dark:bg-[#0F172A] text-[#111827] dark:text-[#F1F5F9]"
                    />
                  )}
                </div>
              );
            })}
          </div>

          <div className="pt-2 flex justify-end">
            <InfoTooltip
              title="Calcola output del modello"
              description="Esegue il forward pass reale sulle feature impostate, aggiorna il grafo sopra evidenziando l'uscita scelta e registra l'operazione nei log."
              hint="Esecuzione locale immediata"
              side="top"
            >
              <button
                type="button"
                onClick={handlePredict}
                className="inline-flex items-center gap-2 px-5 py-2.5 text-sm font-medium text-white bg-[#0F766E] hover:bg-[#0D625B] dark:bg-[#0D9488] dark:hover:bg-[#0F766E] rounded-md transition-colors cursor-pointer whitespace-nowrap"
              >
                <Play className="w-4 h-4" />
                Fai previsione col modello
              </button>
            </InfoTooltip>
          </div>
        </section>

        {/* Output Result Panel */}
        <section className="xl:col-span-4 bg-white dark:bg-[#111822] border border-[#E2E6EC] dark:border-[#1F2937] rounded-lg p-5 flex flex-col justify-between">
          <div>
            <h2 className="text-sm font-semibold text-[#111827] dark:text-[#F1F5F9]">
              Uscita e stima calcolata
            </h2>
            <p className="text-xs text-[#6B7280] dark:text-[#94A3B8] mt-0.5">
              Target: <span className="font-mono text-[#111827] dark:text-[#F1F5F9]">{activeModel.config.targetColumn}</span>
            </p>

            {prediction ? (
              <div className="mt-5 space-y-4">
                <div>
                  <div className="text-[11px] text-[#6B7280] dark:text-[#94A3B8]">
                    Valore previsto
                  </div>
                  <div className="mt-1 text-3xl font-semibold font-mono text-[#0F766E] dark:text-[#2DD4BF]">
                    {prediction.label}
                  </div>
                  <div className="mt-1 text-xs text-[#6B7280] dark:text-[#94A3B8] tabular-nums">
                    Latenza: {prediction.latencyMs.toFixed(3)} ms
                    {prediction.confidence !== undefined && (
                      <>
                        <span className="mx-1.5" aria-hidden="true">·</span>
                        Confidenza: {prediction.confidence.toFixed(1)}%
                      </>
                    )}
                  </div>
                </div>

                {prediction.probabilities && (
                  <div className="space-y-2 pt-3 border-t border-[#E2E6EC] dark:border-[#1F2937]">
                    {prediction.probabilities.map((p) => (
                      <div key={p.label} className="text-xs">
                        <div className="flex justify-between tabular-nums">
                          <span className="font-mono text-[#111827] dark:text-[#F1F5F9]">{p.label}</span>
                          <span className="font-mono text-[#4B5563] dark:text-[#CBD5E1]">{p.prob.toFixed(1)}%</span>
                        </div>
                        <div className="mt-1 h-1.5 w-full bg-[#E5E7EB] dark:bg-[#1E293B] rounded overflow-hidden">
                          <div
                            className="h-full bg-[#0F766E] transition-all duration-200"
                            style={{ width: `${p.prob}%` }}
                          />
                        </div>
                      </div>
                    ))}
                  </div>
                )}
              </div>
            ) : (
              <div className="mt-8 py-8 px-4 rounded-md bg-[#F8FAFC] dark:bg-[#0D131C] border border-dashed border-[#CBD5E1] dark:border-[#334155] text-center text-xs text-[#6B7280] dark:text-[#94A3B8]">
                Premi <span className="font-medium text-[#111827] dark:text-[#F1F5F9]">Fai previsione col modello</span> per calcolare l’output e vedere il flusso evidenziato nel grafo.
              </div>
            )}
          </div>

          <div className="mt-5 pt-4 border-t border-[#E2E6EC] dark:border-[#1F2937] text-[11px] text-[#6B7280] dark:text-[#94A3B8] flex items-center justify-between gap-2">
            <span className="inline-flex items-center gap-1">
              Flusso: Input
              <ArrowRight className="w-3 h-3" />
              {activeModel.config.architecture.toUpperCase()}
              <ArrowRight className="w-3 h-3" />
              Output
            </span>
            <span className="font-mono tabular-nums">{activeModel.config.accelerator.toUpperCase()}</span>
          </div>
        </section>
      </div>
    </div>
  );
}

// ---------- Tailored SVG Topology Renderer per Model Family ----------

function ModelSvgDiagram({
  model,
  inputRow,
  outputs,
  activeOutputLabel,
  probabilities,
  selectedTreeIdx,
}: {
  model: TrainedModelArtifact;
  inputRow: DataRow;
  outputs: string[];
  activeOutputLabel: string | null;
  probabilities?: { label: string; prob: number }[];
  selectedTreeIdx: number;
}) {
  const weights = model.weights;
  const maxInputs = Math.min(8, model.featureSpecs.length);
  const visibleSpecs = model.featureSpecs.slice(0, maxInputs);
  const hiddenCountExtra = Math.max(0, model.featureSpecs.length - maxInputs);

  const inputValueText = (sourceCol: string) => {
    const v = inputRow[sourceCol];
    if (v === null || v === undefined || v === '') return '—';
    const s = String(v);
    return s.length > 8 ? `${s.slice(0, 7)}…` : s;
  };

  // 1. RANDOM FOREST TREE DIAGRAM
  if (weights.kind === 'forest') {
    const tree = weights.trees[Math.min(selectedTreeIdx, weights.trees.length - 1)];
    const nodes: { id: number; node: DecisionTreeNode; x: number; y: number; depth: number; parentId?: number; branch?: string }[] = [];
    const width = 920;
    const levelH = 82;

    const traverse = (n: DecisionTreeNode, x: number, span: number, depth: number, parentId?: number, branch?: string) => {
      if (depth > 3) return;
      const id = nodes.length;
      nodes.push({ id, node: n, x, y: 42 + depth * levelH, depth, parentId, branch });
      if (!n.leaf && n.left && n.right && depth < 3) {
        traverse(n.left, x - span / 2, span / 2, depth + 1, id, '≤');
        traverse(n.right, x + span / 2, span / 2, depth + 1, id, '>');
      }
    };
    traverse(tree, width / 2, 420, 0);
    const maxY = Math.max(...nodes.map((n) => n.y)) + 90;

    return (
      <svg viewBox={`0 0 ${width} ${maxY}`} className="w-full min-w-[720px] h-auto">
        {nodes.map((nd) => {
          if (nd.parentId === undefined) return null;
          const p = nodes[nd.parentId];
          return (
            <g key={`e-${nd.id}`}>
              <line x1={p.x} y1={p.y + 18} x2={nd.x} y2={nd.y - 18} stroke="rgba(100,116,139,0.45)" strokeWidth={1.5} />
              <text
                x={(p.x + nd.x) / 2 + (nd.branch === '≤' ? -10 : 10)}
                y={(p.y + nd.y) / 2}
                fontSize={10}
                fill="#64748B"
                textAnchor="middle"
                fontFamily="JetBrains Mono, monospace"
              >
                {nd.branch}
              </text>
            </g>
          );
        })}
        {nodes.map((nd) => {
          const isLeaf = nd.node.leaf || nd.depth === 3;
          const featName =
            nd.node.featureIndex !== undefined
              ? model.featureSpecs[nd.node.featureIndex]?.encodedName ?? `f${nd.node.featureIndex}`
              : '';
          const shortFeat = featName.length > 14 ? `${featName.slice(0, 13)}…` : featName;
          const leafVal = nd.node.value
            ? model.config.taskType === 'classification'
              ? `${outputs[nd.node.value.indexOf(Math.max(...nd.node.value))] ?? ''}`
              : nd.node.value[0].toFixed(1)
            : '';

          return (
            <g key={`n-${nd.id}`} transform={`translate(${nd.x}, ${nd.y})`}>
              <rect
                x={-68}
                y={-18}
                width={136}
                height={36}
                rx={6}
                fill={isLeaf ? (activeOutputLabel && leafVal === activeOutputLabel ? '#0F766E' : '#F0FDFA') : '#FFFFFF'}
                stroke={isLeaf ? '#0F766E' : '#CBD5E1'}
                strokeWidth={1.25}
              />
              <text
                textAnchor="middle"
                y={-2}
                fontSize={10}
                fontWeight={600}
                fill={isLeaf && activeOutputLabel && leafVal === activeOutputLabel ? '#FFFFFF' : '#0F172A'}
                fontFamily="JetBrains Mono, monospace"
              >
                {isLeaf ? (leafVal || 'Foglia') : shortFeat}
              </text>
              <text
                textAnchor="middle"
                y={11}
                fontSize={9}
                fill={isLeaf && activeOutputLabel && leafVal === activeOutputLabel ? '#CCFBF1' : '#64748B'}
                fontFamily="JetBrains Mono, monospace"
              >
                {isLeaf ? `Foglia · Albero ${selectedTreeIdx + 1}` : `soglia ${nd.node.threshold?.toFixed(2) ?? '0'}`}
              </text>
            </g>
          );
        })}
        <text x={width / 2} y={maxY - 18} textAnchor="middle" fontSize={11} fill="#64748B">
          {`Ensemble: ${weights.trees.length} alberi CART · Uscita stimata: ${activeOutputLabel ?? 'in attesa di previsione'}`}
        </text>
      </svg>
    );
  }

  // 2. RECURRENT ARCHITECTURES (RNN Vanilla, LSTM, GRU, Bi-LSTM, Stacked LSTM)
  if (
    weights.kind === 'rnn_vanilla' ||
    weights.kind === 'lstm' ||
    weights.kind === 'gru' ||
    weights.kind === 'bilstm' ||
    weights.kind === 'stacked_lstm'
  ) {
    const seqLen = weights.seqLen;
    const width = 940;
    const height = weights.kind === 'bilstm' || weights.kind === 'stacked_lstm' ? 350 : 280;
    const startX = 165;
    const stepGap = seqLen > 1 ? Math.min(130, 500 / (seqLen - 1)) : 120;
    const outX = width - 135;

    const gateLabel =
      weights.kind === 'lstm' || weights.kind === 'bilstm' || weights.kind === 'stacked_lstm'
        ? 'f · i · c̃ · o'
        : weights.kind === 'gru'
          ? 'z · r · h̃'
          : 'tanh';
    const cellTitle =
      weights.kind === 'rnn_vanilla'
        ? 'RNN'
        : weights.kind === 'gru'
          ? 'GRU'
          : 'LSTM';

    const row1Y = weights.kind === 'bilstm' || weights.kind === 'stacked_lstm' ? 120 : 145;
    const row2Y = 232;

    return (
      <svg viewBox={`0 0 ${width} ${height}`} className="w-full min-w-[740px] h-auto">
        <defs>
          <marker id="arrTeal" markerWidth="7" markerHeight="7" refX="6" refY="3.5" orient="auto">
            <polygon points="0 0, 7 3.5, 0 7" fill="#0F766E" />
          </marker>
          <marker id="arrMuted" markerWidth="7" markerHeight="7" refX="6" refY="3.5" orient="auto">
            <polygon points="0 0, 7 3.5, 0 7" fill="#64748B" />
          </marker>
        </defs>

        {/* Zone Headers */}
        <text x={startX + ((seqLen - 1) * stepGap) / 2} y={24} textAnchor="middle" fontSize={11} fontWeight={600} fill="#64748B">
          {`SEQUENZA UNROLLED (${seqLen} PASSI · ${weights.hiddenSize} UNITÀ · ${gateLabel})`}
        </text>
        <text x={outX} y={24} textAnchor="middle" fontSize={11} fontWeight={600} fill="#64748B">
          USCITE
        </text>

        {/* Time steps */}
        {Array.from({ length: seqLen }).map((_, t) => {
          const cx = startX + t * stepGap;
          const stepFeatures = model.featureSpecs
            .slice(t * weights.stepDim, (t + 1) * weights.stepDim)
            .map((f) => f.encodedName.split('=')[0]);
          const xLabel = stepFeatures.length > 0 ? stepFeatures.slice(0, 2).join(', ') : `pad`;

          return (
            <g key={`step-${t}`}>
              {/* Input box at bottom or top */}
              <rect x={cx - 46} y={44} width={92} height={32} rx={5} fill="#FFFFFF" stroke="#CBD5E1" strokeWidth={1.1} />
              <text x={cx} y={58} textAnchor="middle" fontSize={9.5} fontWeight={600} fill="#0F172A" fontFamily="JetBrains Mono, monospace">
                {`x_${t + 1}`}
              </text>
              <text x={cx} y={70} textAnchor="middle" fontSize={8.5} fill="#64748B" fontFamily="JetBrains Mono, monospace">
                {xLabel.length > 13 ? `${xLabel.slice(0, 12)}…` : xLabel}
              </text>

              {/* Input -> Layer 1 arrow */}
              <line x1={cx} y1={76} x2={cx} y2={row1Y - 26} stroke="#64748B" strokeWidth={1.2} markerEnd="url(#arrMuted)" />

              {/* Primary recurrent cell */}
              <rect x={cx - 44} y={row1Y - 24} width={88} height={48} rx={7} fill="#F0FDFA" stroke="#0F766E" strokeWidth={1.6} />
              <text x={cx} y={row1Y - 4} textAnchor="middle" fontSize={11} fontWeight={700} fill="#0F766E" fontFamily="JetBrains Mono, monospace">
                {weights.kind === 'bilstm' ? `LSTM →` : weights.kind === 'stacked_lstm' ? `LSTM L1` : cellTitle}
              </text>
              <text x={cx} y={row1Y + 11} textAnchor="middle" fontSize={8.5} fill="#0F766E" fontFamily="JetBrains Mono, monospace">
                {gateLabel}
              </text>

              {/* Horizontal forward recurrence arrow */}
              {t < seqLen - 1 && (
                <line x1={cx + 44} y1={row1Y} x2={cx + stepGap - 46} y2={row1Y} stroke="#0F766E" strokeWidth={1.6} markerEnd="url(#arrTeal)" />
              )}

              {/* Second row for Bi-LSTM or Stacked LSTM */}
              {(weights.kind === 'bilstm' || weights.kind === 'stacked_lstm') && (
                <>
                  {weights.kind === 'stacked_lstm' ? (
                    <line x1={cx} y1={row1Y + 24} x2={cx} y2={row2Y - 26} stroke="#0F766E" strokeWidth={1.3} markerEnd="url(#arrTeal)" />
                  ) : (
                    <path
                      d={`M ${cx} 76 C ${cx - 56} 115, ${cx - 56} 185, ${cx - 44} ${row2Y}`}
                      fill="none"
                      stroke="rgba(100,116,139,0.35)"
                      strokeWidth={1.1}
                      strokeDasharray="3 3"
                    />
                  )}
                  <rect x={cx - 44} y={row2Y - 24} width={88} height={48} rx={7} fill="#EFF6FF" stroke="#1D4ED8" strokeWidth={1.5} />
                  <text x={cx} y={row2Y - 4} textAnchor="middle" fontSize={11} fontWeight={700} fill="#1D4ED8" fontFamily="JetBrains Mono, monospace">
                    {weights.kind === 'bilstm' ? `← LSTM` : `LSTM L2`}
                  </text>
                  <text x={cx} y={row2Y + 11} textAnchor="middle" fontSize={8.5} fill="#1D4ED8" fontFamily="JetBrains Mono, monospace">
                    {gateLabel}
                  </text>
                  {t < seqLen - 1 && (
                    weights.kind === 'bilstm' ? (
                      <line x1={cx + stepGap - 44} y1={row2Y} x2={cx + 46} y2={row2Y} stroke="#1D4ED8" strokeWidth={1.6} markerEnd="url(#arrMuted)" />
                    ) : (
                      <line x1={cx + 44} y1={row2Y} x2={cx + stepGap - 46} y2={row2Y} stroke="#1D4ED8" strokeWidth={1.6} markerEnd="url(#arrMuted)" />
                    )
                  )}
                </>
              )}
            </g>
          );
        })}

        {/* Output Nodes */}
        {outputs.map((lbl, oi) => {
          const gapY = 58;
          const totalH = (outputs.length - 1) * gapY;
          const oy = (height / 2 + 12) - totalH / 2 + oi * gapY;
          const isWinner = activeOutputLabel === lbl || (outputs.length === 1 && activeOutputLabel !== null);
          const srcX = weights.kind === 'bilstm' ? startX : startX + (seqLen - 1) * stepGap;
          const probObj = probabilities?.find((p) => p.label === lbl);

          return (
            <g key={`out-${lbl}`}>
              <line
                x1={startX + (seqLen - 1) * stepGap + 44}
                y1={weights.kind === 'stacked_lstm' ? row2Y : row1Y}
                x2={outX - 60}
                y2={oy}
                stroke={isWinner ? '#0F766E' : 'rgba(100,116,139,0.45)'}
                strokeWidth={isWinner ? 2.4 : 1.3}
                markerEnd={isWinner ? 'url(#arrTeal)' : 'url(#arrMuted)'}
              />
              {weights.kind === 'bilstm' && (
                <line
                  x1={srcX - 44}
                  y1={row2Y}
                  x2={outX - 60}
                  y2={oy}
                  stroke={isWinner ? '#1D4ED8' : 'rgba(29,78,216,0.35)'}
                  strokeWidth={isWinner ? 2 : 1.1}
                  strokeDasharray="4 3"
                />
              )}
              <rect
                x={outX - 58}
                y={oy - 22}
                width={116}
                height={44}
                rx={7}
                fill={isWinner ? '#0F766E' : '#FFFFFF'}
                stroke={isWinner ? '#0F766E' : '#CBD5E1'}
                strokeWidth={isWinner ? 2 : 1.25}
              />
              <text
                x={outX}
                y={oy - 2}
                textAnchor="middle"
                fontSize={11}
                fontWeight={600}
                fill={isWinner ? '#FFFFFF' : '#0F172A'}
                fontFamily="JetBrains Mono, monospace"
              >
                {outputs.length === 1 && activeOutputLabel ? activeOutputLabel : lbl.slice(0, 14)}
              </text>
              <text
                x={outX}
                y={oy + 13}
                textAnchor="middle"
                fontSize={9}
                fill={isWinner ? '#CCFBF1' : '#64748B'}
                fontFamily="JetBrains Mono, monospace"
              >
                {probObj ? `${probObj.prob.toFixed(1)}%` : outputs.length === 1 ? lbl : 'Classe'}
              </text>
            </g>
          );
        })}

        <text x={44} y={row1Y + 4} fontSize={10} fill="#64748B" fontFamily="JetBrains Mono, monospace">
          h₀ = 0
        </text>
        {(weights.kind === 'bilstm' || weights.kind === 'stacked_lstm') && (
          <text x={44} y={row2Y + 4} fontSize={10} fill="#64748B" fontFamily="JetBrains Mono, monospace">
            {weights.kind === 'bilstm' ? 'h_T ←' : 'h₀⁽²⁾ = 0'}
          </text>
        )}
      </svg>
    );
  }

  // 3. KNN DISTANCE NEIGHBORHOOD DIAGRAM
  if (weights.kind === 'knn') {
    const width = 920;
    const height = 300;
    const center = { x: 460, y: 155 };
    const kShow = Math.min(weights.k, 8);
    return (
      <svg viewBox={`0 0 ${width} ${height}`} className="w-full min-w-[700px] h-auto">
        {/* Input badges left */}
        <text x={100} y={28} textAnchor="middle" fontSize={11} fontWeight={600} fill="#64748B">
          INGRESSI
        </text>
        {visibleSpecs.slice(0, 6).map((sp, i) => {
          const y = 62 + i * 38;
          return (
            <g key={sp.encodedName}>
              <line x1={170} y1={y} x2={center.x - 42} y2={center.y} stroke="rgba(15,118,110,0.28)" strokeWidth={1.2} />
              <rect x={28} y={y - 14} width={142} height={28} rx={5} fill="#FFFFFF" stroke="#CBD5E1" />
              <text x={38} y={y + 4} fontSize={9.5} fill="#0F172A" fontFamily="JetBrains Mono, monospace">
                {sp.encodedName.length > 13 ? `${sp.encodedName.slice(0, 12)}…` : sp.encodedName}
              </text>
              <text x={162} y={y + 4} fontSize={9} textAnchor="end" fill="#0F766E" fontFamily="JetBrains Mono, monospace">
                {inputValueText(sp.sourceColumn)}
              </text>
            </g>
          );
        })}

        {/* Radius rings & K neighbors */}
        <circle cx={center.x} cy={center.y} r={104} fill="rgba(15,118,110,0.05)" stroke="rgba(15,118,110,0.28)" strokeDasharray="4 4" />
        <circle cx={center.x} cy={center.y} r={68} fill="rgba(15,118,110,0.06)" stroke="rgba(15,118,110,0.35)" strokeDasharray="3 3" />
        {Array.from({ length: kShow }).map((_, i) => {
          const angle = (i / kShow) * Math.PI * 2 - Math.PI / 4;
          const dist = 54 + (i % 3) * 18;
          const nx = center.x + Math.cos(angle) * dist;
          const ny = center.y + Math.sin(angle) * dist;
          return (
            <g key={`nb-${i}`}>
              <line x1={center.x} y1={center.y} x2={nx} y2={ny} stroke="#0F766E" strokeWidth={1.2} strokeOpacity={0.5} />
              <circle cx={nx} cy={ny} r={11} fill="#FFFFFF" stroke="#0F766E" strokeWidth={1.6} />
              <text x={nx} y={ny + 3.5} textAnchor="middle" fontSize={8.5} fontWeight={600} fill="#0F766E" fontFamily="JetBrains Mono, monospace">
                {`v${i + 1}`}
              </text>
            </g>
          );
        })}
        <circle cx={center.x} cy={center.y} r={24} fill="#0F766E" />
        <text x={center.x} y={center.y - 2} textAnchor="middle" fontSize={10} fontWeight={700} fill="#FFFFFF">
          Query
        </text>
        <text x={center.x} y={center.y + 10} textAnchor="middle" fontSize={8.5} fill="#CCFBF1" fontFamily="JetBrains Mono, monospace">
          {`K=${weights.k}`}
        </text>

        {/* Output right */}
        <text x={785} y={28} textAnchor="middle" fontSize={11} fontWeight={600} fill="#64748B">
          USCITA
        </text>
        <line x1={center.x + 104} y1={center.y} x2={710} y2={center.y} stroke="#0F766E" strokeWidth={2} />
        <rect x={712} y={center.y - 28} width={146} height={56} rx={7} fill={activeOutputLabel ? '#0F766E' : '#FFFFFF'} stroke="#0F766E" strokeWidth={1.8} />
        <text x={785} y={center.y - 2} textAnchor="middle" fontSize={12} fontWeight={700} fill={activeOutputLabel ? '#FFFFFF' : '#0F172A'} fontFamily="JetBrains Mono, monospace">
          {activeOutputLabel ?? outputs[0]}
        </text>
        <text x={785} y={center.y + 15} textAnchor="middle" fontSize={9.5} fill={activeOutputLabel ? '#CCFBF1' : '#64748B'}>
          Voto / media pesata
        </text>
      </svg>
    );
  }

  // 4. MLP & LINEAR / LOGISTIC LAYERED NEURAL NETWORK GRAPH
  const width = 940;
  const height = 340;
  const layers: { title: string; count: number; labels?: string[] }[] = [
    { title: `INGRESSI (${model.featureSpecs.length})`, count: maxInputs, labels: visibleSpecs.map((s) => s.encodedName) },
  ];

  if (weights.kind === 'mlp') {
    weights.layers.slice(0, -1).forEach((l, i) => {
      layers.push({
        title: `HIDDEN ${i + 1} (${l.b.length})`,
        count: Math.min(8, l.b.length),
      });
    });
  }
  layers.push({ title: `USCITE (${outputs.length})`, count: outputs.length, labels: outputs });

  const colSpacing = layers.length > 1 ? 640 / (layers.length - 1) : 400;
  const xStart = 150;

  const getCoords = (lIdx: number, nIdx: number, count: number) => {
    const x = xStart + lIdx * colSpacing;
    const gapY = Math.min(40, 240 / Math.max(1, count));
    const totalH = (count - 1) * gapY;
    const y = 175 - totalH / 2 + nIdx * gapY;
    return { x, y };
  };

  // Compute max absolute weight for normalized edge styling
  let maxAbs = 0.01;
  if (weights.kind === 'linear') {
    for (const row of weights.W) for (const v of row) maxAbs = Math.max(maxAbs, Math.abs(v));
  } else if (weights.kind === 'mlp') {
    for (const l of weights.layers) for (const row of l.W) for (const v of row) maxAbs = Math.max(maxAbs, Math.abs(v));
  }

  return (
    <svg viewBox={`0 0 ${width} ${height}`} className="w-full min-w-[740px] h-auto">
      {/* Connections */}
      {layers.slice(0, -1).map((layer, lIdx) => {
        const nextLayer = layers[lIdx + 1];
        return Array.from({ length: layer.count }).map((_, i) =>
          Array.from({ length: nextLayer.count }).map((__, j) => {
            const p1 = getCoords(lIdx, i, layer.count);
            const p2 = getCoords(lIdx + 1, j, nextLayer.count);
            let wVal = 0.25;
            if (weights.kind === 'linear') {
              wVal = weights.W[j]?.[i] ?? 0;
            } else if (weights.kind === 'mlp') {
              wVal = weights.layers[lIdx]?.W[j]?.[i] ?? 0;
            }
            const strokeW = 0.75 + Math.min(1, Math.abs(wVal) / maxAbs) * 2.2;
            const isActiveOut =
              lIdx === layers.length - 2 &&
              activeOutputLabel !== null &&
              (outputs[j] === activeOutputLabel || outputs.length === 1);

            return (
              <line
                key={`edge-${lIdx}-${i}-${j}`}
                x1={p1.x + (lIdx === 0 ? 12 : 13)}
                y1={p1.y}
                x2={p2.x - (lIdx + 1 === layers.length - 1 ? 56 : 13)}
                y2={p2.y}
                stroke={isActiveOut ? '#0F766E' : weightColor(wVal, maxAbs)}
                strokeWidth={isActiveOut ? strokeW + 0.8 : strokeW}
              />
            );
          }),
        );
      })}

      {/* Nodes */}
      {layers.map((layer, lIdx) => {
        const isFirst = lIdx === 0;
        const isLast = lIdx === layers.length - 1;
        const titleX = xStart + lIdx * colSpacing;

        return (
          <g key={`layer-${lIdx}`}>
            <text x={titleX} y={26} textAnchor="middle" fontSize={10.5} fontWeight={600} fill="#64748B">
              {layer.title}
            </text>
            {Array.from({ length: layer.count }).map((_, nIdx) => {
              const { x, y } = getCoords(lIdx, nIdx, layer.count);
              if (isFirst) {
                const rawName = visibleSpecs[nIdx]?.encodedName ?? `f${nIdx}`;
                const shortName = rawName.length > 14 ? `${rawName.slice(0, 13)}…` : rawName;
                return (
                  <g key={`in-${nIdx}`}>
                    <rect x={x - 134} y={y - 12} width={144} height={24} rx={5} fill="#FFFFFF" stroke="#CBD5E1" strokeWidth={1.1} />
                    <text x={x - 126} y={y + 3.5} fontSize={9.2} fill="#0F172A" fontFamily="JetBrains Mono, monospace">
                      {shortName}
                    </text>
                    <text x={x - 2} y={y + 3.5} fontSize={8.8} textAnchor="end" fill="#0F766E" fontFamily="JetBrains Mono, monospace">
                      {inputValueText(visibleSpecs[nIdx].sourceColumn)}
                    </text>
                    <circle cx={x + 12} cy={y} r={5} fill="#0F766E" />
                  </g>
                );
              }
              if (isLast) {
                const lbl = outputs[nIdx];
                const isWinner = activeOutputLabel === lbl || (outputs.length === 1 && activeOutputLabel !== null);
                const probObj = probabilities?.find((p) => p.label === lbl);
                return (
                  <g key={`out-${nIdx}`}>
                    <rect
                      x={x - 56}
                      y={y - 20}
                      width={126}
                      height={40}
                      rx={7}
                      fill={isWinner ? '#0F766E' : '#FFFFFF'}
                      stroke={isWinner ? '#0F766E' : '#CBD5E1'}
                      strokeWidth={isWinner ? 2 : 1.25}
                    />
                    <text
                      x={x + 7}
                      y={y - 2}
                      textAnchor="middle"
                      fontSize={10.5}
                      fontWeight={700}
                      fill={isWinner ? '#FFFFFF' : '#0F172A'}
                      fontFamily="JetBrains Mono, monospace"
                    >
                      {outputs.length === 1 && activeOutputLabel ? activeOutputLabel : lbl.slice(0, 14)}
                    </text>
                    <text
                      x={x + 7}
                      y={y + 12}
                      textAnchor="middle"
                      fontSize={8.8}
                      fill={isWinner ? '#CCFBF1' : '#64748B'}
                      fontFamily="JetBrains Mono, monospace"
                    >
                      {probObj ? `${probObj.prob.toFixed(1)}%` : outputs.length === 1 ? lbl : 'Classe'}
                    </text>
                  </g>
                );
              }
              return (
                <g key={`hid-${lIdx}-${nIdx}`}>
                  <circle cx={x} cy={y} r={12} fill="#F0FDFA" stroke="#0F766E" strokeWidth={1.5} />
                  <text x={x} y={y + 3} textAnchor="middle" fontSize={8.5} fill="#0F766E" fontFamily="JetBrains Mono, monospace">
                    {`h${nIdx + 1}`}
                  </text>
                </g>
              );
            })}
          </g>
        );
      })}

      {hiddenCountExtra > 0 && (
        <text x={xStart - 62} y={height - 14} textAnchor="middle" fontSize={9.5} fill="#64748B">
          {`+ altre ${hiddenCountExtra} feature codificate`}
        </text>
      )}
    </svg>
  );
}
