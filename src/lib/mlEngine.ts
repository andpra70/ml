import type {
  ActivationType,
  ConfusionMatrixData,
  DataRow,
  Dataset,
  DecisionTreeNode,
  EncodedFeatureSpec,
  EpochMetric,
  EvaluationMetrics,
  FeatureBaseline,
  FeatureDriftReport,
  FeatureImportance,
  MonitoringPoint,
  ResidualPoint,
  ScalerStats,
  ScalingMethod,
  SerializedWeights,
  TrainedModelArtifact,
  TrainingConfig,
} from '../types/ml';
import { inferColumnType } from './datasetUtils';
import {
  createRecurrentTrainer,
  extractRecurrentFeatureImportance,
  forwardRecurrentLogits,
  initRecurrentWeights,
  isRecurrentArch,
  trainRecurrentBatch,
} from './rnnEngine';

function createRng(seed: number): () => number {
  let s = Math.max(1, seed % 2147483647);
  return () => {
    s = (s * 16807) % 2147483647;
    return (s - 1) / 2147483646;
  };
}

function shuffleIndices(n: number, rng: () => number): number[] {
  const idx = Array.from({ length: n }, (_, i) => i);
  for (let i = n - 1; i > 0; i--) {
    const j = Math.floor(rng() * (i + 1));
    [idx[i], idx[j]] = [idx[j], idx[i]];
  }
  return idx;
}

function softmax(logits: number[]): number[] {
  let max = -Infinity;
  for (let i = 0; i < logits.length; i++) if (logits[i] > max) max = logits[i];
  const exps = logits.map((v) => Math.exp(Math.max(-50, Math.min(50, v - max))));
  const sum = exps.reduce((a, b) => a + b, 0) || 1;
  return exps.map((e) => e / sum);
}

function activate(x: number, type: ActivationType): number {
  if (type === 'relu') return x > 0 ? x : 0;
  if (type === 'tanh') return Math.tanh(x);
  const c = Math.max(-50, Math.min(50, x));
  return 1 / (1 + Math.exp(-c));
}

function activateDeriv(preAct: number, postAct: number, type: ActivationType): number {
  if (type === 'relu') return preAct > 0 ? 1 : 0;
  if (type === 'tanh') return 1 - postAct * postAct;
  return postAct * (1 - postAct);
}

function quantile(sorted: number[], p: number): number {
  if (sorted.length === 0) return 0;
  const i = (sorted.length - 1) * p;
  const lo = Math.floor(i);
  const hi = Math.ceil(i);
  return lo === hi ? sorted[lo] : sorted[lo] + (sorted[hi] - sorted[lo]) * (i - lo);
}

interface EncodedMatrix {
  X: number[][];
  y: number[];
  featureSpecs: EncodedFeatureSpec[];
  targetClasses?: string[];
  fillValues: Record<string, number | string>;
}

function buildFeatureSpecs(rows: DataRow[], featureColumns: string[]): {
  specs: EncodedFeatureSpec[];
  fillValues: Record<string, number | string>;
} {
  const specs: EncodedFeatureSpec[] = [];
  const fillValues: Record<string, number | string> = {};

  for (const col of featureColumns) {
    const colType = inferColumnType(rows, col);
    if (colType === 'numeric') {
      const nums = rows
        .map((r) => r[col])
        .filter((v): v is number => typeof v === 'number' && Number.isFinite(v))
        .sort((a, b) => a - b);
      fillValues[col] = nums.length > 0 ? quantile(nums, 0.5) : 0;
      specs.push({ sourceColumn: col, encodedName: col, type: 'numeric' });
    } else {
      const counts = new Map<string, number>();
      for (const r of rows) {
        const v = r[col];
        if (v !== null && v !== undefined && v !== '') {
          const s = String(v);
          counts.set(s, (counts.get(s) || 0) + 1);
        }
      }
      const sorted = Array.from(counts.entries()).sort((a, b) => b[1] - a[1]);
      fillValues[col] = sorted[0]?.[0] ?? 'Altro';
      // Keep up to 10 most common categories for clean compact feature vectors
      const cats = sorted.slice(0, 10).map(([c]) => c);
      for (const cat of cats) {
        specs.push({ sourceColumn: col, encodedName: `${col}=${cat}`, type: 'onehot', category: cat });
      }
    }
  }
  return { specs, fillValues };
}

function encodeRow(
  row: DataRow,
  specs: EncodedFeatureSpec[],
  fillValues: Record<string, number | string> = {},
): number[] {
  return specs.map((spec) => {
    const raw = row[spec.sourceColumn];
    if (spec.type === 'numeric') {
      if (typeof raw === 'number' && Number.isFinite(raw)) return raw;
      const parsed = Number(raw);
      if (raw !== null && raw !== '' && Number.isFinite(parsed)) return parsed;
      return typeof fillValues[spec.sourceColumn] === 'number' ? (fillValues[spec.sourceColumn] as number) : 0;
    } else {
      const str = raw === null || raw === undefined || raw === '' ? String(fillValues[spec.sourceColumn] ?? '') : String(raw);
      return str === spec.category ? 1 : 0;
    }
  });
}

function encodeDataset(dataset: Dataset, config: TrainingConfig): EncodedMatrix {
  const validRows = dataset.rows.filter(
    (r) => r[config.targetColumn] !== null && r[config.targetColumn] !== undefined && r[config.targetColumn] !== '',
  );
  if (validRows.length < 10) {
    throw new Error('Servono almeno 10 righe valide con target valorizzato per addestrare un modello.');
  }
  const activeFeatures = config.featureColumns.filter((c) => c !== config.targetColumn && dataset.columns.includes(c));
  if (activeFeatures.length === 0) {
    throw new Error('Seleziona almeno una feature di ingresso nel costruttore.');
  }

  const { specs, fillValues } = buildFeatureSpecs(validRows, activeFeatures);
  const X = validRows.map((r) => encodeRow(r, specs, fillValues));

  if (config.taskType === 'classification') {
    const classSet = new Set(validRows.map((r) => String(r[config.targetColumn])));
    const targetClasses = Array.from(classSet).sort();
    if (targetClasses.length < 2) {
      throw new Error('La colonna target deve contenere almeno 2 classi distinte per la classificazione.');
    }
    const y = validRows.map((r) => targetClasses.indexOf(String(r[config.targetColumn])));
    return { X, y, featureSpecs: specs, targetClasses, fillValues };
  }

  const y = validRows.map((r) => {
    const n = Number(r[config.targetColumn]);
    return Number.isFinite(n) ? n : 0;
  });
  return { X, y, featureSpecs: specs, fillValues };
}

function fitScaler(X: number[][], method: ScalingMethod): ScalerStats {
  const n = X.length;
  const d = X[0]?.length || 0;
  const means = new Array(d).fill(0);
  const stds = new Array(d).fill(1);
  const mins = new Array(d).fill(0);
  const maxs = new Array(d).fill(1);
  const medians = new Array(d).fill(0);
  const iqrs = new Array(d).fill(1);

  for (let j = 0; j < d; j++) {
    const col = X.map((row) => row[j]);
    const sorted = [...col].sort((a, b) => a - b);
    const mean = col.reduce((a, b) => a + b, 0) / n;
    const variance = col.reduce((a, b) => a + (b - mean) ** 2, 0) / n;
    means[j] = mean;
    stds[j] = Math.sqrt(variance) > 1e-8 ? Math.sqrt(variance) : 1;
    mins[j] = sorted[0];
    maxs[j] = sorted[sorted.length - 1] !== sorted[0] ? sorted[sorted.length - 1] : sorted[0] + 1;
    medians[j] = quantile(sorted, 0.5);
    const iqr = quantile(sorted, 0.75) - quantile(sorted, 0.25);
    iqrs[j] = iqr > 1e-8 ? iqr : stds[j];
  }

  return { method, means, stds, mins, maxs, medians, iqrs };
}

function applyScalerRow(row: number[], scaler: ScalerStats): number[] {
  if (scaler.method === 'none') return [...row];
  return row.map((v, j) => {
    if (scaler.method === 'standard') return (v - scaler.means[j]) / scaler.stds[j];
    if (scaler.method === 'minmax') return (v - scaler.mins[j]) / (scaler.maxs[j] - scaler.mins[j]);
    return (v - scaler.medians[j]) / scaler.iqrs[j];
  });
}

function computeFeatureBaselines(rawX: number[][], specs: EncodedFeatureSpec[]): FeatureBaseline[] {
  const numBins = 6;
  return specs.map((spec, j) => {
    const col = rawX.map((r) => r[j]);
    const mean = col.reduce((a, b) => a + b, 0) / col.length;
    const variance = col.reduce((a, b) => a + (b - mean) ** 2, 0) / col.length;
    const std = Math.sqrt(variance) || 1;
    const min = Math.min(...col);
    const max = Math.max(...col);
    const span = max - min || 1;
    const binEdges = Array.from({ length: numBins + 1 }, (_, i) => min + (span * i) / numBins);
    const counts = new Array(numBins).fill(0);
    for (const v of col) {
      let b = Math.floor(((v - min) / span) * numBins);
      if (b >= numBins) b = numBins - 1;
      if (b < 0) b = 0;
      counts[b]++;
    }
    const binProbs = counts.map((c) => Math.max(0.005, c / col.length));
    return { name: spec.encodedName, mean, std, min, max, binEdges, binProbs };
  });
}

function forwardMLP(x: number[], layers: { W: number[][]; b: number[] }[], activation: ActivationType): {
  outputs: number[];
  cache: { pre: number[]; post: number[] }[];
} {
  let curr = x;
  const cache: { pre: number[]; post: number[] }[] = [];
  for (let l = 0; l < layers.length; l++) {
    const { W, b } = layers[l];
    const pre = new Array(b.length);
    const post = new Array(b.length);
    const isLast = l === layers.length - 1;
    for (let i = 0; i < b.length; i++) {
      let sum = b[i];
      const wi = W[i];
      for (let j = 0; j < curr.length; j++) sum += wi[j] * curr[j];
      pre[i] = sum;
      post[i] = isLast ? sum : activate(sum, activation);
    }
    cache.push({ pre, post });
    curr = post;
  }
  return { outputs: curr, cache };
}

function predictVector(
  xScaled: number[],
  weights: SerializedWeights,
  isClassification: boolean,
  numClasses: number,
  targetStats?: { mean: number; std: number },
): number[] {
  if (weights.kind === 'linear') {
    const logits = weights.b.map((bi, i) => {
      let s = bi;
      for (let j = 0; j < xScaled.length; j++) s += weights.W[i][j] * xScaled[j];
      return s;
    });
    if (isClassification) return softmax(logits);
    const std = targetStats?.std || 1;
    const mean = targetStats?.mean || 0;
    return [logits[0] * std + mean];
  }

  if (weights.kind === 'mlp') {
    const { outputs } = forwardMLP(xScaled, weights.layers, weights.activation);
    if (isClassification) return softmax(outputs);
    const std = targetStats?.std || 1;
    const mean = targetStats?.mean || 0;
    return [outputs[0] * std + mean];
  }

  if (weights.kind === 'forest') {
    const acc = new Array(isClassification ? numClasses : 1).fill(0);
    for (const tree of weights.trees) {
      let node = tree;
      while (!node.leaf && node.left && node.right && node.featureIndex !== undefined && node.threshold !== undefined) {
        node = xScaled[node.featureIndex] <= node.threshold ? node.left : node.right;
      }
      const val = node.value || acc;
      for (let i = 0; i < acc.length; i++) acc[i] += val[i] || 0;
    }
    return acc.map((v) => v / Math.max(1, weights.trees.length));
  }

  if (
    weights.kind === 'rnn_vanilla' ||
    weights.kind === 'lstm' ||
    weights.kind === 'gru' ||
    weights.kind === 'bilstm' ||
    weights.kind === 'stacked_lstm'
  ) {
    const logits = forwardRecurrentLogits(xScaled, weights);
    if (isClassification) return softmax(logits);
    const std = targetStats?.std || 1;
    const mean = targetStats?.mean || 0;
    return [logits[0] * std + mean];
  }

  // KNN
  const dists = weights.X.map((xi, idx) => {
    let d = 0;
    for (let j = 0; j < xScaled.length; j++) {
      const diff = xScaled[j] - xi[j];
      d += diff * diff;
    }
    return { dist: Math.sqrt(d), label: weights.y[idx] };
  });
  dists.sort((a, b) => a.dist - b.dist);
  const k = Math.max(1, Math.min(weights.k, dists.length));
  if (isClassification) {
    const probs = new Array(numClasses).fill(0);
    let wSum = 0;
    for (let i = 0; i < k; i++) {
      const w = 1 / (dists[i].dist + 1e-4);
      probs[dists[i].label] += w;
      wSum += w;
    }
    return probs.map((p) => p / (wSum || 1));
  }
  let num = 0;
  let den = 0;
  for (let i = 0; i < k; i++) {
    const w = 1 / (dists[i].dist + 1e-4);
    num += w * dists[i].label;
    den += w;
  }
  return [num / (den || 1)];
}

function evaluateSplit(
  X: number[][],
  y: number[],
  weights: SerializedWeights,
  isClassification: boolean,
  targetClasses: string[] | undefined,
  targetStats?: { mean: number; std: number },
): {
  loss: number;
  score: number;
  confusionMatrix?: ConfusionMatrixData;
  precision?: number;
  recall?: number;
  f1?: number;
  rmse?: number;
  mae?: number;
  mape?: number;
  residuals?: ResidualPoint[];
  latencies: number[];
} {
  const numClasses = targetClasses?.length || 1;
  const latencies: number[] = [];

  if (isClassification) {
    const matrix = Array.from({ length: numClasses }, () => new Array(numClasses).fill(0));
    let correct = 0;
    let lossSum = 0;
    for (let i = 0; i < X.length; i++) {
      const t0 = performance.now();
      const probs = predictVector(X[i], weights, true, numClasses, targetStats);
      latencies.push(performance.now() - t0);
      let pred = 0;
      for (let c = 1; c < numClasses; c++) if (probs[c] > probs[pred]) pred = c;
      matrix[y[i]][pred]++;
      if (pred === y[i]) correct++;
      lossSum -= Math.log(Math.max(1e-7, probs[y[i]]));
    }

    let macroPrec = 0;
    let macroRec = 0;
    let macroF1 = 0;
    for (let c = 0; c < numClasses; c++) {
      const tp = matrix[c][c];
      let fp = 0;
      let fn = 0;
      for (let k = 0; k < numClasses; k++) {
        if (k !== c) {
          fp += matrix[k][c];
          fn += matrix[c][k];
        }
      }
      const p = tp + fp > 0 ? tp / (tp + fp) : 0;
      const r = tp + fn > 0 ? tp / (tp + fn) : 0;
      const f = p + r > 0 ? (2 * p * r) / (p + r) : 0;
      macroPrec += p;
      macroRec += r;
      macroF1 += f;
    }

    return {
      loss: lossSum / Math.max(1, X.length),
      score: correct / Math.max(1, X.length),
      confusionMatrix: { labels: targetClasses || [], matrix },
      precision: macroPrec / numClasses,
      recall: macroRec / numClasses,
      f1: macroF1 / numClasses,
      latencies,
    };
  }

  // Regression
  const preds: number[] = [];
  let seSum = 0;
  let aeSum = 0;
  let apeSum = 0;
  let apeCount = 0;
  for (let i = 0; i < X.length; i++) {
    const t0 = performance.now();
    const out = predictVector(X[i], weights, false, 1, targetStats)[0];
    latencies.push(performance.now() - t0);
    preds.push(out);
    const err = y[i] - out;
    seSum += err * err;
    aeSum += Math.abs(err);
    if (Math.abs(y[i]) > 1e-6) {
      apeSum += Math.abs(err / y[i]);
      apeCount++;
    }
  }
  const mse = seSum / Math.max(1, X.length);
  const rmse = Math.sqrt(mse);
  const mae = aeSum / Math.max(1, X.length);
  const meanY = y.reduce((a, b) => a + b, 0) / Math.max(1, y.length);
  const ssTot = y.reduce((a, v) => a + (v - meanY) ** 2, 0) || 1;
  const r2 = Math.max(-1, 1 - seSum / ssTot);
  const residuals: ResidualPoint[] = X.slice(0, 80).map((_, i) => ({
    actual: Math.round(y[i] * 100) / 100,
    predicted: Math.round(preds[i] * 100) / 100,
    error: Math.round((y[i] - preds[i]) * 100) / 100,
  }));

  const stdNorm = targetStats?.std || 1;
  return {
    loss: mse / (stdNorm * stdNorm),
    score: r2,
    rmse,
    mae,
    mape: apeCount > 0 ? (apeSum / apeCount) * 100 : 0,
    residuals,
    latencies,
  };
}

function giniImpurity(counts: number[], total: number): number {
  if (total === 0) return 0;
  let g = 1;
  for (let i = 0; i < counts.length; i++) {
    const p = counts[i] / total;
    g -= p * p;
  }
  return g;
}

function varianceOf(vals: number[]): number {
  if (vals.length === 0) return 0;
  const m = vals.reduce((a, b) => a + b, 0) / vals.length;
  return vals.reduce((a, v) => a + (v - m) ** 2, 0) / vals.length;
}

function buildDecisionTree(
  X: number[][],
  y: number[],
  indices: number[],
  depth: number,
  maxDepth: number,
  isClassification: boolean,
  numClasses: number,
  featureGain: number[],
  rng: () => number,
): DecisionTreeNode {
  if (depth >= maxDepth || indices.length < 4) {
    if (isClassification) {
      const counts = new Array(numClasses).fill(0);
      for (const idx of indices) counts[y[idx]]++;
      return { leaf: true, value: counts.map((c) => c / Math.max(1, indices.length)) };
    }
    const avg = indices.reduce((a, idx) => a + y[idx], 0) / Math.max(1, indices.length);
    return { leaf: true, value: [avg] };
  }

  const numFeatures = X[0].length;
  const mTry = Math.max(1, Math.round(Math.sqrt(numFeatures)));
  const featIndices = shuffleIndices(numFeatures, rng).slice(0, mTry);

  let parentImpurity = 0;
  if (isClassification) {
    const counts = new Array(numClasses).fill(0);
    for (const idx of indices) counts[y[idx]]++;
    parentImpurity = giniImpurity(counts, indices.length);
  } else {
    parentImpurity = varianceOf(indices.map((idx) => y[idx]));
  }

  let bestGain = 1e-6;
  let bestFeature = -1;
  let bestThreshold = 0;
  let bestLeft: number[] = [];
  let bestRight: number[] = [];

  for (const f of featIndices) {
    const vals = indices.map((idx) => X[idx][f]).sort((a, b) => a - b);
    const step = Math.max(1, Math.floor(vals.length / 8));
    const candidates: number[] = [];
    for (let i = step; i < vals.length; i += step) {
      if (vals[i] !== vals[i - 1]) candidates.push((vals[i] + vals[i - 1]) / 2);
    }

    for (const th of candidates) {
      const left: number[] = [];
      const right: number[] = [];
      for (const idx of indices) {
        if (X[idx][f] <= th) left.push(idx);
        else right.push(idx);
      }
      if (left.length < 2 || right.length < 2) continue;

      let weightedImp = 0;
      if (isClassification) {
        const lc = new Array(numClasses).fill(0);
        const rc = new Array(numClasses).fill(0);
        for (const idx of left) lc[y[idx]]++;
        for (const idx of right) rc[y[idx]]++;
        weightedImp =
          (left.length / indices.length) * giniImpurity(lc, left.length) +
          (right.length / indices.length) * giniImpurity(rc, right.length);
      } else {
        weightedImp =
          (left.length / indices.length) * varianceOf(left.map((idx) => y[idx])) +
          (right.length / indices.length) * varianceOf(right.map((idx) => y[idx]));
      }

      const gain = parentImpurity - weightedImp;
      if (gain > bestGain) {
        bestGain = gain;
        bestFeature = f;
        bestThreshold = th;
        bestLeft = left;
        bestRight = right;
      }
    }
  }

  if (bestFeature === -1) {
    if (isClassification) {
      const counts = new Array(numClasses).fill(0);
      for (const idx of indices) counts[y[idx]]++;
      return { leaf: true, value: counts.map((c) => c / Math.max(1, indices.length)) };
    }
    const avg = indices.reduce((a, idx) => a + y[idx], 0) / Math.max(1, indices.length);
    return { leaf: true, value: [avg] };
  }

  featureGain[bestFeature] += bestGain * indices.length;

  return {
    leaf: false,
    featureIndex: bestFeature,
    threshold: bestThreshold,
    left: buildDecisionTree(X, y, bestLeft, depth + 1, maxDepth, isClassification, numClasses, featureGain, rng),
    right: buildDecisionTree(X, y, bestRight, depth + 1, maxDepth, isClassification, numClasses, featureGain, rng),
  };
}

function aggregateFeatureImportance(
  rawImportances: number[],
  specs: EncodedFeatureSpec[],
): FeatureImportance[] {
  const bySource = new Map<string, number>();
  specs.forEach((spec, idx) => {
    const val = Math.abs(rawImportances[idx] || 0);
    bySource.set(spec.sourceColumn, (bySource.get(spec.sourceColumn) || 0) + val);
  });
  const total = Array.from(bySource.values()).reduce((a, b) => a + b, 0) || 1;
  return Array.from(bySource.entries())
    .map(([feature, value]) => ({ feature, importance: Math.round((value / total) * 1000) / 1000 }))
    .sort((a, b) => b.importance - a.importance);
}

const nextFrame = () => new Promise<void>((resolve) => setTimeout(resolve, 16));

export interface TrainCallbacks {
  onEpoch?: (metric: EpochMetric, progress: number) => void;
  signal?: AbortSignal;
}

export async function trainModelInBrowser(
  dataset: Dataset,
  config: TrainingConfig,
  callbacks: TrainCallbacks = {},
): Promise<TrainedModelArtifact> {
  const startTime = performance.now();
  const rng = createRng(config.seed || 42);
  const encoded = encodeDataset(dataset, config);
  const isClassification = config.taskType === 'classification';
  const numClasses = encoded.targetClasses?.length || 1;
  const numFeatures = encoded.featureSpecs.length;

  const shuffled = shuffleIndices(encoded.X.length, rng);
  const valCount = Math.max(5, Math.round(encoded.X.length * Math.min(0.4, Math.max(0.1, config.testSplit))));
  const valIdx = shuffled.slice(0, valCount);
  const trainIdx = shuffled.slice(valCount);

  const rawTrainX = trainIdx.map((i) => encoded.X[i]);
  const rawValX = valIdx.map((i) => encoded.X[i]);
  const trainY = trainIdx.map((i) => encoded.y[i]);
  const valY = valIdx.map((i) => encoded.y[i]);

  const scaler = fitScaler(rawTrainX, config.scaling === 'none' && config.architecture !== 'random_forest' ? 'standard' : config.scaling);
  const trainX = rawTrainX.map((r) => applyScalerRow(r, scaler));
  const valX = rawValX.map((r) => applyScalerRow(r, scaler));

  let targetStats: { mean: number; std: number } | undefined;
  let trainYNorm = trainY;
  if (!isClassification) {
    const mean = trainY.reduce((a, b) => a + b, 0) / Math.max(1, trainY.length);
    const std = Math.sqrt(trainY.reduce((a, b) => a + (b - mean) ** 2, 0) / Math.max(1, trainY.length)) || 1;
    targetStats = { mean, std };
    trainYNorm = trainY.map((v) => (v - mean) / std);
  }

  const baselines = computeFeatureBaselines(rawTrainX, encoded.featureSpecs);
  const history: EpochMetric[] = [];
  let weights: SerializedWeights;
  let rawImportances = new Array(numFeatures).fill(0);

  if (config.architecture === 'logistic_regression' || config.architecture === 'linear_regression') {
    const outDim = isClassification ? numClasses : 1;
    const W = Array.from({ length: outDim }, () =>
      Array.from({ length: numFeatures }, () => (rng() - 0.5) * 0.1),
    );
    const b = new Array(outDim).fill(0);
    const epochs = Math.max(10, Math.min(120, config.epochs));
    const lr = config.learningRate;
    const l2 = config.l2Reg;
    const batchSize = Math.max(8, Math.min(trainX.length, config.batchSize));

    for (let ep = 1; ep <= epochs; ep++) {
      if (callbacks.signal?.aborted) throw new Error('Addestramento interrotto dall’utente.');
      const tEp = performance.now();
      const order = shuffleIndices(trainX.length, rng);

      for (let start = 0; start < order.length; start += batchSize) {
        const end = Math.min(order.length, start + batchSize);
        const bs = end - start;
        const gW = Array.from({ length: outDim }, () => new Array(numFeatures).fill(0));
        const gb = new Array(outDim).fill(0);

        for (let idx = start; idx < end; idx++) {
          const i = order[idx];
          const xi = trainX[i];
          const logits = b.map((bi, o) => {
            let s = bi;
            for (let j = 0; j < numFeatures; j++) s += W[o][j] * xi[j];
            return s;
          });

          if (isClassification) {
            const probs = softmax(logits);
            for (let o = 0; o < outDim; o++) {
              const err = probs[o] - (trainY[i] === o ? 1 : 0);
              gb[o] += err;
              for (let j = 0; j < numFeatures; j++) gW[o][j] += err * xi[j];
            }
          } else {
            const err = logits[0] - trainYNorm[i];
            gb[0] += err;
            for (let j = 0; j < numFeatures; j++) gW[0][j] += err * xi[j];
          }
        }

        for (let o = 0; o < outDim; o++) {
          b[o] -= (lr * gb[o]) / bs;
          for (let j = 0; j < numFeatures; j++) {
            W[o][j] -= lr * (gW[o][j] / bs + l2 * W[o][j]);
          }
        }
      }

      const wSnap: SerializedWeights = { kind: 'linear', W, b };
      const tr = evaluateSplit(trainX, trainY, wSnap, isClassification, encoded.targetClasses, targetStats);
      const va = evaluateSplit(valX, valY, wSnap, isClassification, encoded.targetClasses, targetStats);
      const metric: EpochMetric = {
        epoch: ep,
        trainLoss: round4(tr.loss),
        valLoss: round4(va.loss),
        trainScore: round4(tr.score),
        valScore: round4(va.score),
        latencyMs: round4(performance.now() - tEp),
      };
      history.push(metric);
      callbacks.onEpoch?.(metric, ep / epochs);
      if (ep % 2 === 0 || ep === epochs) await nextFrame();
    }

    weights = { kind: 'linear', W, b };
    rawImportances = Array.from({ length: numFeatures }, (_, j) =>
      W.reduce((acc, row) => acc + Math.abs(row[j]), 0),
    );
  } else if (config.architecture === 'mlp') {
    const outDim = isClassification ? numClasses : 1;
    const sizes = [numFeatures];
    const hLayers = Math.max(1, Math.min(3, config.hiddenLayers));
    for (let i = 0; i < hLayers; i++) sizes.push(Math.max(4, Math.min(64, config.hiddenUnits)));
    sizes.push(outDim);

    const layers = sizes.slice(0, -1).map((inDim, idx) => {
      const outD = sizes[idx + 1];
      const scale = Math.sqrt(2 / (inDim + outD));
      return {
        W: Array.from({ length: outD }, () =>
          Array.from({ length: inDim }, () => (rng() * 2 - 1) * scale),
        ),
        b: new Array(outD).fill(0),
      };
    });

    // Adam moment buffers
    const mW = layers.map((l) => l.W.map((row) => new Array(row.length).fill(0)));
    const vW = layers.map((l) => l.W.map((row) => new Array(row.length).fill(0)));
    const mB = layers.map((l) => new Array(l.b.length).fill(0));
    const vB = layers.map((l) => new Array(l.b.length).fill(0));
    let tStep = 0;

    const epochs = Math.max(10, Math.min(100, config.epochs));
    const lr = config.learningRate;
    const l2 = config.l2Reg;
    const batchSize = Math.max(8, Math.min(trainX.length, config.batchSize));

    for (let ep = 1; ep <= epochs; ep++) {
      if (callbacks.signal?.aborted) throw new Error('Addestramento interrotto dall’utente.');
      const tEp = performance.now();
      const order = shuffleIndices(trainX.length, rng);

      for (let start = 0; start < order.length; start += batchSize) {
        const end = Math.min(order.length, start + batchSize);
        const bs = end - start;
        const gW = layers.map((l) => l.W.map((row) => new Array(row.length).fill(0)));
        const gB = layers.map((l) => new Array(l.b.length).fill(0));

        for (let idx = start; idx < end; idx++) {
          const i = order[idx];
          const xi = trainX[i];
          const { outputs, cache } = forwardMLP(xi, layers, config.activation);

          let delta: number[];
          if (isClassification) {
            const probs = softmax(outputs);
            delta = probs.map((p, c) => p - (trainY[i] === c ? 1 : 0));
          } else {
            delta = [outputs[0] - trainYNorm[i]];
          }

          for (let l = layers.length - 1; l >= 0; l--) {
            const prevAct = l === 0 ? xi : cache[l - 1].post;
            for (let o = 0; o < layers[l].b.length; o++) {
              gB[l][o] += delta[o];
              for (let j = 0; j < prevAct.length; j++) {
                gW[l][o][j] += delta[o] * prevAct[j];
              }
            }
            if (l > 0) {
              const prevDelta = new Array(prevAct.length).fill(0);
              for (let j = 0; j < prevAct.length; j++) {
                let s = 0;
                for (let o = 0; o < layers[l].b.length; o++) s += layers[l].W[o][j] * delta[o];
                prevDelta[j] = s * activateDeriv(cache[l - 1].pre[j], cache[l - 1].post[j], config.activation);
              }
              delta = prevDelta;
            }
          }
        }

        tStep++;
        for (let l = 0; l < layers.length; l++) {
          for (let o = 0; o < layers[l].b.length; o++) {
            const gbVal = gB[l][o] / bs;
            if (config.optimizer === 'adam') {
              mB[l][o] = 0.9 * mB[l][o] + 0.1 * gbVal;
              vB[l][o] = 0.999 * vB[l][o] + 0.001 * gbVal * gbVal;
              const mHat = mB[l][o] / (1 - Math.pow(0.9, tStep));
              const vHat = vB[l][o] / (1 - Math.pow(0.999, tStep));
              layers[l].b[o] -= (lr * mHat) / (Math.sqrt(vHat) + 1e-8);
            } else {
              layers[l].b[o] -= lr * gbVal;
            }

            for (let j = 0; j < layers[l].W[o].length; j++) {
              const gwVal = gW[l][o][j] / bs + l2 * layers[l].W[o][j];
              if (config.optimizer === 'adam') {
                mW[l][o][j] = 0.9 * mW[l][o][j] + 0.1 * gwVal;
                vW[l][o][j] = 0.999 * vW[l][o][j] + 0.001 * gwVal * gwVal;
                const mHat = mW[l][o][j] / (1 - Math.pow(0.9, tStep));
                const vHat = vW[l][o][j] / (1 - Math.pow(0.999, tStep));
                layers[l].W[o][j] -= (lr * mHat) / (Math.sqrt(vHat) + 1e-8);
              } else {
                layers[l].W[o][j] -= lr * gwVal;
              }
            }
          }
        }
      }

      const wSnap: SerializedWeights = { kind: 'mlp', layers, activation: config.activation };
      const tr = evaluateSplit(trainX, trainY, wSnap, isClassification, encoded.targetClasses, targetStats);
      const va = evaluateSplit(valX, valY, wSnap, isClassification, encoded.targetClasses, targetStats);
      const metric: EpochMetric = {
        epoch: ep,
        trainLoss: round4(tr.loss),
        valLoss: round4(va.loss),
        trainScore: round4(tr.score),
        valScore: round4(va.score),
        latencyMs: round4(performance.now() - tEp),
      };
      history.push(metric);
      callbacks.onEpoch?.(metric, ep / epochs);
      if (ep % 2 === 0 || ep === epochs) await nextFrame();
    }

    weights = { kind: 'mlp', layers, activation: config.activation };
    rawImportances = Array.from({ length: numFeatures }, (_, j) =>
      layers[0].W.reduce((acc, row) => acc + Math.abs(row[j]), 0),
    );
  } else if (config.architecture === 'random_forest') {
    const numTrees = Math.max(3, Math.min(40, config.numTrees));
    const maxDepth = Math.max(2, Math.min(10, config.maxDepth));
    const trees: DecisionTreeNode[] = [];
    const featureGain = new Array(numFeatures).fill(0);

    for (let t = 1; t <= numTrees; t++) {
      if (callbacks.signal?.aborted) throw new Error('Addestramento interrotto dall’utente.');
      const tEp = performance.now();
      const bag = Array.from({ length: trainX.length }, () => Math.floor(rng() * trainX.length));
      const tree = buildDecisionTree(
        trainX,
        trainY,
        bag,
        0,
        maxDepth,
        isClassification,
        numClasses,
        featureGain,
        rng,
      );
      trees.push(tree);
      const wSnap: SerializedWeights = { kind: 'forest', trees };
      const tr = evaluateSplit(trainX, trainY, wSnap, isClassification, encoded.targetClasses, targetStats);
      const va = evaluateSplit(valX, valY, wSnap, isClassification, encoded.targetClasses, targetStats);
      const metric: EpochMetric = {
        epoch: t,
        trainLoss: round4(tr.loss),
        valLoss: round4(va.loss),
        trainScore: round4(tr.score),
        valScore: round4(va.score),
        latencyMs: round4(performance.now() - tEp),
      };
      history.push(metric);
      callbacks.onEpoch?.(metric, t / numTrees);
      await nextFrame();
    }
    weights = { kind: 'forest', trees };
    rawImportances = featureGain;
  } else if (isRecurrentArch(config.architecture)) {
    const outDim = isClassification ? numClasses : 1;
    const recWeights = initRecurrentWeights(
      config.architecture,
      numFeatures,
      outDim,
      config.hiddenUnits,
      config.sequenceLength || 4,
      rng,
    );
    const trainer = createRecurrentTrainer(recWeights);
    const epochs = Math.max(8, Math.min(80, config.epochs));
    const lr = config.learningRate;
    const l2 = config.l2Reg;
    const gradClip = config.gradClip || 1.0;
    const batchSize = Math.max(8, Math.min(trainX.length, config.batchSize));

    for (let ep = 1; ep <= epochs; ep++) {
      if (callbacks.signal?.aborted) throw new Error('Addestramento interrotto dall’utente.');
      const tEp = performance.now();
      const order = shuffleIndices(trainX.length, rng);

      for (let start = 0; start < order.length; start += batchSize) {
        const end = Math.min(order.length, start + batchSize);
        const bx = order.slice(start, end).map((idx) => trainX[idx]);
        const by = order.slice(start, end).map((idx) => (isClassification ? trainY[idx] : trainYNorm[idx]));
        trainRecurrentBatch(
          trainer,
          bx,
          by,
          isClassification,
          numClasses,
          lr,
          l2,
          gradClip,
          config.optimizer,
        );
      }

      const tr = evaluateSplit(trainX, trainY, trainer.weights, isClassification, encoded.targetClasses, targetStats);
      const va = evaluateSplit(valX, valY, trainer.weights, isClassification, encoded.targetClasses, targetStats);
      const metric: EpochMetric = {
        epoch: ep,
        trainLoss: round4(tr.loss),
        valLoss: round4(va.loss),
        trainScore: round4(tr.score),
        valScore: round4(va.score),
        latencyMs: round4(performance.now() - tEp),
      };
      history.push(metric);
      callbacks.onEpoch?.(metric, ep / epochs);
      await nextFrame();
    }

    weights = trainer.weights;
    rawImportances = extractRecurrentFeatureImportance(trainer.weights, numFeatures);
  } else {
    // KNN progressive k evaluation history
    const targetK = Math.max(1, Math.min(15, config.kNeighbors));
    weights = { kind: 'knn', X: trainX, y: trainY, k: targetK };
    const steps = Math.max(5, Math.min(targetK, 12));
    for (let k = 1; k <= steps; k++) {
      if (callbacks.signal?.aborted) throw new Error('Addestramento interrotto dall’utente.');
      const tEp = performance.now();
      const kEval = Math.max(1, Math.round((k / steps) * targetK));
      const wSnap: SerializedWeights = { kind: 'knn', X: trainX, y: trainY, k: kEval };
      const tr = evaluateSplit(trainX, trainY, wSnap, isClassification, encoded.targetClasses, targetStats);
      const va = evaluateSplit(valX, valY, wSnap, isClassification, encoded.targetClasses, targetStats);
      const metric: EpochMetric = {
        epoch: k,
        trainLoss: round4(tr.loss),
        valLoss: round4(va.loss),
        trainScore: round4(tr.score),
        valScore: round4(va.score),
        latencyMs: round4(performance.now() - tEp),
      };
      history.push(metric);
      callbacks.onEpoch?.(metric, k / steps);
      await nextFrame();
    }
    // Estimate importance via correlation/variance separation on normalized X
    rawImportances = Array.from({ length: numFeatures }, (_, j) => {
      const meanY = trainY.reduce((a, b) => a + b, 0) / trainY.length;
      let cov = 0;
      let vx = 0;
      let vy = 0;
      for (let i = 0; i < trainX.length; i++) {
        const dx = trainX[i][j];
        const dy = trainY[i] - meanY;
        cov += dx * dy;
        vx += dx * dx;
        vy += dy * dy;
      }
      return Math.abs(cov / (Math.sqrt(vx * vy) || 1));
    });
  }

  const finalEval = evaluateSplit(valX, valY, weights, isClassification, encoded.targetClasses, targetStats);
  const sortedLat = [...finalEval.latencies].sort((a, b) => a - b);
  const avgLat = sortedLat.reduce((a, b) => a + b, 0) / Math.max(1, sortedLat.length);
  const p95Lat = quantile(sortedLat, 0.95);
  const trainDurationMs = Math.round(performance.now() - startTime);

  const metrics: EvaluationMetrics = {
    taskType: config.taskType,
    primaryScore: round4(finalEval.score),
    primaryLabel: isClassification ? 'Accuratezza' : 'R² Score',
    loss: round4(finalEval.loss),
    accuracy: isClassification ? round4(finalEval.score) : undefined,
    precision: finalEval.precision !== undefined ? round4(finalEval.precision) : undefined,
    recall: finalEval.recall !== undefined ? round4(finalEval.recall) : undefined,
    f1: finalEval.f1 !== undefined ? round4(finalEval.f1) : undefined,
    confusionMatrix: finalEval.confusionMatrix,
    r2: !isClassification ? round4(finalEval.score) : undefined,
    rmse: finalEval.rmse !== undefined ? round4(finalEval.rmse) : undefined,
    mae: finalEval.mae !== undefined ? round4(finalEval.mae) : undefined,
    mape: finalEval.mape !== undefined ? round4(finalEval.mape) : undefined,
    residuals: finalEval.residuals,
    avgLatencyMs: Math.max(0.02, Math.round(avgLat * 1000) / 1000),
    p95LatencyMs: Math.max(0.04, Math.round(p95Lat * 1000) / 1000),
    throughputPerSec: Math.min(250000, Math.round(1000 / Math.max(0.01, avgLat))),
    trainDurationMs,
    sampleCountTrain: trainX.length,
    sampleCountVal: valX.length,
    featureImportances: aggregateFeatureImportance(rawImportances, encoded.featureSpecs),
  };

  const archLabel: Record<TrainingConfig['architecture'], string> = {
    mlp: 'Rete Neurale MLP',
    logistic_regression: 'Regressione Logistica',
    linear_regression: 'Regressione Lineare Ridge',
    random_forest: 'Random Forest',
    knn: 'K-Nearest Neighbors',
    rnn_vanilla: 'RNN Vanilla (Elman)',
    lstm: 'LSTM',
    gru: 'GRU',
    bilstm: 'Bi-LSTM Bidirezionale',
    stacked_lstm: 'Stacked LSTM (2 Layer)',
  };

  return {
    id: `run-${Date.now().toString(36)}`,
    name: `${archLabel[config.architecture]} · ${dataset.name}`,
    datasetId: dataset.id,
    datasetName: dataset.name,
    createdAt: new Date().toISOString(),
    config: { ...config, featureColumns: [...config.featureColumns] },
    metrics,
    history,
    featureSpecs: encoded.featureSpecs,
    scaler,
    targetClasses: encoded.targetClasses,
    targetStats,
    baselines,
    weights,
    isBest: false,
  };
}

export function predictSingleRow(
  model: TrainedModelArtifact,
  row: DataRow,
): {
  label: string;
  confidence?: number;
  probabilities?: { label: string; prob: number }[];
  latencyMs: number;
} {
  const t0 = performance.now();
  const xRaw = encodeRow(row, model.featureSpecs);
  const xScaled = applyScalerRow(xRaw, model.scaler);
  const isClassification = model.config.taskType === 'classification';
  const numClasses = model.targetClasses?.length || 1;
  const out = predictVector(xScaled, model.weights, isClassification, numClasses, model.targetStats);
  const latencyMs = Math.max(0.01, Math.round((performance.now() - t0) * 1000) / 1000);

  if (isClassification && model.targetClasses) {
    let best = 0;
    for (let i = 1; i < out.length; i++) if (out[i] > out[best]) best = i;
    return {
      label: model.targetClasses[best],
      confidence: Math.round(out[best] * 1000) / 10,
      probabilities: model.targetClasses.map((lbl, i) => ({
        label: lbl,
        prob: Math.round(out[i] * 1000) / 10,
      })),
      latencyMs,
    };
  }

  return {
    label: Number(out[0]).toLocaleString('it-IT', { maximumFractionDigits: 2 }),
    latencyMs,
  };
}

export function computeMonitoringBatch(
  model: TrainedModelArtifact,
  dataset: Dataset,
  step: number,
  driftIntensity: number, // 0..1
): {
  point: MonitoringPoint;
  featureDrifts: FeatureDriftReport[];
  errorEvents: number;
} {
  const rng = createRng(step * 997 + Math.round(driftIntensity * 100));
  const validRows = dataset.rows.filter(
    (r) => r[model.config.targetColumn] !== null && r[model.config.targetColumn] !== undefined,
  );
  const batchSize = Math.min(36, Math.max(12, validRows.length));
  const isClassification = model.config.taskType === 'classification';
  const numClasses = model.targetClasses?.length || 1;

  const liveFeatureCols: number[][] = model.featureSpecs.map(() => []);
  const latencies: number[] = [];
  let correctOrSqErr = 0;
  const actuals: number[] = [];
  let errorEvents = 0;

  for (let b = 0; b < batchSize; b++) {
    const src = validRows[Math.floor(rng() * validRows.length)];
    const rawVec = encodeRow(src, model.featureSpecs);

    // Apply controlled covariate drift proportional to driftIntensity
    const driftedVec = rawVec.map((val, j) => {
      const base = model.baselines[j];
      if (!base || model.featureSpecs[j].type !== 'numeric') return val;
      const noise = (rng() - 0.5) * 0.16 * base.std;
      const shift = driftIntensity * (0.9 + (j % 3) * 0.45) * base.std;
      const perturbed = val + shift + noise;
      liveFeatureCols[j].push(perturbed);
      return perturbed;
    });
    // Record one-hot columns
    model.featureSpecs.forEach((s, j) => {
      if (s.type !== 'numeric') liveFeatureCols[j].push(driftedVec[j]);
    });

    const scaled = applyScalerRow(driftedVec, model.scaler);
    const t0 = performance.now();
    const out = predictVector(scaled, model.weights, isClassification, numClasses, model.targetStats);
    // Realistic hardware overhead micro-scale + jitter under drift
    const hwLat = (performance.now() - t0) + 0.35 + (model.config.accelerator === 'cpu' ? 1.15 : 0.25) + rng() * 0.45 + driftIntensity * 1.4;
    latencies.push(hwLat);

    if (isClassification && model.targetClasses) {
      const actualIdx = model.targetClasses.indexOf(String(src[model.config.targetColumn]));
      let predIdx = 0;
      for (let c = 1; c < out.length; c++) if (out[c] > out[predIdx]) predIdx = c;
      if (predIdx === actualIdx) correctOrSqErr++;
      else errorEvents++;
    } else {
      const act = Number(src[model.config.targetColumn]) || 0;
      actuals.push(act);
      const err = act - out[0];
      correctOrSqErr += err * err;
      if (Math.abs(err) > (model.targetStats?.std || 1) * 1.1) errorEvents++;
    }
  }

  let accPct = 0;
  if (isClassification) {
    accPct = (correctOrSqErr / batchSize) * 100;
  } else {
    const meanY = actuals.reduce((a, b) => a + b, 0) / Math.max(1, actuals.length);
    const ssTot = actuals.reduce((a, v) => a + (v - meanY) ** 2, 0) || 1;
    accPct = Math.max(0, Math.min(100, (1 - correctOrSqErr / ssTot) * 100));
  }

  // Real PSI per baseline feature
  const featureDrifts: FeatureDriftReport[] = model.baselines
    .map((base, j) => {
      const vals = liveFeatureCols[j];
      const liveMean = vals.reduce((a, b) => a + b, 0) / Math.max(1, vals.length);
      const meanShiftSigma = Math.abs(liveMean - base.mean) / (base.std || 1);
      const numBins = base.binProbs.length;
      const counts = new Array(numBins).fill(0);
      const min = base.binEdges[0];
      const max = base.binEdges[numBins];
      const span = max - min || 1;

      for (const v of vals) {
        let bin = Math.floor(((v - min) / span) * numBins);
        if (bin < 0) bin = 0;
        if (bin >= numBins) bin = numBins - 1;
        counts[bin]++;
      }

      let psi = 0;
      for (let b = 0; b < numBins; b++) {
        const expected = Math.max(0.005, base.binProbs[b]);
        const actual = Math.max(0.005, counts[b] / Math.max(1, vals.length));
        psi += (actual - expected) * Math.log(actual / expected);
      }
      psi = Math.max(0, Math.round(psi * 1000) / 1000);
      const status: FeatureDriftReport['status'] =
        psi >= 0.25 ? 'critico' : psi >= 0.1 ? 'attenzione' : 'normale';

      return {
        feature: base.name,
        psi,
        meanShiftSigma: Math.round(meanShiftSigma * 100) / 100,
        status,
        baselineMean: Math.round(base.mean * 100) / 100,
        liveMean: Math.round(liveMean * 100) / 100,
      };
    })
    .filter((d) => !d.feature.includes('='))
    .sort((a, b) => b.psi - a.psi);

  const avgPsi =
    featureDrifts.length > 0
      ? featureDrifts.reduce((a, b) => a + b.psi, 0) / featureDrifts.length
      : 0;
  const sortedLat = [...latencies].sort((a, b) => a - b);
  const avgLat = sortedLat.reduce((a, b) => a + b, 0) / Math.max(1, sortedLat.length);
  const p95Lat = quantile(sortedLat, 0.95);

  const point: MonitoringPoint = {
    time: new Date().toLocaleTimeString('it-IT', { hour12: false }),
    step,
    accuracy: Math.round(accPct * 10) / 10,
    latencyMs: Math.round(avgLat * 100) / 100,
    p95LatencyMs: Math.round(p95Lat * 100) / 100,
    driftPsi: Math.round(avgPsi * 1000) / 1000,
    samplesProcessed: batchSize,
    errorRate: Math.round((errorEvents / batchSize) * 1000) / 10,
  };

  return { point, featureDrifts, errorEvents };
}

function round4(n: number): number {
  return Math.round(n * 10000) / 10000;
}
