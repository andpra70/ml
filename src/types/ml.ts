export type DataValue = string | number | boolean | null;
export type DataRow = Record<string, DataValue>;

export type ColumnType = 'numeric' | 'categorical' | 'boolean';

export interface ColumnProfile {
  name: string;
  type: ColumnType;
  totalCount: number;
  missingCount: number;
  uniqueCount: number;
  mean?: number;
  std?: number;
  min?: number;
  max?: number;
  median?: number;
  q1?: number;
  q3?: number;
  outlierCount?: number;
  topValues: { value: string; count: number }[];
  histogram?: { bin: string; count: number; min: number; max: number }[];
}

export interface Dataset {
  id: string;
  name: string;
  sourceFormat: 'csv' | 'tsv' | 'json' | 'jsonl' | 'sample';
  description: string;
  columns: string[];
  rows: DataRow[];
  originalRows: DataRow[];
  originalColumns: string[];
  targetColumn: string;
  taskType: TaskType;
  createdAt: string;
  cleaningHistory: CleaningAction[];
}

export type TaskType = 'classification' | 'regression';

export interface CleaningAction {
  id: string;
  timestamp: string;
  operation: string;
  details: string;
  affectedRows: number;
  affectedColumns: number;
}

export type MissingStrategy = 'mean' | 'median' | 'mode' | 'drop';
export type ScalingMethod = 'none' | 'standard' | 'minmax' | 'robust';
export type OutlierMethod = 'clip_iqr' | 'remove_iqr';

export type ModelArchitecture =
  | 'mlp'
  | 'logistic_regression'
  | 'linear_regression'
  | 'random_forest'
  | 'knn'
  | 'rnn_vanilla'
  | 'lstm'
  | 'gru'
  | 'bilstm'
  | 'stacked_lstm';

export type ActivationType = 'relu' | 'tanh' | 'sigmoid';
export type OptimizerType = 'adam' | 'sgd';
export type AcceleratorBackend = 'webgpu' | 'webnn' | 'wasm' | 'cpu';

export interface TrainingConfig {
  architecture: ModelArchitecture;
  taskType: TaskType;
  featureColumns: string[];
  targetColumn: string;
  testSplit: number; // 0.1 to 0.4
  scaling: ScalingMethod;
  epochs: number;
  learningRate: number;
  batchSize: number;
  hiddenUnits: number;
  hiddenLayers: number;
  activation: ActivationType;
  optimizer: OptimizerType;
  l2Reg: number;
  dropout: number;
  numTrees: number;
  maxDepth: number;
  kNeighbors: number;
  sequenceLength: number;
  gradClip: number;
  accelerator: AcceleratorBackend;
  seed: number;
}

export interface PipelineBlock {
  id: string;
  category: 'input' | 'preprocess' | 'model' | 'hyperparam' | 'evaluation';
  label: string;
  description: string;
  configKey: string;
  configValue: string;
}

export interface EpochMetric {
  epoch: number;
  trainLoss: number;
  valLoss: number;
  trainScore: number; // accuracy (0-1) or R2
  valScore: number;
  latencyMs: number;
}

export interface FeatureImportance {
  feature: string;
  importance: number; // normalized 0..1
}

export interface ConfusionMatrixData {
  labels: string[];
  matrix: number[][]; // [actual][predicted]
}

export interface ResidualPoint {
  actual: number;
  predicted: number;
  error: number;
}

export interface EvaluationMetrics {
  taskType: TaskType;
  primaryScore: number; // accuracy for classification, R2 for regression
  primaryLabel: string;
  loss: number;
  // Classification
  accuracy?: number;
  precision?: number;
  recall?: number;
  f1?: number;
  confusionMatrix?: ConfusionMatrixData;
  // Regression
  r2?: number;
  rmse?: number;
  mae?: number;
  mape?: number;
  residuals?: ResidualPoint[];
  // Operational
  avgLatencyMs: number;
  p95LatencyMs: number;
  throughputPerSec: number;
  trainDurationMs: number;
  sampleCountTrain: number;
  sampleCountVal: number;
  featureImportances: FeatureImportance[];
}

export interface ScalerStats {
  method: ScalingMethod;
  means: number[];
  stds: number[];
  mins: number[];
  maxs: number[];
  medians: number[];
  iqrs: number[];
}

export interface FeatureBaseline {
  name: string;
  mean: number;
  std: number;
  min: number;
  max: number;
  binEdges: number[];
  binProbs: number[];
}

export interface EncodedFeatureSpec {
  sourceColumn: string;
  encodedName: string;
  type: 'numeric' | 'onehot';
  category?: string;
}

export interface TrainedModelArtifact {
  id: string;
  name: string;
  datasetId: string;
  datasetName: string;
  createdAt: string;
  config: TrainingConfig;
  metrics: EvaluationMetrics;
  history: EpochMetric[];
  featureSpecs: EncodedFeatureSpec[];
  scaler: ScalerStats;
  targetClasses?: string[];
  targetStats?: { mean: number; std: number };
  baselines: FeatureBaseline[];
  weights: SerializedWeights;
  isBest: boolean;
}

export interface VanillaRnnCellWeights {
  Wxh: number[][]; // [H][inDim]
  Whh: number[][]; // [H][H]
  bh: number[]; // [H]
}

export interface LstmCellWeights {
  // Gate matrices stored as [H][inDim + H] on concatenated [x_t, h_{t-1}]
  Wf: number[][]; bf: number[];
  Wi: number[][]; bi: number[];
  Wc: number[][]; bc: number[];
  Wo: number[][]; bo: number[];
}

export interface GruCellWeights {
  // Gate matrices stored as [H][inDim + H]
  Wz: number[][]; bz: number[];
  Wr: number[][]; br: number[];
  Wh: number[][]; bh: number[];
}

export type RecurrentWeights =
  | {
      kind: 'rnn_vanilla';
      seqLen: number;
      stepDim: number;
      hiddenSize: number;
      cell: VanillaRnnCellWeights;
      Wo: number[][];
      bo: number[];
    }
  | {
      kind: 'lstm';
      seqLen: number;
      stepDim: number;
      hiddenSize: number;
      cell: LstmCellWeights;
      Wo: number[][];
      bo: number[];
    }
  | {
      kind: 'gru';
      seqLen: number;
      stepDim: number;
      hiddenSize: number;
      cell: GruCellWeights;
      Wo: number[][];
      bo: number[];
    }
  | {
      kind: 'bilstm';
      seqLen: number;
      stepDim: number;
      hiddenSize: number;
      fwdCell: LstmCellWeights;
      bwdCell: LstmCellWeights;
      Wo: number[][]; // [outDim][2 * H]
      bo: number[];
    }
  | {
      kind: 'stacked_lstm';
      seqLen: number;
      stepDim: number;
      hiddenSize: number;
      cell1: LstmCellWeights;
      cell2: LstmCellWeights;
      Wo: number[][];
      bo: number[];
    };

export type SerializedWeights =
  | {
      kind: 'linear';
      // rows = numOutputs (1 for regression/binary, C for multiclass), cols = numFeatures
      W: number[][];
      b: number[];
    }
  | {
      kind: 'mlp';
      layers: { W: number[][]; b: number[] }[];
      activation: ActivationType;
    }
  | {
      kind: 'forest';
      trees: DecisionTreeNode[];
    }
  | {
      kind: 'knn';
      X: number[][];
      y: number[];
      k: number;
    }
  | RecurrentWeights;

export interface DecisionTreeNode {
  leaf: boolean;
  value?: number[]; // class probs or [regValue]
  featureIndex?: number;
  threshold?: number;
  left?: DecisionTreeNode;
  right?: DecisionTreeNode;
}

export interface MonitoringPoint {
  time: string;
  step: number;
  accuracy: number; // % or R2%
  latencyMs: number;
  p95LatencyMs: number;
  driftPsi: number;
  samplesProcessed: number;
  errorRate: number;
}

export interface FeatureDriftReport {
  feature: string;
  psi: number;
  meanShiftSigma: number;
  status: 'normale' | 'attenzione' | 'critico';
  baselineMean: number;
  liveMean: number;
}

export type LogLevel = 'info' | 'success' | 'warning' | 'error';
export type LogCategory = 'sistema' | 'dataset' | 'training' | 'monitoraggio' | 'export';

export interface LogEntry {
  id: string;
  timestamp: string;
  level: LogLevel;
  category: LogCategory;
  message: string;
  details?: string;
}

export interface HardwareCapabilities {
  webgpu: boolean;
  webgpuAdapter?: string;
  webnn: boolean;
  wasm: boolean;
  wasmSimd: boolean;
  cpuCores: number;
  deviceMemoryGb: number | null;
  userAgentShort: string;
}

export type RuntimeStack = 'bun-vite' | 'vite-node' | 'python-cuda13' | 'hybrid-full';
export type MLLibrary =
  | 'pytorch-cuda13'
  | 'onnx-runtime-web'
  | 'tensorflow-js'
  | 'scikit-learn'
  | 'xgboost'
  | 'custom-webgpu-wgsl';

export interface ExportStackConfig {
  runtime: RuntimeStack;
  library: MLLibrary;
  accelerator: AcceleratorBackend | 'cuda13';
  includeDocker: boolean;
  includeFastApi: boolean;
  includeTelemetry: boolean;
  quantization: 'fp32' | 'fp16' | 'int8';
  port: number;
}

export interface GeneratedFile {
  path: string;
  language: 'typescript' | 'python' | 'json' | 'dockerfile' | 'yaml' | 'wgsl' | 'text' | 'toml';
  description: string;
  content: string;
}

export type NavSection =
  | 'monitoring'
  | 'dataset'
  | 'builder'
  | 'graph'
  | 'export'
  | 'registry';
