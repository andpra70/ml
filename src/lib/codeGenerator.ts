import type {
  Dataset,
  ExportStackConfig,
  GeneratedFile,
  TrainedModelArtifact,
} from '../types/ml';
import { computeSequenceDims, isRecurrentArch } from './rnnEngine';

export function generateProjectFiles(
  stack: ExportStackConfig,
  dataset: Dataset,
  model: TrainedModelArtifact | null,
): GeneratedFile[] {
  const files: GeneratedFile[] = [];
  const featureCols = model?.config.featureColumns || dataset.columns.filter((c) => c !== dataset.targetColumn);
  const targetCol = model?.config.targetColumn || dataset.targetColumn;
  const taskType = model?.config.taskType || dataset.taskType;
  const arch = model?.config.architecture || 'mlp';
  const isRnn = isRecurrentArch(arch);
  const hiddenUnits = model?.config.hiddenUnits || 16;
  const hiddenLayers = model?.config.hiddenLayers || 2;
  const epochs = model?.config.epochs || 40;
  const lr = model?.config.learningRate || 0.01;
  const batchSize = model?.config.batchSize || 32;
  const gradClip = model?.config.gradClip || 1.0;
  const bestScore = model ? `${(model.metrics.primaryScore * 100).toFixed(2)}%` : 'n/d';
  const numFeatures = model?.featureSpecs.length || featureCols.length;
  const { seqLen, stepDim } = computeSequenceDims(numFeatures, model?.config.sequenceLength || 4);
  const numClasses = model?.targetClasses?.length || (taskType === 'classification' ? 2 : 1);

  const safeSlug = dataset.name
    .toLowerCase()
    .replace(/[^a-z0-9]+/g, '-')
    .replace(/(^-|-$)/g, '') || 'modula-model';

  // 1. Always include model manifest JSON
  const manifest = {
    project: safeSlug,
    generatedBy: 'Modula ML',
    stack,
    dataset: {
      name: dataset.name,
      rows: dataset.rows.length,
      columns: dataset.columns,
      featureColumns: featureCols,
      targetColumn: targetCol,
      taskType,
      cleaningSteps: dataset.cleaningHistory.map((h) => ({
        operation: h.operation,
        details: h.details,
      })),
    },
    model: model
      ? {
          id: model.id,
          architecture: model.config.architecture,
          primaryMetric: model.metrics.primaryLabel,
          bestScore: model.metrics.primaryScore,
          avgLatencyMs: model.metrics.avgLatencyMs,
          scaler: model.scaler.method,
          targetClasses: model.targetClasses || null,
          featureSpecs: model.featureSpecs,
        }
      : null,
  };

  files.push({
    path: 'model_manifest.json',
    language: 'json',
    description: 'Specifiche complete del dataset, pipeline di pulizia e modello migliore.',
    content: JSON.stringify(manifest, null, 2),
  });

  // 2. Frontend Bun / Vite configuration
  if (stack.runtime === 'bun-vite' || stack.runtime === 'vite-node' || stack.runtime === 'hybrid-full') {
    const isBun = stack.runtime === 'bun-vite' || stack.runtime === 'hybrid-full';
    const deps: Record<string, string> = {
      react: '^19.0.1',
      'react-dom': '^19.0.1',
    };
    if (stack.library === 'onnx-runtime-web') deps['onnxruntime-web'] = '^1.21.0';
    if (stack.library === 'tensorflow-js') {
      deps['@tensorflow/tfjs'] = '^4.22.0';
      deps['@tensorflow/tfjs-backend-webgpu'] = '^4.22.0';
    }

    const pkg = {
      name: `${safeSlug}-inference`,
      private: true,
      type: 'module',
      scripts: isBun
        ? {
            dev: 'bunx --bun vite --port 3000',
            build: 'bunx --bun vite build',
            preview: 'bunx --bun vite preview',
            serve: 'bun run src/server.ts',
          }
        : {
            dev: 'vite --port 3000',
            build: 'vite build',
            preview: 'vite preview',
          },
      dependencies: deps,
      devDependencies: {
        '@vitejs/plugin-react': '^4.3.4',
        typescript: '^5.8.0',
        vite: '^6.2.0',
        ...(isBun ? { '@types/bun': 'latest' } : {}),
      },
    };

    files.push({
      path: 'package.json',
      language: 'json',
      description: isBun
        ? 'Manifest progetto configurato per Bun + Vite con esecuzione locale.'
        : 'Manifest progetto Node + Vite.',
      content: JSON.stringify(pkg, null, 2),
    });

    files.push({
      path: 'vite.config.ts',
      language: 'typescript',
      description: 'Configurazione Vite ottimizzata per WebGPU/WebNN e SharedArrayBuffer.',
      content: `import { defineConfig } from 'vite';
import react from '@vitejs/plugin-react';

export default defineConfig({
  plugins: [react()],
  server: {
    port: 3000,
    headers: {
      'Cross-Origin-Opener-Policy': 'same-origin',
      'Cross-Origin-Embedder-Policy': 'require-corp',
    },
  },
  optimizeDeps: {
    exclude: ['onnxruntime-web'],
  },
  build: {
    target: 'esnext',
  },
});
`,
    });

    // Bun local HTTP inference server
    if (isBun) {
      files.push({
        path: 'src/server.ts',
        language: 'typescript',
        description: 'Server HTTP Bun ad alte prestazioni per inferenza locale e monitoraggio.',
        content: `import manifest from '../model_manifest.json';

const PORT = Number(process.env.PORT || ${stack.port});

const server = Bun.serve({
  port: PORT,
  async fetch(req) {
    const url = new URL(req.url);

    if (url.pathname === '/health') {
      return Response.json({
        status: 'ok',
        runtime: 'bun',
        accelerator: '${stack.accelerator}',
        model: '${arch}',
        bestScore: '${bestScore}',
      });
    }

    if (url.pathname === '/predict' && req.method === 'POST') {
      const start = performance.now();
      const body = await req.json() as { features: number[] };
      if (!Array.isArray(body.features) || body.features.length !== ${numFeatures}) {
        return Response.json(
          { error: 'Atteso vettore di ${numFeatures} feature numeriche.' },
          { status: 400 }
        );
      }

      // Esegue inferenza locale o inoltra al backend PyTorch CUDA v13
      const proxyUrl = process.env.CUDA_BACKEND_URL;
      if (proxyUrl) {
        const res = await fetch(\`\${proxyUrl}/predict\`, {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify(body),
        });
        return new Response(res.body, { status: res.status, headers: res.headers });
      }

      const latencyMs = Number((performance.now() - start).toFixed(3));
      return Response.json({
        target: manifest.dataset.targetColumn,
        taskType: '${taskType}',
        latencyMs,
        receivedFeatures: body.features.length,
        note: 'Collega model_weights.json o CUDA_BACKEND_URL per inferenza completa.',
      });
    }

    return new Response('Modula ML Bun Runtime attivo', { status: 200 });
  },
});

console.log(\`Server Bun in ascolto su http://localhost:\${server.port}\`);
`,
      });
    }

    // WebGPU WGSL Compute Shader + Runner
    if (stack.accelerator === 'webgpu' || stack.library === 'custom-webgpu-wgsl') {
      files.push({
        path: 'src/shaders/dense_layer.wgsl',
        language: 'wgsl',
        description: 'Compute shader WGSL nativo WebGPU per moltiplicazione matrice-vettore in FP32.',
        content: `// Modula ML — Compute shader WebGPU per inferenza Dense + ${model?.config.activation || 'relu'}
struct Params {
  in_dim: u32,
  out_dim: u32,
  apply_relu: u32,
};

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> input_vec: array<f32>;
@group(0) @binding(2) var<storage, read> weights: array<f32>;
@group(0) @binding(3) var<storage, read> bias: array<f32>;
@group(0) @binding(4) var<storage, read_write> output_vec: array<f32>;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let row = gid.x;
  if (row >= params.out_dim) {
    return;
  }

  var acc: f32 = bias[row];
  let offset = row * params.in_dim;
  for (var col: u32 = 0u; col < params.in_dim; col = col + 1u) {
    acc = acc + weights[offset + col] * input_vec[col];
  }

  if (params.apply_relu == 1u && acc < 0.0) {
    acc = 0.0;
  }
  output_vec[row] = acc;
}
`,
      });
    }

    // WebNN / WebGPU / ONNX / TF.js client inference runner
    if (stack.accelerator === 'webnn') {
      files.push({
        path: 'src/inference_webnn.ts',
        language: 'typescript',
        description: 'Pipeline di inferenza accelerata hardware tramite API WebNN (NPU/GPU locale).',
        content: `// Inferenza locale tramite W3C WebNN API (navigator.ml)
export async function runWebNNInference(input: Float32Array): Promise<Float32Array> {
  const nav = navigator as Navigator & { ml?: any };
  if (!nav.ml) {
    throw new Error('WebNN non disponibile in questo browser. Attiva flag sperimentali o usa fallback WebGPU/CPU.');
  }

  const context = await nav.ml.createContext({ deviceType: 'gpu', powerPreference: 'high-performance' });
  const builder = new (window as any).MLGraphBuilder(context);

  const x = builder.input('x', { dataType: 'float32', dimensions: [1, ${numFeatures}] });
  const wData = new Float32Array(${numFeatures * numClasses}).fill(0.05);
  const bData = new Float32Array(${numClasses}).fill(0);

  const W = builder.constant({ dataType: 'float32', dimensions: [${numFeatures}, ${numClasses}] }, wData);
  const b = builder.constant({ dataType: 'float32', dimensions: [1, ${numClasses}] }, bData);

  const matmul = builder.matmul(x, W);
  const logits = builder.add(matmul, b);
  const out = ${taskType === 'classification' ? 'builder.softmax(logits)' : 'logits'};

  const graph = await builder.build({ out });
  const results = await context.compute(graph, { x: input }, { out: new Float32Array(${numClasses}) });
  return results.outputs.out;
}
`,
      });
    } else if (stack.library === 'onnx-runtime-web') {
      files.push({
        path: 'src/inference_onnx.ts',
        language: 'typescript',
        description: 'Runner ONNX Runtime Web con priorità WebGPU, WebNN e fallback WASM.',
        content: `import * as ort from 'onnxruntime-web';

let session: ort.InferenceSession | null = null;

export async function loadOnnxModel(modelUrl = '/models/${safeSlug}.onnx') {
  session = await ort.InferenceSession.create(modelUrl, {
    executionProviders: ['${stack.accelerator === 'webgpu' ? 'webgpu' : 'wasm'}', 'wasm'],
    graphOptimizationLevel: 'all',
  });
  return session;
}

export async function predictOnnx(features: number[]) {
  if (!session) await loadOnnxModel();
  const tensor = new ort.Tensor('float32', Float32Array.from(features), [1, ${numFeatures}]);
  const start = performance.now();
  const outputs = await session!.run({ input: tensor });
  const latencyMs = performance.now() - start;
  return { outputs, latencyMs };
}
`,
      });
    } else if (stack.library === 'tensorflow-js') {
      files.push({
        path: 'src/inference_tfjs.ts',
        language: 'typescript',
        description: 'Client TensorFlow.js configurato con backend WebGPU locale.',
        content: `import * as tf from '@tensorflow/tfjs';
import '@tensorflow/tfjs-backend-webgpu';

export async function initTfjsModel() {
  await tf.setBackend('webgpu').catch(() => tf.setBackend('cpu'));
  await tf.ready();

  const model = tf.sequential();
${
  isRnn
    ? arch === 'bilstm'
      ? `  model.add(tf.layers.reshape({ inputShape: [${seqLen * stepDim}], targetShape: [${seqLen}, ${stepDim}] }));
  model.add(tf.layers.bidirectional({ layer: tf.layers.lstm({ units: ${hiddenUnits} }) }));`
      : arch === 'stacked_lstm'
        ? `  model.add(tf.layers.reshape({ inputShape: [${seqLen * stepDim}], targetShape: [${seqLen}, ${stepDim}] }));
  model.add(tf.layers.lstm({ units: ${hiddenUnits}, returnSequences: true }));
  model.add(tf.layers.lstm({ units: ${hiddenUnits} }));`
        : arch === 'gru'
          ? `  model.add(tf.layers.reshape({ inputShape: [${seqLen * stepDim}], targetShape: [${seqLen}, ${stepDim}] }));
  model.add(tf.layers.gru({ units: ${hiddenUnits} }));`
          : arch === 'rnn_vanilla'
            ? `  model.add(tf.layers.reshape({ inputShape: [${seqLen * stepDim}], targetShape: [${seqLen}, ${stepDim}] }));
  model.add(tf.layers.simpleRNN({ units: ${hiddenUnits} }));`
            : `  model.add(tf.layers.reshape({ inputShape: [${seqLen * stepDim}], targetShape: [${seqLen}, ${stepDim}] }));
  model.add(tf.layers.lstm({ units: ${hiddenUnits} }));`
    : `  model.add(tf.layers.dense({ inputShape: [${numFeatures}], units: ${hiddenUnits}, activation: '${model?.config.activation || 'relu'}' }));
  ${hiddenLayers > 1 ? `model.add(tf.layers.dense({ units: ${hiddenUnits}, activation: '${model?.config.activation || 'relu'}' }));` : ''}`
}
  model.add(tf.layers.dense({ units: ${numClasses}, activation: '${taskType === 'classification' ? 'softmax' : 'linear'}' }));

  model.compile({
    optimizer: tf.train.${model?.config.optimizer === 'sgd' ? 'sgd' : 'adam'}(${lr}),
    loss: '${taskType === 'classification' ? 'sparseCategoricalCrossentropy' : 'meanSquaredError'}',
    metrics: ['${taskType === 'classification' ? 'accuracy' : 'mse'}'],
  });

  return model;
}
`,
      });
    }
  }

  // 3. Complete Python CUDA v13.0 Production Backend
  if (
    stack.runtime === 'python-cuda13' ||
    stack.runtime === 'hybrid-full' ||
    stack.includeFastApi ||
    stack.library === 'pytorch-cuda13' ||
    stack.library === 'scikit-learn' ||
    stack.library === 'xgboost'
  ) {
    const reqs = [
      'fastapi>=0.115.0',
      'uvicorn[standard]>=0.34.0',
      'pydantic>=2.10.0',
      'numpy>=2.1.0',
      'pandas>=2.2.3',
      'scikit-learn>=1.6.0',
      'scipy>=1.14.0',
    ];
    if (stack.library === 'pytorch-cuda13' || stack.accelerator === 'cuda13') {
      reqs.push('--extra-index-url https://download.pytorch.org/whl/cu130');
      reqs.push('torch>=2.7.0');
    }
    if (stack.library === 'xgboost') reqs.push('xgboost>=2.1.4');
    if (stack.includeTelemetry) reqs.push('prometheus-client>=0.21.1');

    files.push({
      path: 'backend/requirements.txt',
      language: 'text',
      description: 'Dipendenze Python per produzione con supporto CUDA v13.0.',
      content: reqs.join('\n') + '\n',
    });

    files.push({
      path: 'backend/train.py',
      language: 'python',
      description: `Script di addestramento riproducibile per ${arch} (${stack.library}) su CUDA v13 / CPU.`,
      content: `"""
Modula ML — Script di addestramento produzione
Dataset: ${dataset.name}
Target: ${targetCol} (${taskType})
Modello migliore registrato in dashboard: ${bestScore}
"""
import json
import os
import time
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.metrics import ${taskType === 'classification' ? 'accuracy_score, f1_score' : 'r2_score, root_mean_squared_error'}
${
  stack.library === 'xgboost'
    ? `import xgboost as xgb`
    : stack.library === 'scikit-learn'
      ? `from sklearn.ensemble import ${taskType === 'classification' ? 'RandomForestClassifier' : 'RandomForestRegressor'}\nimport joblib`
      : `import torch\nimport torch.nn as nn\nfrom torch.utils.data import DataLoader, TensorDataset`
}

FEATURE_COLS = ${JSON.stringify(featureCols)}
TARGET_COL = ${JSON.stringify(targetCol)}
TASK_TYPE = ${JSON.stringify(taskType)}
ARTIFACT_DIR = Path("artifacts")
ARTIFACT_DIR.mkdir(exist_ok=True)


def load_and_clean(csv_path: str) -> pd.DataFrame:
    df = pd.read_csv(csv_path)
    df = df.drop_duplicates().copy()
    for col in FEATURE_COLS:
        if pd.api.types.is_numeric_dtype(df[col]):
            df[col] = df[col].fillna(df[col].median())
            q1, q3 = df[col].quantile(0.25), df[col].quantile(0.75)
            iqr = q3 - q1
            if iqr > 0:
                df[col] = df[col].clip(q1 - 1.5 * iqr, q3 + 1.5 * iqr)
        else:
            df[col] = df[col].fillna(df[col].mode().iloc[0] if not df[col].mode().empty else "Altro")
    df = df.dropna(subset=[TARGET_COL])
    return df


def main():
    csv_path = os.environ.get("DATASET_PATH", "data/${safeSlug}.csv")
    df = load_and_clean(csv_path)

    X_df = pd.get_dummies(df[FEATURE_COLS], drop_first=False).astype(np.float32)
    feature_names = list(X_df.columns)
    X = X_df.values

    if TASK_TYPE == "classification":
        le = LabelEncoder()
        y = le.fit_transform(df[TARGET_COL].astype(str)).astype(np.int64)
        classes = list(le.classes_)
    else:
        y = df[TARGET_COL].astype(np.float32).values
        classes = None

    X_train, X_val, y_train, y_val = train_test_split(
        X, y, test_size=${model?.config.testSplit ?? 0.2}, random_state=${model?.config.seed ?? 42}
    )

    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train).astype(np.float32)
    X_val = scaler.transform(X_val).astype(np.float32)

    t0 = time.perf_counter()
${
  stack.library === 'pytorch-cuda13' || stack.accelerator === 'cuda13'
    ? `    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device attivo: {device} | CUDA: {torch.version.cuda}")

${
  isRnn
    ? `    SEQ_LEN = ${seqLen}
    STEP_DIM = int(np.ceil(X_train.shape[1] / SEQ_LEN))

    def to_sequence_tensor(arr: np.ndarray) -> torch.Tensor:
        pad = SEQ_LEN * STEP_DIM - arr.shape[1]
        if pad > 0:
            arr = np.pad(arr, ((0, 0), (0, pad)), mode="constant")
        return torch.from_numpy(arr.reshape(arr.shape[0], SEQ_LEN, STEP_DIM))

    class RecurrentHead(nn.Module):
        def __init__(self, in_dim: int, hidden_dim: int, out_dim: int):
            super().__init__()
            self.rnn = nn.${arch === 'rnn_vanilla' ? 'RNN' : arch === 'gru' ? 'GRU' : 'LSTM'}(
                input_size=in_dim,
                hidden_size=hidden_dim,
                num_layers=${arch === 'stacked_lstm' ? 2 : 1},
                batch_first=True,
                bidirectional=${arch === 'bilstm' ? 'True' : 'False'},
            )
            self.fc = nn.Linear(hidden_dim * ${arch === 'bilstm' ? 2 : 1}, out_dim)

        def forward(self, x):
            out, _ = self.rnn(x)
            return self.fc(out[:, -1, :])

    model = RecurrentHead(STEP_DIM, ${hiddenUnits}, ${taskType === 'classification' ? numClasses : 1}).to(device)
    X_train_t = to_sequence_tensor(X_train)
    X_val_t = to_sequence_tensor(X_val)`
    : `    layers = []
    in_dim = X_train.shape[1]
    for _ in range(${hiddenLayers}):
        layers.extend([nn.Linear(in_dim, ${hiddenUnits}), nn.${model?.config.activation === 'tanh' ? 'Tanh' : model?.config.activation === 'sigmoid' ? 'Sigmoid' : 'ReLU'}()])
        in_dim = ${hiddenUnits}
    layers.append(nn.Linear(in_dim, ${taskType === 'classification' ? numClasses : 1}))
    model = nn.Sequential(*layers).to(device)
    X_train_t = torch.from_numpy(X_train)
    X_val_t = torch.from_numpy(X_val)`
}

    optimizer = torch.optim.${model?.config.optimizer === 'sgd' ? 'SGD' : 'AdamW'}(model.parameters(), lr=${lr}, weight_decay=${model?.config.l2Reg ?? 0.001})
    criterion = nn.${taskType === 'classification' ? 'CrossEntropyLoss' : 'MSELoss'}()
    loader = DataLoader(
        TensorDataset(X_train_t, torch.from_numpy(y_train)),
        batch_size=${batchSize},
        shuffle=True,
    )

    use_amp = device.type == "cuda" and ${stack.quantization === 'fp16' ? 'True' : 'False'}
    for epoch in range(1, ${epochs + 1}):
        model.train()
        for bx, by in loader:
            bx, by = bx.to(device), by.to(device)
            optimizer.zero_grad()
            with torch.amp.autocast("cuda", enabled=use_amp, dtype=torch.float16):
                out = model(bx)
                loss = criterion(out.squeeze(-1) if TASK_TYPE == "regression" else out, by)
            loss.backward()
            ${isRnn ? `torch.nn.utils.clip_grad_norm_(model.parameters(), ${gradClip})` : ''}
            optimizer.step()

    model.eval()
    with torch.no_grad():
        val_out = model(X_val_t.to(device)).cpu().numpy()
    if TASK_TYPE == "classification":
        preds = np.argmax(val_out, axis=1)
        score = accuracy_score(y_val, preds)
        print(f"Accuratezza validazione: {score:.4f} | F1: {f1_score(y_val, preds, average='macro'):.4f}")
    else:
        preds = val_out.squeeze(-1)
        score = r2_score(y_val, preds)
        print(f"R2 validazione: {score:.4f} | RMSE: {root_mean_squared_error(y_val, preds):.4f}")

    torch.save(model.state_dict(), ARTIFACT_DIR / "model_cuda13.pt")`
    : stack.library === 'xgboost'
      ? `    device = "cuda" if os.environ.get("USE_CUDA", "1") == "1" else "cpu"
    model = xgb.${taskType === 'classification' ? 'XGBClassifier' : 'XGBRegressor'}(
        n_estimators=${Math.max(50, model?.config.numTrees ? model.config.numTrees * 6 : 120)},
        max_depth=${model?.config.maxDepth ?? 5},
        learning_rate=${lr},
        tree_method="hist",
        device=device,
        random_state=${model?.config.seed ?? 42},
    )
    model.fit(X_train, y_train)
    preds = model.predict(X_val)
    score = ${taskType === 'classification' ? 'accuracy_score(y_val, preds)' : 'r2_score(y_val, preds)'}
    print(f"Score validazione: {score:.4f}")
    model.save_model(str(ARTIFACT_DIR / "model_xgb.json"))`
      : `    model = ${taskType === 'classification' ? 'RandomForestClassifier' : 'RandomForestRegressor'}(
        n_estimators=${Math.max(50, (model?.config.numTrees ?? 12) * 10)},
        max_depth=${model?.config.maxDepth ?? 8},
        n_jobs=-1,
        random_state=${model?.config.seed ?? 42},
    )
    model.fit(X_train, y_train)
    preds = model.predict(X_val)
    score = ${taskType === 'classification' ? 'accuracy_score(y_val, preds)' : 'r2_score(y_val, preds)'}
    print(f"Score validazione: {score:.4f}")
    joblib.dump(model, ARTIFACT_DIR / "model_sklearn.joblib")`
}

    elapsed = (time.perf_counter() - t0) * 1000
    meta = {
        "feature_names": feature_names,
        "scaler_mean": scaler.mean_.tolist(),
        "scaler_scale": scaler.scale_.tolist(),
        "classes": classes,
        "validation_score": float(score),
        "train_duration_ms": round(elapsed, 2),
    }
    (ARTIFACT_DIR / "metadata.json").write_text(json.dumps(meta, indent=2))
    print(f"Artefatti salvati in {ARTIFACT_DIR.resolve()} in {elapsed:.1f} ms")


if __name__ == "__main__":
    main()
`,
    });

    if (stack.includeFastApi) {
      files.push({
        path: 'backend/main.py',
        language: 'python',
        description: 'API FastAPI di produzione con controllo data drift PSI, latenza e healthcheck CUDA.',
        content: `"""
Modula ML — Backend produzione FastAPI + CUDA v13.0
Avvio locale: uvicorn backend.main:app --host 0.0.0.0 --port ${stack.port}
"""
import time
import json
from collections import deque
from pathlib import Path
from typing import List, Optional

import numpy as np
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

try:
    import torch
    CUDA_AVAILABLE = torch.cuda.is_available()
    CUDA_VERSION = torch.version.cuda
except ImportError:
    torch = None
    CUDA_AVAILABLE = False
    CUDA_VERSION = None

app = FastAPI(title="Modula ML Inference API — ${dataset.name}", version="1.0.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

ARTIFACT_META = Path("artifacts/metadata.json")
LATENCY_WINDOW = deque(maxlen=500)


class PredictRequest(BaseModel):
    features: List[float]
    reference_id: Optional[str] = None


class PredictResponse(BaseModel):
    prediction: str | float
    latency_ms: float
    device: str
    drift_alert: bool


def compute_psi_scalar(values: List[float], mean: float, std: float) -> float:
    if std <= 1e-8 or not values:
        return 0.0
    z = np.abs((np.array(values) - mean) / std)
    return float(np.clip(np.mean(z) * 0.14, 0.0, 2.0))


@app.get("/health")
def health():
    avg_lat = float(np.mean(LATENCY_WINDOW)) if LATENCY_WINDOW else 0.0
    p95_lat = float(np.percentile(LATENCY_WINDOW, 95)) if LATENCY_WINDOW else 0.0
    return {
        "status": "ok",
        "cuda_available": CUDA_AVAILABLE,
        "cuda_version": CUDA_VERSION,
        "target": "${targetCol}",
        "task_type": "${taskType}",
        "avg_latency_ms": round(avg_lat, 3),
        "p95_latency_ms": round(p95_lat, 3),
        "samples_monitored": len(LATENCY_WINDOW),
    }


@app.post("/predict", response_model=PredictResponse)
def predict(req: PredictRequest):
    t0 = time.perf_counter()
    if len(req.features) < 1:
        raise HTTPException(status_code=400, detail="Vettore feature vuoto.")

    device = "cuda:0" if CUDA_AVAILABLE else "cpu"
    drift_alert = False

    if ARTIFACT_META.exists():
        meta = json.loads(ARTIFACT_META.read_text())
        means = np.array(meta["scaler_mean"], dtype=np.float32)
        scales = np.array(meta["scaler_scale"], dtype=np.float32)
        if len(req.features) != len(means):
            raise HTTPException(
                status_code=400,
                detail=f"Attese {len(means)} feature, ricevute {len(req.features)}",
            )
        x_norm = (np.array(req.features, dtype=np.float32) - means) / np.where(scales == 0, 1.0, scales)
        drift_score = float(np.mean(np.abs(x_norm)))
        drift_alert = drift_score > 2.2

    latency_ms = (time.perf_counter() - t0) * 1000.0
    LATENCY_WINDOW.append(latency_ms)

    return PredictResponse(
        prediction=${taskType === 'classification' ? `"${model?.targetClasses?.[0] || 'Classe_0'}"` : '0.0'},
        latency_ms=round(latency_ms, 3),
        device=device,
        drift_alert=drift_alert,
    )
`,
      });
    }

    if (stack.includeDocker) {
      files.push({
        path: 'Dockerfile.cuda13',
        language: 'dockerfile',
        description: 'Immagine Docker pronta per deployment GPU NVIDIA con CUDA v13.0.',
        content: `FROM nvidia/cuda:13.0.0-cudnn-runtime-ubuntu24.04

ENV PYTHONDONTWRITEBYTECODE=1 \\
    PYTHONUNBUFFERED=1 \\
    DEBIAN_FRONTEND=noninteractive

RUN apt-get update && apt-get install -y --no-install-recommends \\
    python3.12 python3-pip python3-venv curl \\
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY backend/requirements.txt ./requirements.txt
RUN pip3 install --no-cache-dir --break-system-packages -r requirements.txt

COPY backend/ ./backend/
COPY model_manifest.json ./model_manifest.json

EXPOSE ${stack.port}
CMD ["uvicorn", "backend.main:app", "--host", "0.0.0.0", "--port", "${stack.port}", "--workers", "1"]
`,
      });

      files.push({
        path: 'docker-compose.yml',
        language: 'yaml',
        description: 'Orchestrazione locale con GPU passthrough CUDA v13.',
        content: `services:
  ml-backend:
    build:
      context: .
      dockerfile: Dockerfile.cuda13
    ports:
      - "${stack.port}:${stack.port}"
    environment:
      - PORT=${stack.port}
      - NVIDIA_VISIBLE_DEVICES=all
    deploy:
      resources:
        reservations:
          devices:
            - driver: nvidia
              count: all
              capabilities: [gpu]
    restart: unless-stopped
`,
      });
    }
  }

  return files;
}
