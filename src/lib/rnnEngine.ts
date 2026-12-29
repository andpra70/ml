import type {
  GruCellWeights,
  LstmCellWeights,
  OptimizerType,
  RecurrentWeights,
  VanillaRnnCellWeights,
} from '../types/ml';

export type RecurrentArch = 'rnn_vanilla' | 'lstm' | 'gru' | 'bilstm' | 'stacked_lstm';

export function isRecurrentArch(arch: string): arch is RecurrentArch {
  return (
    arch === 'rnn_vanilla' ||
    arch === 'lstm' ||
    arch === 'gru' ||
    arch === 'bilstm' ||
    arch === 'stacked_lstm'
  );
}

function sigmoid(x: number): number {
  const c = Math.max(-40, Math.min(40, x));
  return 1 / (1 + Math.exp(-c));
}

function zerosMat(rows: number, cols: number): number[][] {
  return Array.from({ length: rows }, () => new Array(cols).fill(0));
}

function randMat(rows: number, cols: number, rng: () => number, scale: number): number[][] {
  return Array.from({ length: rows }, () =>
    Array.from({ length: cols }, () => (rng() * 2 - 1) * scale),
  );
}

function matVecAddBias(W: number[][], x: number[], b: number[]): number[] {
  const out = new Array(b.length);
  for (let i = 0; i < b.length; i++) {
    let s = b[i];
    const wi = W[i];
    for (let j = 0; j < x.length; j++) s += wi[j] * x[j];
    out[i] = s;
  }
  return out;
}

export function vectorToSequence(x: number[], seqLen: number, stepDim: number): number[][] {
  const seq: number[][] = [];
  for (let t = 0; t < seqLen; t++) {
    const step = new Array(stepDim).fill(0);
    for (let k = 0; k < stepDim; k++) {
      const idx = t * stepDim + k;
      if (idx < x.length) step[k] = x[idx];
    }
    seq.push(step);
  }
  return seq;
}

export function computeSequenceDims(numFeatures: number, desiredSeqLen: number): {
  seqLen: number;
  stepDim: number;
} {
  const seqLen = Math.max(2, Math.min(8, Math.min(Math.max(2, numFeatures), desiredSeqLen || 4)));
  const stepDim = Math.max(1, Math.ceil(numFeatures / seqLen));
  return { seqLen, stepDim };
}

// ---------- Cell Initializers ----------

function initVanillaCell(inDim: number, H: number, rng: () => number): VanillaRnnCellWeights {
  const s = Math.sqrt(1 / Math.max(1, inDim + H));
  return {
    Wxh: randMat(H, inDim, rng, s),
    Whh: randMat(H, H, rng, s * 0.8),
    bh: new Array(H).fill(0),
  };
}

function initLstmCell(inDim: number, H: number, rng: () => number): LstmCellWeights {
  const concatDim = inDim + H;
  const s = Math.sqrt(1 / Math.max(1, concatDim));
  return {
    Wf: randMat(H, concatDim, rng, s),
    bf: new Array(H).fill(1.0), // positive forget bias for stable gradient flow
    Wi: randMat(H, concatDim, rng, s),
    bi: new Array(H).fill(0),
    Wc: randMat(H, concatDim, rng, s),
    bc: new Array(H).fill(0),
    Wo: randMat(H, concatDim, rng, s),
    bo: new Array(H).fill(0),
  };
}

function initGruCell(inDim: number, H: number, rng: () => number): GruCellWeights {
  const concatDim = inDim + H;
  const s = Math.sqrt(1 / Math.max(1, concatDim));
  return {
    Wz: randMat(H, concatDim, rng, s),
    bz: new Array(H).fill(0.5),
    Wr: randMat(H, concatDim, rng, s),
    br: new Array(H).fill(0),
    Wh: randMat(H, concatDim, rng, s),
    bh: new Array(H).fill(0),
  };
}

export function initRecurrentWeights(
  arch: RecurrentArch,
  numFeatures: number,
  outDim: number,
  hiddenSize: number,
  desiredSeqLen: number,
  rng: () => number,
): RecurrentWeights {
  const H = Math.max(4, Math.min(32, hiddenSize));
  const { seqLen, stepDim } = computeSequenceDims(numFeatures, desiredSeqLen);
  const outInDim = arch === 'bilstm' ? H * 2 : H;
  const sOut = Math.sqrt(2 / (outInDim + outDim));
  const Wo = randMat(outDim, outInDim, rng, sOut);
  const bo = new Array(outDim).fill(0);

  if (arch === 'rnn_vanilla') {
    return { kind: 'rnn_vanilla', seqLen, stepDim, hiddenSize: H, cell: initVanillaCell(stepDim, H, rng), Wo, bo };
  }
  if (arch === 'lstm') {
    return { kind: 'lstm', seqLen, stepDim, hiddenSize: H, cell: initLstmCell(stepDim, H, rng), Wo, bo };
  }
  if (arch === 'gru') {
    return { kind: 'gru', seqLen, stepDim, hiddenSize: H, cell: initGruCell(stepDim, H, rng), Wo, bo };
  }
  if (arch === 'bilstm') {
    return {
      kind: 'bilstm',
      seqLen,
      stepDim,
      hiddenSize: H,
      fwdCell: initLstmCell(stepDim, H, rng),
      bwdCell: initLstmCell(stepDim, H, rng),
      Wo,
      bo,
    };
  }
  return {
    kind: 'stacked_lstm',
    seqLen,
    stepDim,
    hiddenSize: H,
    cell1: initLstmCell(stepDim, H, rng),
    cell2: initLstmCell(H, H, rng),
    Wo,
    bo,
  };
}

// ---------- Forward Passes ----------

interface VanillaCacheStep {
  x: number[];
  hPrev: number[];
  h: number[];
}

function forwardVanillaSeq(seq: number[][], cell: VanillaRnnCellWeights): {
  hs: number[][];
  cache: VanillaCacheStep[];
} {
  const H = cell.bh.length;
  let hPrev = new Array(H).fill(0);
  const hs: number[][] = [];
  const cache: VanillaCacheStep[] = [];
  for (let t = 0; t < seq.length; t++) {
    const x = seq[t];
    const h = new Array(H);
    for (let i = 0; i < H; i++) {
      let s = cell.bh[i];
      for (let j = 0; j < x.length; j++) s += cell.Wxh[i][j] * x[j];
      for (let j = 0; j < H; j++) s += cell.Whh[i][j] * hPrev[j];
      h[i] = Math.tanh(s);
    }
    hs.push(h);
    cache.push({ x, hPrev, h });
    hPrev = h;
  }
  return { hs, cache };
}

interface LstmCacheStep {
  concat: number[];
  cPrev: number[];
  f: number[];
  i: number[];
  cHat: number[];
  c: number[];
  o: number[];
  tanhC: number[];
  h: number[];
}

function forwardLstmSeq(seq: number[][], cell: LstmCellWeights): {
  hs: number[][];
  cache: LstmCacheStep[];
} {
  const H = cell.bf.length;
  let hPrev = new Array(H).fill(0);
  let cPrev = new Array(H).fill(0);
  const hs: number[][] = [];
  const cache: LstmCacheStep[] = [];

  for (let t = 0; t < seq.length; t++) {
    const concat = [...seq[t], ...hPrev];
    const f = matVecAddBias(cell.Wf, concat, cell.bf).map(sigmoid);
    const i = matVecAddBias(cell.Wi, concat, cell.bi).map(sigmoid);
    const cHat = matVecAddBias(cell.Wc, concat, cell.bc).map(Math.tanh);
    const o = matVecAddBias(cell.Wo, concat, cell.bo).map(sigmoid);
    const c = new Array(H);
    const tanhC = new Array(H);
    const h = new Array(H);
    for (let k = 0; k < H; k++) {
      c[k] = f[k] * cPrev[k] + i[k] * cHat[k];
      tanhC[k] = Math.tanh(c[k]);
      h[k] = o[k] * tanhC[k];
    }
    hs.push(h);
    cache.push({ concat, cPrev, f, i, cHat, c, o, tanhC, h });
    hPrev = h;
    cPrev = c;
  }
  return { hs, cache };
}

interface GruCacheStep {
  x: number[];
  hPrev: number[];
  concat: number[];
  concatR: number[];
  z: number[];
  r: number[];
  hHat: number[];
  h: number[];
}

function forwardGruSeq(seq: number[][], cell: GruCellWeights): {
  hs: number[][];
  cache: GruCacheStep[];
} {
  const H = cell.bz.length;
  let hPrev = new Array(H).fill(0);
  const hs: number[][] = [];
  const cache: GruCacheStep[] = [];

  for (let t = 0; t < seq.length; t++) {
    const x = seq[t];
    const concat = [...x, ...hPrev];
    const z = matVecAddBias(cell.Wz, concat, cell.bz).map(sigmoid);
    const r = matVecAddBias(cell.Wr, concat, cell.br).map(sigmoid);
    const concatR = [...x, ...hPrev.map((v, k) => v * r[k])];
    const hHat = matVecAddBias(cell.Wh, concatR, cell.bh).map(Math.tanh);
    const h = new Array(H);
    for (let k = 0; k < H; k++) {
      h[k] = (1 - z[k]) * hPrev[k] + z[k] * hHat[k];
    }
    hs.push(h);
    cache.push({ x, hPrev, concat, concatR, z, r, hHat, h });
    hPrev = h;
  }
  return { hs, cache };
}

export function forwardRecurrentLogits(x: number[], weights: RecurrentWeights): number[] {
  const seq = vectorToSequence(x, weights.seqLen, weights.stepDim);

  if (weights.kind === 'rnn_vanilla') {
    const { hs } = forwardVanillaSeq(seq, weights.cell);
    return matVecAddBias(weights.Wo, hs[hs.length - 1], weights.bo);
  }
  if (weights.kind === 'lstm') {
    const { hs } = forwardLstmSeq(seq, weights.cell);
    return matVecAddBias(weights.Wo, hs[hs.length - 1], weights.bo);
  }
  if (weights.kind === 'gru') {
    const { hs } = forwardGruSeq(seq, weights.cell);
    return matVecAddBias(weights.Wo, hs[hs.length - 1], weights.bo);
  }
  if (weights.kind === 'bilstm') {
    const fwd = forwardLstmSeq(seq, weights.fwdCell);
    const bwd = forwardLstmSeq([...seq].reverse(), weights.bwdCell);
    const feat = [...fwd.hs[fwd.hs.length - 1], ...bwd.hs[bwd.hs.length - 1]];
    return matVecAddBias(weights.Wo, feat, weights.bo);
  }
  const l1 = forwardLstmSeq(seq, weights.cell1);
  const l2 = forwardLstmSeq(l1.hs, weights.cell2);
  return matVecAddBias(weights.Wo, l2.hs[l2.hs.length - 1], weights.bo);
}

// ---------- Backward (BPTT) Accumulators ----------

function zeroVanillaGrad(cell: VanillaRnnCellWeights): VanillaRnnCellWeights {
  return {
    Wxh: zerosMat(cell.Wxh.length, cell.Wxh[0].length),
    Whh: zerosMat(cell.Whh.length, cell.Whh[0].length),
    bh: new Array(cell.bh.length).fill(0),
  };
}

function backwardVanillaSeq(
  cache: VanillaCacheStep[],
  cell: VanillaRnnCellWeights,
  dHLast: number[],
  grad: VanillaRnnCellWeights,
): void {
  const H = cell.bh.length;
  let dHNext = [...dHLast];
  for (let t = cache.length - 1; t >= 0; t--) {
    const st = cache[t];
    const dRaw = new Array(H);
    for (let i = 0; i < H; i++) {
      dRaw[i] = dHNext[i] * (1 - st.h[i] * st.h[i]);
      grad.bh[i] += dRaw[i];
      for (let j = 0; j < st.x.length; j++) grad.Wxh[i][j] += dRaw[i] * st.x[j];
      for (let j = 0; j < H; j++) grad.Whh[i][j] += dRaw[i] * st.hPrev[j];
    }
    const dHPrev = new Array(H).fill(0);
    for (let j = 0; j < H; j++) {
      let s = 0;
      for (let i = 0; i < H; i++) s += cell.Whh[i][j] * dRaw[i];
      dHPrev[j] = s;
    }
    dHNext = dHPrev;
  }
}

function zeroLstmGrad(cell: LstmCellWeights): LstmCellWeights {
  const H = cell.Wf.length;
  const C = cell.Wf[0].length;
  return {
    Wf: zerosMat(H, C), bf: new Array(H).fill(0),
    Wi: zerosMat(H, C), bi: new Array(H).fill(0),
    Wc: zerosMat(H, C), bc: new Array(H).fill(0),
    Wo: zerosMat(H, C), bo: new Array(H).fill(0),
  };
}

function backwardLstmSeq(
  cache: LstmCacheStep[],
  cell: LstmCellWeights,
  dHs: number[][], // gradient injected at each step t (mostly only last step for many-to-one)
  grad: LstmCellWeights,
  returnInputGrads = false,
): number[][] | null {
  const H = cell.bf.length;
  const concatDim = cell.Wf[0].length;
  const inDim = concatDim - H;
  let dHNext = new Array(H).fill(0);
  let dCNext = new Array(H).fill(0);
  const dInputs = returnInputGrads ? Array.from({ length: cache.length }, () => new Array(inDim).fill(0)) : null;

  for (let t = cache.length - 1; t >= 0; t--) {
    const st = cache[t];
    const dH = new Array(H);
    const dC = new Array(H);
    const dO = new Array(H);
    const dF = new Array(H);
    const dI = new Array(H);
    const dCHat = new Array(H);

    for (let k = 0; k < H; k++) {
      dH[k] = dHNext[k] + (dHs[t]?.[k] || 0);
      dO[k] = dH[k] * st.tanhC[k] * st.o[k] * (1 - st.o[k]);
      dC[k] = dCNext[k] + dH[k] * st.o[k] * (1 - st.tanhC[k] * st.tanhC[k]);
      dF[k] = dC[k] * st.cPrev[k] * st.f[k] * (1 - st.f[k]);
      dI[k] = dC[k] * st.cHat[k] * st.i[k] * (1 - st.i[k]);
      dCHat[k] = dC[k] * st.i[k] * (1 - st.cHat[k] * st.cHat[k]);
      dCNext[k] = dC[k] * st.f[k];

      grad.bf[k] += dF[k];
      grad.bi[k] += dI[k];
      grad.bc[k] += dCHat[k];
      grad.bo[k] += dO[k];
      for (let j = 0; j < concatDim; j++) {
        const cv = st.concat[j];
        grad.Wf[k][j] += dF[k] * cv;
        grad.Wi[k][j] += dI[k] * cv;
        grad.Wc[k][j] += dCHat[k] * cv;
        grad.Wo[k][j] += dO[k] * cv;
      }
    }

    const dConcat = new Array(concatDim).fill(0);
    for (let j = 0; j < concatDim; j++) {
      let s = 0;
      for (let k = 0; k < H; k++) {
        s += cell.Wf[k][j] * dF[k] + cell.Wi[k][j] * dI[k] + cell.Wc[k][j] * dCHat[k] + cell.Wo[k][j] * dO[k];
      }
      dConcat[j] = s;
    }

    if (dInputs) {
      for (let j = 0; j < inDim; j++) dInputs[t][j] = dConcat[j];
    }
    dHNext = dConcat.slice(inDim);
  }
  return dInputs;
}

function zeroGruGrad(cell: GruCellWeights): GruCellWeights {
  const H = cell.Wz.length;
  const C = cell.Wz[0].length;
  return {
    Wz: zerosMat(H, C), bz: new Array(H).fill(0),
    Wr: zerosMat(H, C), br: new Array(H).fill(0),
    Wh: zerosMat(H, C), bh: new Array(H).fill(0),
  };
}

function backwardGruSeq(
  cache: GruCacheStep[],
  cell: GruCellWeights,
  dHLast: number[],
  grad: GruCellWeights,
): void {
  const H = cell.bz.length;
  const inDim = cell.Wz[0].length - H;
  const concatDim = inDim + H;
  let dHNext = [...dHLast];

  for (let t = cache.length - 1; t >= 0; t--) {
    const st = cache[t];
    const dHHat = new Array(H);
    const dZ = new Array(H);
    const dHPrev = new Array(H).fill(0);

    for (let k = 0; k < H; k++) {
      const dh = dHNext[k];
      dHPrev[k] += dh * (1 - st.z[k]);
      dZ[k] = dh * (st.hHat[k] - st.hPrev[k]) * st.z[k] * (1 - st.z[k]);
      dHHat[k] = dh * st.z[k] * (1 - st.hHat[k] * st.hHat[k]);

      grad.bz[k] += dZ[k];
      grad.bh[k] += dHHat[k];
      for (let j = 0; j < concatDim; j++) {
        grad.Wz[k][j] += dZ[k] * st.concat[j];
        grad.Wh[k][j] += dHHat[k] * st.concatR[j];
      }
    }

    const dR = new Array(H).fill(0);
    for (let k = 0; k < H; k++) {
      let s = 0;
      for (let i = 0; i < H; i++) s += cell.Wh[i][inDim + k] * dHHat[i];
      dHPrev[k] += s * st.r[k];
      dR[k] = s * st.hPrev[k] * st.r[k] * (1 - st.r[k]);
      grad.br[k] += dR[k];
      for (let j = 0; j < concatDim; j++) {
        grad.Wr[k][j] += dR[k] * st.concat[j];
      }
    }

    for (let k = 0; k < H; k++) {
      let s = 0;
      for (let i = 0; i < H; i++) {
        s += cell.Wz[i][inDim + k] * dZ[i] + cell.Wr[i][inDim + k] * dR[i];
      }
      dHPrev[k] += s;
    }

    dHNext = dHPrev;
  }
}

// ---------- Generic Param View for Adam / SGD + Gradient Clipping ----------

interface ParamRef {
  mat?: number[][];
  vec?: number[];
  gMat?: number[][];
  gVec?: number[];
  mMat?: number[][];
  vMat?: number[][];
  mVec?: number[];
  vVec?: number[];
}

function collectVanillaRefs(p: VanillaRnnCellWeights, g: VanillaRnnCellWeights): ParamRef[] {
  return [
    { mat: p.Wxh, gMat: g.Wxh },
    { mat: p.Whh, gMat: g.Whh },
    { vec: p.bh, gVec: g.bh },
  ];
}

function collectLstmRefs(p: LstmCellWeights, g: LstmCellWeights): ParamRef[] {
  return [
    { mat: p.Wf, gMat: g.Wf }, { vec: p.bf, gVec: g.bf },
    { mat: p.Wi, gMat: g.Wi }, { vec: p.bi, gVec: g.bi },
    { mat: p.Wc, gMat: g.Wc }, { vec: p.bc, gVec: g.bc },
    { mat: p.Wo, gMat: g.Wo }, { vec: p.bo, gVec: g.bo },
  ];
}

function collectGruRefs(p: GruCellWeights, g: GruCellWeights): ParamRef[] {
  return [
    { mat: p.Wz, gMat: g.Wz }, { vec: p.bz, gVec: g.bz },
    { mat: p.Wr, gMat: g.Wr }, { vec: p.br, gVec: g.br },
    { mat: p.Wh, gMat: g.Wh }, { vec: p.bh, gVec: g.bh },
  ];
}

export interface RecurrentTrainerState {
  weights: RecurrentWeights;
  mState: Map<number, { mMat?: number[][]; vMat?: number[][]; mVec?: number[]; vVec?: number[] }>;
  stepCount: number;
}

export function createRecurrentTrainer(weights: RecurrentWeights): RecurrentTrainerState {
  return { weights, mState: new Map(), stepCount: 0 };
}

export function trainRecurrentBatch(
  state: RecurrentTrainerState,
  batchX: number[][],
  batchY: number[],
  isClassification: boolean,
  numClasses: number,
  lr: number,
  l2: number,
  gradClip: number,
  optimizer: OptimizerType,
): void {
  const w = state.weights;
  const bs = Math.max(1, batchX.length);
  const gWo = zerosMat(w.Wo.length, w.Wo[0].length);
  const gBo = new Array(w.bo.length).fill(0);

  let gVanilla: VanillaRnnCellWeights | null = null;
  let gLstm: LstmCellWeights | null = null;
  let gGru: GruCellWeights | null = null;
  let gFwd: LstmCellWeights | null = null;
  let gBwd: LstmCellWeights | null = null;
  let gL1: LstmCellWeights | null = null;
  let gL2: LstmCellWeights | null = null;

  if (w.kind === 'rnn_vanilla') gVanilla = zeroVanillaGrad(w.cell);
  else if (w.kind === 'lstm') gLstm = zeroLstmGrad(w.cell);
  else if (w.kind === 'gru') gGru = zeroGruGrad(w.cell);
  else if (w.kind === 'bilstm') {
    gFwd = zeroLstmGrad(w.fwdCell);
    gBwd = zeroLstmGrad(w.bwdCell);
  } else {
    gL1 = zeroLstmGrad(w.cell1);
    gL2 = zeroLstmGrad(w.cell2);
  }

  for (let b = 0; b < batchX.length; b++) {
    const seq = vectorToSequence(batchX[b], w.seqLen, w.stepDim);

    // Forward & compute output layer error delta
    let featLast: number[];
    let vanillaCache: VanillaCacheStep[] | null = null;
    let lstmCache: LstmCacheStep[] | null = null;
    let gruCache: GruCacheStep[] | null = null;
    let fwdCache: LstmCacheStep[] | null = null;
    let bwdCache: LstmCacheStep[] | null = null;
    let l1Cache: LstmCacheStep[] | null = null;
    let l2Cache: LstmCacheStep[] | null = null;

    if (w.kind === 'rnn_vanilla') {
      const res = forwardVanillaSeq(seq, w.cell);
      vanillaCache = res.cache;
      featLast = res.hs[res.hs.length - 1];
    } else if (w.kind === 'lstm') {
      const res = forwardLstmSeq(seq, w.cell);
      lstmCache = res.cache;
      featLast = res.hs[res.hs.length - 1];
    } else if (w.kind === 'gru') {
      const res = forwardGruSeq(seq, w.cell);
      gruCache = res.cache;
      featLast = res.hs[res.hs.length - 1];
    } else if (w.kind === 'bilstm') {
      const f = forwardLstmSeq(seq, w.fwdCell);
      const rev = forwardLstmSeq([...seq].reverse(), w.bwdCell);
      fwdCache = f.cache;
      bwdCache = rev.cache;
      featLast = [...f.hs[f.hs.length - 1], ...rev.hs[rev.hs.length - 1]];
    } else {
      const r1 = forwardLstmSeq(seq, w.cell1);
      const r2 = forwardLstmSeq(r1.hs, w.cell2);
      l1Cache = r1.cache;
      l2Cache = r2.cache;
      featLast = r2.hs[r2.hs.length - 1];
    }

    const logits = matVecAddBias(w.Wo, featLast, w.bo);
    let delta: number[];
    if (isClassification) {
      let max = -Infinity;
      for (let c = 0; c < numClasses; c++) if (logits[c] > max) max = logits[c];
      const exps = logits.map((v) => Math.exp(Math.max(-40, Math.min(40, v - max))));
      const sum = exps.reduce((a, v) => a + v, 0) || 1;
      delta = exps.map((e, c) => e / sum - (batchY[b] === c ? 1 : 0));
    } else {
      delta = [logits[0] - batchY[b]];
    }

    const dFeat = new Array(featLast.length).fill(0);
    for (let o = 0; o < w.bo.length; o++) {
      gBo[o] += delta[o];
      for (let j = 0; j < featLast.length; j++) {
        gWo[o][j] += delta[o] * featLast[j];
        dFeat[j] += w.Wo[o][j] * delta[o];
      }
    }

    // Backprop through time
    if (w.kind === 'rnn_vanilla' && vanillaCache && gVanilla) {
      backwardVanillaSeq(vanillaCache, w.cell, dFeat, gVanilla);
    } else if (w.kind === 'lstm' && lstmCache && gLstm) {
      const dHs = new Array(lstmCache.length).fill([]);
      dHs[lstmCache.length - 1] = dFeat;
      backwardLstmSeq(lstmCache, w.cell, dHs, gLstm, false);
    } else if (w.kind === 'gru' && gruCache && gGru) {
      backwardGruSeq(gruCache, w.cell, dFeat, gGru);
    } else if (w.kind === 'bilstm' && fwdCache && bwdCache && gFwd && gBwd) {
      const H = w.hiddenSize;
      const dFwd = new Array(fwdCache.length).fill([]);
      dFwd[fwdCache.length - 1] = dFeat.slice(0, H);
      backwardLstmSeq(fwdCache, w.fwdCell, dFwd, gFwd, false);

      const dBwd = new Array(bwdCache.length).fill([]);
      dBwd[bwdCache.length - 1] = dFeat.slice(H);
      backwardLstmSeq(bwdCache, w.bwdCell, dBwd, gBwd, false);
    } else if (w.kind === 'stacked_lstm' && l1Cache && l2Cache && gL1 && gL2) {
      const dHs2 = new Array(l2Cache.length).fill([]);
      dHs2[l2Cache.length - 1] = dFeat;
      const dHs1 = backwardLstmSeq(l2Cache, w.cell2, dHs2, gL2, true)!;
      backwardLstmSeq(l1Cache, w.cell1, dHs1, gL1, false);
    }
  }

  // Collect all parameter references
  const refs: ParamRef[] = [{ mat: w.Wo, gMat: gWo }, { vec: w.bo, gVec: gBo }];
  if (w.kind === 'rnn_vanilla' && gVanilla) refs.push(...collectVanillaRefs(w.cell, gVanilla));
  else if (w.kind === 'lstm' && gLstm) refs.push(...collectLstmRefs(w.cell, gLstm));
  else if (w.kind === 'gru' && gGru) refs.push(...collectGruRefs(w.cell, gGru));
  else if (w.kind === 'bilstm' && gFwd && gBwd) {
    refs.push(...collectLstmRefs(w.fwdCell, gFwd), ...collectLstmRefs(w.bwdCell, gBwd));
  } else if (w.kind === 'stacked_lstm' && gL1 && gL2) {
    refs.push(...collectLstmRefs(w.cell1, gL1), ...collectLstmRefs(w.cell2, gL2));
  }

  // Global gradient norm clipping (essential for LSTM / RNN stability)
  let sqNorm = 0;
  for (const r of refs) {
    if (r.gMat) {
      for (const row of r.gMat) {
        for (const val of row) sqNorm += (val / bs) ** 2;
      }
    }
    if (r.gVec) {
      for (const val of r.gVec) sqNorm += (val / bs) ** 2;
    }
  }
  const norm = Math.sqrt(sqNorm);
  const clipMax = Math.max(0.2, gradClip || 1.0);
  const clipScale = norm > clipMax ? clipMax / norm : 1.0;

  state.stepCount++;
  const t = state.stepCount;

  refs.forEach((r, idx) => {
    let ms = state.mState.get(idx);
    if (!ms) {
      ms = {
        mMat: r.mat ? zerosMat(r.mat.length, r.mat[0].length) : undefined,
        vMat: r.mat ? zerosMat(r.mat.length, r.mat[0].length) : undefined,
        mVec: r.vec ? new Array(r.vec.length).fill(0) : undefined,
        vVec: r.vec ? new Array(r.vec.length).fill(0) : undefined,
      };
      state.mState.set(idx, ms);
    }

    if (r.mat && r.gMat && ms.mMat && ms.vMat) {
      for (let i = 0; i < r.mat.length; i++) {
        for (let j = 0; j < r.mat[i].length; j++) {
          const g = (r.gMat[i][j] / bs) * clipScale + l2 * r.mat[i][j];
          if (optimizer === 'adam') {
            ms.mMat[i][j] = 0.9 * ms.mMat[i][j] + 0.1 * g;
            ms.vMat[i][j] = 0.999 * ms.vMat[i][j] + 0.001 * g * g;
            const mHat = ms.mMat[i][j] / (1 - Math.pow(0.9, t));
            const vHat = ms.vMat[i][j] / (1 - Math.pow(0.999, t));
            r.mat[i][j] -= (lr * mHat) / (Math.sqrt(vHat) + 1e-8);
          } else {
            r.mat[i][j] -= lr * g;
          }
        }
      }
    }

    if (r.vec && r.gVec && ms.mVec && ms.vVec) {
      for (let i = 0; i < r.vec.length; i++) {
        const g = (r.gVec[i] / bs) * clipScale;
        if (optimizer === 'adam') {
          ms.mVec[i] = 0.9 * ms.mVec[i] + 0.1 * g;
          ms.vVec[i] = 0.999 * ms.vVec[i] + 0.001 * g * g;
          const mHat = ms.mVec[i] / (1 - Math.pow(0.9, t));
          const vHat = ms.vVec[i] / (1 - Math.pow(0.999, t));
          r.vec[i] -= (lr * mHat) / (Math.sqrt(vHat) + 1e-8);
        } else {
          r.vec[i] -= lr * g;
        }
      }
    }
  });
}

export function extractRecurrentFeatureImportance(
  w: RecurrentWeights,
  numFeatures: number,
): number[] {
  const stepImp = new Array(w.stepDim).fill(0);
  const addFromMat = (M: number[][]) => {
    for (const row of M) {
      for (let j = 0; j < w.stepDim; j++) stepImp[j] += Math.abs(row[j] || 0);
    }
  };

  if (w.kind === 'rnn_vanilla') {
    addFromMat(w.cell.Wxh);
  } else if (w.kind === 'lstm') {
    addFromMat(w.cell.Wf); addFromMat(w.cell.Wi); addFromMat(w.cell.Wc); addFromMat(w.cell.Wo);
  } else if (w.kind === 'gru') {
    addFromMat(w.cell.Wz); addFromMat(w.cell.Wr); addFromMat(w.cell.Wh);
  } else if (w.kind === 'bilstm') {
    addFromMat(w.fwdCell.Wf); addFromMat(w.fwdCell.Wi); addFromMat(w.fwdCell.Wc); addFromMat(w.fwdCell.Wo);
    addFromMat(w.bwdCell.Wf); addFromMat(w.bwdCell.Wi); addFromMat(w.bwdCell.Wc); addFromMat(w.bwdCell.Wo);
  } else {
    addFromMat(w.cell1.Wf); addFromMat(w.cell1.Wi); addFromMat(w.cell1.Wc); addFromMat(w.cell1.Wo);
  }

  // Project step input weight strength back onto every encoded feature slot mapped to that step index
  return Array.from({ length: numFeatures }, (_, fIdx) => {
    const slot = fIdx % w.stepDim;
    return stepImp[slot] / Math.max(1, w.seqLen);
  });
}
