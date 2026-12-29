import type {
  CleaningAction,
  ColumnProfile,
  ColumnType,
  DataRow,
  DataValue,
  Dataset,
  MissingStrategy,
  OutlierMethod,
  TaskType,
} from '../types/ml';

function seededRandom(seed: number): () => number {
  let s = seed % 2147483647;
  if (s <= 0) s += 2147483646;
  return () => {
    s = (s * 16807) % 2147483647;
    return (s - 1) / 2147483646;
  };
}

function normalSample(rand: () => number, mean: number, std: number): number {
  const u1 = Math.max(1e-7, rand());
  const u2 = rand();
  const z = Math.sqrt(-2 * Math.log(u1)) * Math.cos(2 * Math.PI * u2);
  return mean + std * z;
}

function round(val: number, digits = 2): number {
  const f = Math.pow(10, digits);
  return Math.round(val * f) / f;
}

export function createSampleDatasets(): Dataset[] {
  const now = new Date().toISOString();

  // 1. Rischio Churn Telecom (Classification)
  const r1 = seededRandom(42);
  const piani = ['Base', 'Standard', 'Pro'];
  const pagamenti = ['Carta', 'Bonifico', 'Addebito'];
  const churnRows: DataRow[] = [];

  for (let i = 0; i < 320; i++) {
    const anzianitaMesi = Math.max(1, Math.min(72, Math.round(normalSample(r1, 26, 17))));
    const piano = piani[Math.floor(r1() * piani.length)];
    const canoneBase = piano === 'Base' ? 24 : piano === 'Standard' ? 42 : 68;
    const canoneMensile = round(Math.max(15, canoneBase + normalSample(r1, 0, 7)), 2);
    const ticketSupporto = Math.max(0, Math.min(12, Math.round(Math.abs(normalSample(r1, 1.8, 2.2)))));
    const gbTraffico = round(Math.max(2, normalSample(r1, piano === 'Base' ? 18 : piano === 'Standard' ? 48 : 95, 18)), 1);
    const ritardiPagamento = Math.max(0, Math.floor(r1() * (ticketSupporto > 3 ? 4 : 2)));
    const metodoPagamento = pagamenti[Math.floor(r1() * pagamenti.length)];

    const logit =
      -0.9 +
      0.55 * ticketSupporto +
      0.65 * ritardiPagamento -
      0.048 * anzianitaMesi +
      0.022 * canoneMensile -
      0.012 * gbTraffico +
      (metodoPagamento === 'Bonifico' ? 0.35 : -0.15) +
      normalSample(r1, 0, 0.75);
    const churn = logit > 0.35 ? 'Si' : 'No';

    churnRows.push({
      anzianita_mesi: r1() < 0.04 ? null : anzianitaMesi,
      canone_mensile: r1() < 0.03 ? null : canoneMensile,
      gb_traffico: r1() < 0.03 ? round(gbTraffico * 3.1, 1) : gbTraffico, // intentional outliers
      ticket_supporto: ticketSupporto,
      ritardi_pagamento: ritardiPagamento,
      piano_tariffario: piano,
      metodo_pagamento: r1() < 0.02 ? null : metodoPagamento,
      churn,
    });
  }
  // intentional duplicates
  churnRows.push({ ...churnRows[3] }, { ...churnRows[12] }, { ...churnRows[27] }, { ...churnRows[41] });

  // 2. Manutenzione Predittiva Sensori Industriali (Classification)
  const r2 = seededRandom(108);
  const linee = ['Linea A', 'Linea B', 'Linea C'];
  const sensorRows: DataRow[] = [];
  for (let i = 0; i < 280; i++) {
    const linea = linee[Math.floor(r2() * linee.length)];
    const temperatura = round(normalSample(r2, 68, 12), 1);
    const vibrazione = round(Math.max(0.2, normalSample(r2, 2.4, 1.15)), 2);
    const pressione = round(Math.max(20, normalSample(r2, 102, 14)), 1);
    const rpm = Math.round(Math.max(800, normalSample(r2, 2400, 420)));
    const oreUtilizzo = Math.round(Math.max(50, normalSample(r2, 1200, 620)));

    const risk =
      -3.4 +
      0.045 * (temperatura - 50) +
      0.95 * vibrazione +
      0.018 * (pressione - 90) +
      0.0012 * (rpm - 1800) +
      0.001 * oreUtilizzo +
      normalSample(r2, 0, 0.7);

    sensorRows.push({
      temperatura_c: r2() < 0.03 ? null : temperatura,
      vibrazione_mms: r2() < 0.02 ? round(vibrazione * 2.8, 2) : vibrazione,
      pressione_bar: pressione,
      rpm_motore: rpm,
      ore_esercizio: r2() < 0.04 ? null : oreUtilizzo,
      linea_produzione: linea,
      guasto: risk > 1.2 ? 'Anomalia' : 'Normale',
    });
  }
  sensorRows.push({ ...sensorRows[5] }, { ...sensorRows[18] });

  // 3. Stima Prezzi Immobiliari (Regression)
  const r3 = seededRandom(256);
  const zone = ['Centro', 'Semicentro', 'Periferia'];
  const classi = ['A', 'B', 'C', 'D'];
  const housingRows: DataRow[] = [];
  for (let i = 0; i < 260; i++) {
    const zona = zone[Math.floor(r3() * zone.length)];
    const classe = classi[Math.floor(r3() * classi.length)];
    const mq = Math.round(Math.max(35, Math.min(240, normalSample(r3, 98, 36))));
    const locali = Math.max(1, Math.min(6, Math.round(mq / 28 + normalSample(r3, 0, 0.5))));
    const etaAnni = Math.max(0, Math.min(95, Math.round(Math.abs(normalSample(r3, 28, 22)))));
    const distCentroKm = round(
      Math.max(0.3, zona === 'Centro' ? normalSample(r3, 1.2, 0.6) : zona === 'Semicentro' ? normalSample(r3, 4.1, 1.3) : normalSample(r3, 8.8, 2.4)),
      1,
    );
    const piano = Math.max(0, Math.min(8, Math.floor(r3() * 9)));
    const prezzoMqBase = zona === 'Centro' ? 4600 : zona === 'Semicentro' ? 3200 : 2150;
    const bonusClasse = classe === 'A' ? 520 : classe === 'B' ? 260 : classe === 'C' ? 0 : -240;
    const prezzo = Math.round(
      Math.max(65000, mq * (prezzoMqBase + bonusClasse - etaAnni * 12) + piano * 4200 - distCentroKm * 3800 + normalSample(r3, 0, 18500)),
    );

    housingRows.push({
      superficie_mq: r3() < 0.03 ? null : mq,
      locali,
      eta_edificio: r3() < 0.03 ? null : etaAnni,
      distanza_centro_km: distCentroKm,
      piano,
      zona,
      classe_energetica: classe,
      prezzo_eur: r3() < 0.02 ? round(prezzo * 1.9, 0) : prezzo,
    });
  }

  // 4. Serie Temporale Carico Energetico (Regression, ideale per LSTM/GRU/RNN)
  const r4 = seededRandom(512);
  const giorni = ['Lun', 'Mar', 'Mer', 'Gio', 'Ven', 'Sab', 'Dom'];
  const energyRows: DataRow[] = [];
  let prevLoad = 420;
  let prev2Load = 415;
  for (let i = 0; i < 280; i++) {
    const ora = i % 24;
    const giornoIdx = Math.floor(i / 24) % 7;
    const isWeekend = giornoIdx >= 5;
    const tempEsterna = round(16 + 7 * Math.sin((2 * Math.PI * (ora - 8)) / 24) + normalSample(r4, 0, 1.4), 1);
    const umidita = round(Math.max(25, Math.min(95, 62 - 12 * Math.sin((2 * Math.PI * (ora - 8)) / 24) + normalSample(r4, 0, 5))), 1);
    const irradianza = round(Math.max(0, 680 * Math.sin((Math.PI * (ora - 6)) / 12) + normalSample(r4, 0, 28)), 0);
    const caricoLag1 = round(prevLoad, 1);
    const caricoLag2 = round(prev2Load, 1);
    const wave = 85 * Math.sin((2 * Math.PI * (ora - 7)) / 24) + 32 * Math.sin((4 * Math.PI * (ora - 9)) / 24);
    const targetMw = round(
      Math.max(
        180,
        0.55 * caricoLag1 +
          0.18 * caricoLag2 +
          115 +
          wave +
          (isWeekend ? -48 : 22) +
          Math.abs(tempEsterna - 19) * 3.8 -
          irradianza * 0.04 +
          normalSample(r4, 0, 9.5),
      ),
      1,
    );
    prev2Load = prevLoad;
    prevLoad = targetMw;

    energyRows.push({
      ora_giorno: ora,
      giorno_settimana: giorni[giornoIdx],
      temperatura_c: r4() < 0.02 ? null : tempEsterna,
      umidita_pct: umidita,
      irradianza_wm2: irradianza,
      carico_lag1_mw: caricoLag1,
      carico_lag2_mw: r4() < 0.02 ? null : caricoLag2,
      carico_mw: targetMw,
    });
  }

  return [
    {
      id: 'sample-churn',
      name: 'Rischio Churn Telecom',
      sourceFormat: 'sample',
      description: 'Previsione abbandono clienti su metriche di traffico, supporto e fatturazione.',
      columns: Object.keys(churnRows[0]),
      rows: churnRows,
      originalRows: churnRows.map((r) => ({ ...r })),
      originalColumns: Object.keys(churnRows[0]),
      targetColumn: 'churn',
      taskType: 'classification',
      createdAt: now,
      cleaningHistory: [],
    },
    {
      id: 'sample-energy',
      name: 'Carico Energetico Orario',
      sourceFormat: 'sample',
      description: 'Serie temporale con lag storici, meteo e ciclicità giornaliera ideale per LSTM, GRU e Bi-LSTM.',
      columns: Object.keys(energyRows[0]),
      rows: energyRows,
      originalRows: energyRows.map((r) => ({ ...r })),
      originalColumns: Object.keys(energyRows[0]),
      targetColumn: 'carico_mw',
      taskType: 'regression',
      createdAt: now,
      cleaningHistory: [],
    },
    {
      id: 'sample-sensors',
      name: 'Qualità Sensori Industriali',
      sourceFormat: 'sample',
      description: 'Rilevamento guasti e anomalie da telemetria termica, vibrazioni e pressione.',
      columns: Object.keys(sensorRows[0]),
      rows: sensorRows,
      originalRows: sensorRows.map((r) => ({ ...r })),
      originalColumns: Object.keys(sensorRows[0]),
      targetColumn: 'guasto',
      taskType: 'classification',
      createdAt: now,
      cleaningHistory: [],
    },
    {
      id: 'sample-housing',
      name: 'Previsione Prezzi Immobiliari',
      sourceFormat: 'sample',
      description: 'Regressione su metratura, classe energetica, distanza dal centro e stato.',
      columns: Object.keys(housingRows[0]),
      rows: housingRows,
      originalRows: housingRows.map((r) => ({ ...r })),
      originalColumns: Object.keys(housingRows[0]),
      targetColumn: 'prezzo_eur',
      taskType: 'regression',
      createdAt: now,
      cleaningHistory: [],
    },
  ];
}

function coerceValue(raw: string): DataValue {
  const trimmed = raw.trim();
  if (trimmed === '' || trimmed.toLowerCase() === 'null' || trimmed.toLowerCase() === 'nan' || trimmed === 'N/A' || trimmed === 'NA') {
    return null;
  }
  if (trimmed.toLowerCase() === 'true') return true;
  if (trimmed.toLowerCase() === 'false') return false;
  // Support European decimal comma only when unambiguous? Keep standard dot first
  if (/^-?\d+(\.\d+)?([eE][+-]?\d+)?$/.test(trimmed)) {
    const n = Number(trimmed);
    if (Number.isFinite(n)) return n;
  }
  return trimmed;
}

function splitDelimitedLine(line: string, delimiter: string): string[] {
  const out: string[] = [];
  let cur = '';
  let inQuotes = false;
  for (let i = 0; i < line.length; i++) {
    const ch = line[i];
    if (ch === '"') {
      if (inQuotes && line[i + 1] === '"') {
        cur += '"';
        i++;
      } else {
        inQuotes = !inQuotes;
      }
    } else if (ch === delimiter && !inQuotes) {
      out.push(cur);
      cur = '';
    } else {
      cur += ch;
    }
  }
  out.push(cur);
  return out;
}

export function detectDelimiter(text: string): string {
  const firstLine = text.split(/\r?\n/).find((l) => l.trim().length > 0) || '';
  const counts = [
    { d: ',', c: (firstLine.match(/,/g) || []).length },
    { d: ';', c: (firstLine.match(/;/g) || []).length },
    { d: '\t', c: (firstLine.match(/\t/g) || []).length },
  ];
  counts.sort((a, b) => b.c - a.c);
  return counts[0].c > 0 ? counts[0].d : ',';
}

export function parseDatasetContent(
  text: string,
  fileName: string,
): Dataset {
  const trimmed = text.trim();
  if (!trimmed) {
    throw new Error('Il file selezionato è vuoto.');
  }

  const ext = fileName.split('.').pop()?.toLowerCase() || '';
  let rows: DataRow[] = [];
  let format: Dataset['sourceFormat'] = 'csv';

  if (ext === 'json' || (trimmed.startsWith('[') || trimmed.startsWith('{'))) {
    if (ext === 'jsonl' || ext === 'ndjson' || (!trimmed.startsWith('[') && trimmed.includes('\n{'))) {
      format = 'jsonl';
      const lines = trimmed.split(/\r?\n/).filter((l) => l.trim().length > 0);
      rows = lines.map((line) => {
        const parsed = JSON.parse(line) as Record<string, unknown>;
        return normalizeObjectRow(parsed);
      });
    } else {
      format = 'json';
      const parsed = JSON.parse(trimmed) as unknown;
      let arr: unknown[] = [];
      if (Array.isArray(parsed)) {
        arr = parsed;
      } else if (parsed && typeof parsed === 'object') {
        const candidate = Object.values(parsed as Record<string, unknown>).find((v) => Array.isArray(v));
        if (candidate && Array.isArray(candidate)) arr = candidate;
        else arr = [parsed];
      }
      rows = arr.map((item) => normalizeObjectRow(item as Record<string, unknown>));
    }
  } else {
    const delimiter = ext === 'tsv' ? '\t' : detectDelimiter(trimmed);
    format = delimiter === '\t' ? 'tsv' : 'csv';
    const lines = trimmed.split(/\r?\n/).filter((l) => l.trim().length > 0);
    if (lines.length < 2) {
      throw new Error('Il file deve contenere almeno un’intestazione e una riga di dati.');
    }
    const headers = splitDelimitedLine(lines[0], delimiter).map((h, idx) => h.trim() || `col_${idx + 1}`);
    rows = lines.slice(1).map((line) => {
      const cells = splitDelimitedLine(line, delimiter);
      const row: DataRow = {};
      headers.forEach((h, i) => {
        row[h] = coerceValue(cells[i] ?? '');
      });
      return row;
    });
  }

  if (rows.length === 0) {
    throw new Error('Nessun record valido trovato nel dataset.');
  }

  const colSet = new Set<string>();
  rows.forEach((r) => Object.keys(r).forEach((k) => colSet.add(k)));
  const columns = Array.from(colSet);
  const targetColumn = columns[columns.length - 1];
  const taskType = inferTaskType(rows, targetColumn);

  const cleanName = fileName.replace(/\.(csv|tsv|json|jsonl|ndjson|txt)$/i, '');

  return {
    id: `ds-${Date.now()}`,
    name: cleanName || 'Dataset importato',
    sourceFormat: format,
    description: `Dataset caricato da ${fileName} (${rows.length} righe, ${columns.length} colonne).`,
    columns,
    rows,
    originalRows: rows.map((r) => ({ ...r })),
    originalColumns: [...columns],
    targetColumn,
    taskType,
    createdAt: new Date().toISOString(),
    cleaningHistory: [],
  };
}

function normalizeObjectRow(obj: Record<string, unknown>): DataRow {
  const row: DataRow = {};
  for (const [k, v] of Object.entries(obj)) {
    if (v === undefined || v === null || v === '') row[k] = null;
    else if (typeof v === 'number' && Number.isFinite(v)) row[k] = v;
    else if (typeof v === 'boolean') row[k] = v;
    else if (typeof v === 'string') row[k] = coerceValue(v);
    else row[k] = JSON.stringify(v);
  }
  return row;
}

export function inferColumnType(rows: DataRow[], col: string): ColumnType {
  const nonNull = rows.map((r) => r[col]).filter((v) => v !== null && v !== undefined);
  if (nonNull.length === 0) return 'categorical';
  const boolCount = nonNull.filter((v) => typeof v === 'boolean').length;
  if (boolCount / nonNull.length > 0.8) return 'boolean';
  const numCount = nonNull.filter((v) => typeof v === 'number' && Number.isFinite(v)).length;
  if (numCount / nonNull.length > 0.85) return 'numeric';
  return 'categorical';
}

export function inferTaskType(rows: DataRow[], targetCol: string): TaskType {
  const type = inferColumnType(rows, targetCol);
  if (type !== 'numeric') return 'classification';
  const unique = new Set(rows.map((r) => r[targetCol]).filter((v) => v !== null && v !== undefined));
  if (unique.size <= 6) return 'classification';
  return 'regression';
}

function quantile(sorted: number[], p: number): number {
  if (sorted.length === 0) return 0;
  const idx = (sorted.length - 1) * p;
  const lo = Math.floor(idx);
  const hi = Math.ceil(idx);
  if (lo === hi) return sorted[lo];
  return sorted[lo] + (sorted[hi] - sorted[lo]) * (idx - lo);
}

export function profileDataset(dataset: Dataset): ColumnProfile[] {
  return dataset.columns.map((col) => {
    const type = inferColumnType(dataset.rows, col);
    let missingCount = 0;
    const freq = new Map<string, number>();
    const nums: number[] = [];

    for (const row of dataset.rows) {
      const v = row[col];
      if (v === null || v === undefined || v === '') {
        missingCount++;
      } else {
        const key = String(v);
        freq.set(key, (freq.get(key) || 0) + 1);
        if (type === 'numeric' && typeof v === 'number' && Number.isFinite(v)) {
          nums.push(v);
        }
      }
    }

    const topValues = Array.from(freq.entries())
      .sort((a, b) => b[1] - a[1])
      .slice(0, 6)
      .map(([value, count]) => ({ value, count }));

    const profile: ColumnProfile = {
      name: col,
      type,
      totalCount: dataset.rows.length,
      missingCount,
      uniqueCount: freq.size,
      topValues,
    };

    if (type === 'numeric' && nums.length > 0) {
      const sorted = [...nums].sort((a, b) => a - b);
      const mean = nums.reduce((a, b) => a + b, 0) / nums.length;
      const variance = nums.reduce((a, b) => a + (b - mean) ** 2, 0) / nums.length;
      const std = Math.sqrt(variance);
      const min = sorted[0];
      const max = sorted[sorted.length - 1];
      const q1 = quantile(sorted, 0.25);
      const median = quantile(sorted, 0.5);
      const q3 = quantile(sorted, 0.75);
      const iqr = q3 - q1;
      const lower = q1 - 1.5 * iqr;
      const upper = q3 + 1.5 * iqr;
      const outlierCount = nums.filter((n) => n < lower || n > upper).length;

      // 8-bin histogram
      const numBins = 8;
      const span = max - min || 1;
      const bins = Array.from({ length: numBins }, (_, i) => ({
        bin: `${round(min + (span * i) / numBins, 1)}`,
        count: 0,
        min: min + (span * i) / numBins,
        max: min + (span * (i + 1)) / numBins,
      }));
      for (const n of nums) {
        let idx = Math.floor(((n - min) / span) * numBins);
        if (idx >= numBins) idx = numBins - 1;
        if (idx < 0) idx = 0;
        bins[idx].count++;
      }

      Object.assign(profile, {
        mean: round(mean, 2),
        std: round(std, 2),
        min: round(min, 2),
        max: round(max, 2),
        median: round(median, 2),
        q1: round(q1, 2),
        q3: round(q3, 2),
        outlierCount,
        histogram: bins,
      });
    }

    return profile;
  });
}

export function countDuplicates(rows: DataRow[], columns: string[]): number {
  const seen = new Set<string>();
  let dup = 0;
  for (const row of rows) {
    const key = columns.map((c) => String(row[c] ?? '__NULL__')).join('\x1f');
    if (seen.has(key)) dup++;
    else seen.add(key);
  }
  return dup;
}

export function countMissingCells(rows: DataRow[], columns: string[]): number {
  let missing = 0;
  for (const row of rows) {
    for (const c of columns) {
      if (row[c] === null || row[c] === undefined || row[c] === '') missing++;
    }
  }
  return missing;
}

function makeAction(operation: string, details: string, affectedRows: number, affectedColumns: number): CleaningAction {
  return {
    id: `cln-${Date.now()}-${Math.random().toString(36).slice(2, 6)}`,
    timestamp: new Date().toLocaleTimeString('it-IT', { hour12: false }),
    operation,
    details,
    affectedRows,
    affectedColumns,
  };
}

export function cleanMissingValues(dataset: Dataset, strategy: MissingStrategy): Dataset {
  const profiles = profileDataset(dataset);
  const newRows = dataset.rows.map((r) => ({ ...r }));

  if (strategy === 'drop') {
    const filtered = newRows.filter((row) =>
      dataset.columns.every((c) => row[c] !== null && row[c] !== undefined && row[c] !== ''),
    );
    const removed = newRows.length - filtered.length;
    return {
      ...dataset,
      rows: filtered,
      cleaningHistory: [
        makeAction('Rimozione righe incomplete', `Eliminate ${removed} righe con valori mancanti`, removed, dataset.columns.length),
        ...dataset.cleaningHistory,
      ],
    };
  }

  let cellsFilled = 0;
  let colsAffected = 0;
  for (const prof of profiles) {
    if (prof.missingCount === 0) continue;
    colsAffected++;
    let fillVal: DataValue = null;
    if (prof.type === 'numeric') {
      if (strategy === 'mean') fillVal = prof.mean ?? 0;
      else if (strategy === 'median') fillVal = prof.median ?? 0;
      else fillVal = prof.topValues[0] ? Number(prof.topValues[0].value) : 0;
    } else {
      fillVal = prof.topValues[0]?.value ?? 'Sconosciuto';
    }
    for (const row of newRows) {
      if (row[prof.name] === null || row[prof.name] === undefined || row[prof.name] === '') {
        row[prof.name] = fillVal;
        cellsFilled++;
      }
    }
  }

  const label = strategy === 'mean' ? 'media' : strategy === 'median' ? 'mediana' : 'moda';
  return {
    ...dataset,
    rows: newRows,
    cleaningHistory: [
      makeAction(`Imputazione (${label})`, `Compilate ${cellsFilled} celle mancanti su ${colsAffected} colonne`, cellsFilled, colsAffected),
      ...dataset.cleaningHistory,
    ],
  };
}

export function removeDuplicateRows(dataset: Dataset): Dataset {
  const seen = new Set<string>();
  const kept: DataRow[] = [];
  for (const row of dataset.rows) {
    const key = dataset.columns.map((c) => String(row[c] ?? '__NULL__')).join('\x1f');
    if (!seen.has(key)) {
      seen.add(key);
      kept.push({ ...row });
    }
  }
  const removed = dataset.rows.length - kept.length;
  return {
    ...dataset,
    rows: kept,
    cleaningHistory: [
      makeAction('Rimozione duplicati', `Eliminate ${removed} righe duplicate esatte`, removed, dataset.columns.length),
      ...dataset.cleaningHistory,
    ],
  };
}

export function handleOutliers(dataset: Dataset, method: OutlierMethod): Dataset {
  const profiles = profileDataset(dataset).filter(
    (p) => p.type === 'numeric' && p.name !== dataset.targetColumn && p.q1 !== undefined && p.q3 !== undefined,
  );
  let newRows = dataset.rows.map((r) => ({ ...r }));
  let affected = 0;

  if (method === 'clip_iqr') {
    for (const p of profiles) {
      const iqr = (p.q3 as number) - (p.q1 as number);
      if (iqr <= 0) continue;
      const lo = (p.q1 as number) - 1.5 * iqr;
      const hi = (p.q3 as number) + 1.5 * iqr;
      for (const r of newRows) {
        const v = r[p.name];
        if (typeof v === 'number') {
          if (v < lo) {
            r[p.name] = round(lo, 2);
            affected++;
          } else if (v > hi) {
            r[p.name] = round(hi, 2);
            affected++;
          }
        }
      }
    }
    return {
      ...dataset,
      rows: newRows,
      cleaningHistory: [
        makeAction('Clipping outlier IQR', `Riportati ${affected} valori entro 1.5×IQR`, affected, profiles.length),
        ...dataset.cleaningHistory,
      ],
    };
  }

  const before = newRows.length;
  newRows = newRows.filter((r) => {
    for (const p of profiles) {
      const iqr = (p.q3 as number) - (p.q1 as number);
      if (iqr <= 0) continue;
      const lo = (p.q1 as number) - 1.5 * iqr;
      const hi = (p.q3 as number) + 1.5 * iqr;
      const v = r[p.name];
      if (typeof v === 'number' && (v < lo || v > hi)) return false;
    }
    return true;
  });
  affected = before - newRows.length;
  return {
    ...dataset,
    rows: newRows,
    cleaningHistory: [
      makeAction('Rimozione outlier IQR', `Eliminate ${affected} righe anomale`, affected, profiles.length),
      ...dataset.cleaningHistory,
    ],
  };
}

export function normalizeNumericColumns(dataset: Dataset, method: 'standard' | 'minmax'): Dataset {
  const profiles = profileDataset(dataset).filter(
    (p) => p.type === 'numeric' && p.name !== dataset.targetColumn,
  );
  const newRows = dataset.rows.map((r) => ({ ...r }));
  for (const p of profiles) {
    const mean = p.mean ?? 0;
    const std = p.std && p.std > 0 ? p.std : 1;
    const min = p.min ?? 0;
    const span = (p.max ?? 1) - min || 1;
    for (const r of newRows) {
      const v = r[p.name];
      if (typeof v === 'number') {
        r[p.name] = method === 'standard' ? round((v - mean) / std, 4) : round((v - min) / span, 4);
      }
    }
  }
  const label = method === 'standard' ? 'StandardScaler (Z-score)' : 'Min-Max [0, 1]';
  return {
    ...dataset,
    rows: newRows,
    cleaningHistory: [
      makeAction(`Scaling ${label}`, `Normalizzate ${profiles.length} colonne numeriche`, newRows.length, profiles.length),
      ...dataset.cleaningHistory,
    ],
  };
}

export function dropDatasetColumn(dataset: Dataset, colName: string): Dataset {
  if (dataset.columns.length <= 2) return dataset;
  const columns = dataset.columns.filter((c) => c !== colName);
  const rows = dataset.rows.map((r) => {
    const copy = { ...r };
    delete copy[colName];
    return copy;
  });
  const targetColumn = dataset.targetColumn === colName ? columns[columns.length - 1] : dataset.targetColumn;
  return {
    ...dataset,
    columns,
    rows,
    targetColumn,
    taskType: inferTaskType(rows, targetColumn),
    cleaningHistory: [
      makeAction('Rimozione colonna', `Rimossa colonna "${colName}"`, rows.length, 1),
      ...dataset.cleaningHistory,
    ],
  };
}

export function resetDatasetToOriginal(dataset: Dataset): Dataset {
  return {
    ...dataset,
    rows: dataset.originalRows.map((r) => ({ ...r })),
    columns: [...dataset.originalColumns],
    targetColumn: dataset.originalColumns.includes(dataset.targetColumn)
      ? dataset.targetColumn
      : dataset.originalColumns[dataset.originalColumns.length - 1],
    cleaningHistory: [
      makeAction('Ripristino originale', 'Dataset riportato allo stato iniziale', dataset.originalRows.length, dataset.originalColumns.length),
    ],
  };
}

export function exportDatasetToCSV(dataset: Dataset): string {
  const esc = (v: DataValue) => {
    if (v === null || v === undefined) return '';
    const s = String(v);
    return s.includes(',') || s.includes('"') || s.includes('\n') ? `"${s.replace(/"/g, '""')}"` : s;
  };
  const header = dataset.columns.map(esc).join(',');
  const lines = dataset.rows.map((r) => dataset.columns.map((c) => esc(r[c])).join(','));
  return [header, ...lines].join('\n');
}

export function triggerFileDownload(content: string, filename: string, mime = 'text/plain;charset=utf-8'): void {
  const blob = new Blob([content], { type: mime });
  const url = URL.createObjectURL(blob);
  const a = document.createElement('a');
  a.href = url;
  a.download = filename;
  document.body.appendChild(a);
  a.click();
  document.body.removeChild(a);
  setTimeout(() => URL.revokeObjectURL(url), 1000);
}
