# Modula ML

**Modula ML** è una dashboard interattiva e workbench di Machine Learning eseguibile interamente in locale nel browser, progettata per **ingerire e pulire dataset multi-formato**, **costruire e addestrare modelli predittivi tramite interfaccia drag-and-drop**, **monitorarne le prestazioni in tempo reale** (accuratezza/R², latenza e deriva dei dati PSI), **conservare il registro dei migliori punteggi e dei log operativi** e **generare codice di produzione pronto al deployment** per stack **Bun**, **Vite**, **WebGPU**, **WebNN**, **ONNX Runtime Web**, **TensorFlow.js**, **Scikit-Learn**, **XGBoost** e backend completo **Python FastAPI con CUDA v13.0**.

---

## Indice

1. [A cosa serve e obiettivi](#a-cosa-serve-e-obiettivi)
2. [Funzionalità principali](#funzionalità-principali)
3. [Architettura e funzionamento interno](#architettura-e-funzionamento-interno)
4. [Struttura del repository](#struttura-del-repository)
5. [Modelli di Machine Learning implementati](#modelli-di-machine-learning-implementati)
6. [Metriche di valutazione e rilevamento della deriva (PSI)](#metriche-di-valutazione-e-rilevamento-della-deriva-psi)
7. [Dataset precaricati e formati supportati](#dataset-precaricati-e-formati-supportati)
8. [Guida passo-passo all'utilizzo](#guida-passo-passo-allutilizzo)
9. [Stack tecnologici esportabili e codice generato](#stack-tecnologici-esportabili-e-codice-generato)
10. [Rilevamento hardware locale](#rilevamento-hardware-locale)
11. [Persistenza locale e limiti operativi](#persistenza-locale-e-limiti-operativi)
12. [Installazione e comandi di sviluppo](#installazione-e-comandi-di-sviluppo)
13. [Note tecniche trasparenti sull'esecuzione](#note-tecniche-trasparenti-sullesecuzione)
14. [Roadmap ed estensioni future consigliate](#roadmap-ed-estensioni-future-consigliate)

---

## A cosa serve e obiettivi

Nei processi decisionali basati sui dati non basta addestrare un modello una tantum: è necessario controllare l'intero ciclo di vita **dato → pulizia → addestramento → validazione → monitoraggio post-deployment → riaddestramento → esportazione verso produzione**.

Modula ML riunisce queste fasi in un unico ambiente visuale senza richiedere server esterni o account per la sperimentazione locale:

- **Prototipazione rapida**: verifica in pochi secondi quale algoritmo e quale strategia di preprocessing si comportano meglio su un nuovo dataset tabellare.
- **Data quality e preparazione guidata**: individua valori mancanti, duplicati e anomalie statistiche (IQR) prima che degradino l'addestramento.
- **Osservabilità del modello**: simula flussi in ingresso con deriva controllata delle feature per osservare il calo di accuratezza/R², l'andamento della latenza (media e p95) e l'attivazione delle soglie di allerta **PSI** (*Population Stability Index*).
- **Tracciabilità sperimentale**: confronta le esecuzioni nel registro persistente locale, promuove automaticamente il **Miglior Modello** per dataset e permette di testare singole inferenze sui pesi reali salvati.
- **Passaggio rapido alla produzione**: esporta un pacchetto `.zip` coerente con lo schema effettivo del dataset, i passaggi di pulizia e gli iperparametri scelti.

---

## Funzionalità principali

### 1. Monitoraggio in tempo reale (`Monitoraggio`)
- Striscia KPI piatta con **Accuratezza / R² Normalizzato live** (con delta in punti percentuali rispetto al miglior modello salvato e tasso errore del batch), **Latenza inferenza** (media, p95 e throughput `pred/s`), **Deriva dati (PSI medio)** con etichetta semantica (`Normale`, `Attenzione`, `Critico`) e **Miglior punteggio salvato**.
- Controllo del flusso continuo (avvio/pausa con campionamento ogni `1,8 s` e azzeramento serie temporali).
- Cursore **Deriva in ingresso (0%–100%)** per iniettare scostamenti di distribuzione (*covariate drift*) proporzionali alla deviazione standard di ciascuna feature numerica.
- Grafico ad area per l'andamento della qualità predittiva rispetto alla linea di riferimento (*baseline*) del miglior modello.
- Grafico combinato a doppio asse per **latenza media / p95 (ms)** e **deriva PSI**.
- Tabella **Analisi deriva per feature** con confronto `Media base` vs `Media live`, shift in unità `σ`, valore `PSI` e stato.
- Banner automatico di avviso quando il PSI medio raggiunge la soglia critica (`≥ 0.25`) con accesso rapido al riaddestramento.
- Classifica **Migliori modelli** cliccabile per cambiare al volo il modello monitorato ed elenco degli **eventi e log recenti**.

### 2. Gestione e pulizia dataset (`Dataset e Pulizia`)
- Importazione tramite **drag-and-drop**, **selezione file** oppure **incolla testo grezzo**.
- Rilevamento automatico del delimitatore (`,`, `;`, `\t`), normalizzazione dei valori mancanti (`""`, `null`, `NaN`, `N/A`, `NA`), conversione tipi (`numeric`, `boolean`, `categorical`).
- Selezione della **colonna target** e del **compito ML** (`Classificazione` o `Regressione`, con inferenza automatica e modifica manuale).
- Indicatori istantanei di qualità: numero righe, colonne, celle mancanti, duplicati esatti e outlier IQR.
- Operazioni di pulizia applicabili con un clic (tutte registrate in cronologia e reversibili tramite **Ripristina originale**):
  - Imputazione valori mancanti (**Mediana**, **Media**, **Moda**) o **Eliminazione righe incomplete**
  - **Rimozione duplicati esatti**
  - **Clipping outlier IQR** (`[Q1 − 1.5·IQR, Q3 + 1.5·IQR]`)
  - **Standardizzazione Z-score** (`(x − μ) / σ`)
  - **Scaling Min-Max `[0, 1]`**
  - **Eliminazione singole colonne** non target (mantenendo almeno 2 colonne)
- Tre sotto-viste:
  - **Tabella dati**: paginata (18 righe per pagina), ricercabile su tutte le colonne, con evidenziazione delle celle `NULL`.
  - **Profilo colonne**: statistiche descrittive (unici, mancanti, outlier, media, mediana, deviazione standard), **istogrammi a 8 bin** per variabili numeriche e barre di frequenza per variabili categoriche.
  - **Operazioni**: cronologia cronologica dettagliata delle trasformazioni applicate.
- Esportazione del dataset pulito in **CSV** o **JSON**.

### 3. Costruttore modelli drag-and-drop (`Costruttore Modelli`)
- Palette sinistra con blocchi trascinabili (e cliccabili per accessibilità da tastiera/touch):
  - **Colonne disponibili** (feature escludibili/includibili)
  - **Blocchi architettura** (`Rete Neurale MLP`, `Regressione Logistica` / `Ridge`, `Random Forest`, `K-Nearest Neighbors`)
  - **Preprocessing e scaling** (`StandardScaler`, `Min-Max [0, 1]`, `RobustScaler`, `Nessuno`)
  - **Acceleratore hardware locale** (`WebGPU`, `WebNN`, `WASM SIMD`, `CPU Locale`) con stato rilevato in tempo reale
- Quattro slot ordinati della pipeline attiva (`01. Feature in ingresso` → `02. Scaling` → `03. Modello predittivo` → `04. Esecuzione locale`).
- Pannello iperparametri dinamico in base all'architettura scelta:
  - Split validazione (`15%`, `20%`, `25%`, `30%`)
  - Epoche, Learning Rate, Batch Size (MLP e regressioni lineari/logistiche)
  - Numero layer nascosti (`1–3`), neuroni per layer (`8–32`), attivazione (`ReLU`, `Tanh`, `Sigmoid`), ottimizzatore (`Adam`, `SGD`) per MLP
  - Numero alberi (`5–35`) e profondità massima (`2–9`) per Random Forest
  - Numero vicini `K` (`1–15`) per KNN
- Esecuzione asincrona interrompibile in qualsiasi momento (`AbortController`) con barra di avanzamento.
- Grafici live epoca-per-epoca: **Loss (train vs validazione)** e **Accuratezza / R² (train vs validazione)**.
- Pannello risultati finale con badge **Nuovo miglior punteggio**, metriche dettagliate (`Accuratezza`, `F1 Macro`, `Precisione`, `Recall` oppure `R²`, `RMSE`, `MAE`, più `Latenza media` e durata), **grafico importanza feature**, **matrice di confusione** (classificazione) o **scatter Reale vs Previsto** (regressione).

### 4. Grafo architetturale del modello e previsione live (`Grafo Modello`)
- Visualizzazione SVG dedicata adattata dinamicamente al modello selezionato (**Ingressi → Struttura interna del modello → Uscite**):
  - **MLP / Regressione Logistica / Ridge**: grafo neurale a strati con connessioni colorate in base al segno reale dei pesi (verde ottanio positivo, rosso negativo).
  - **Random Forest**: diagramma ad albero decisionale CART ispezionabile (selettore per cambiare albero nell'ensemble) con soglie di split e foglie finali.
  - **KNN**: grafo radiale di prossimità euclidea tra punto di query, vicini `K` più prossimi e nodo di uscita pesato.
  - **RNN Vanilla, LSTM, GRU, Bi-LSTM e Stacked LSTM**: sequenza srotolata nel tempo ($t_1 \dots t_T$) con blocchi e porte (`f · i · c̃ · o` / `z · r · h̃` / `tanh`), corsie bidirezionali per Bi-LSTM e doppio strato `L1 → L2` per Stacked LSTM.
- Form integrato con valori in ingresso tipizzati (pulsante **Campione casuale**) e pulsante **Fai previsione col modello** che esegue realmente `predictSingleRow()`, misura la latenza locale, mostra confidenza/probabilità ed evidenzia sul grafo il nodo o la foglia di uscita attiva.

### 5. Scelta stack tecnologico ed export codice (`Stack ed Export`)
- Selezione **Runtime / ambiente**: `Full-Stack Ibrido`, `Bun + Vite`, `Python + CUDA v13`, `Vite + Node.js`.
- Selezione **Libreria ML**: `PyTorch 2.x (CUDA v13)`, `ONNX Runtime Web`, `TensorFlow.js`, `WebGPU WGSL Nativo`, `Scikit-Learn`, `XGBoost GPU`.
- Opzioni di build/deployment: acceleratore target (`CUDA v13.0`, `WebGPU`, `WebNN`, `WASM SIMD`, `CPU Locale`), precisione (`FP32`, `FP16 AMP`, `INT8`), porta API, inclusione **FastAPI**, **Dockerfile CUDA v13** e **metriche Prometheus**.
- Browser integrato dei file generati con anteprima sintattica, **Copia**, **Scarica file** singolo e **Scarica progetto (`.zip`)** generato tramite `JSZip` (che include anche `README.md` di avvio rapido e `artifacts/model_weights_browser.json` con i pesi reali addestrati nel browser).

### 6. Registro migliori punteggi, sandbox di inferenza e log (`Registro e Log`)
- Tabella persistente degli addestramenti ordinata per punteggio primario decrescente, con indicazione del modello migliore (`Trophy`), selezione per il monitoraggio, esportazione checkpoint `.json` completo (configurazione, scaler, baseline e pesi) ed eliminazione.
- **Sandbox di previsione singola**: genera automaticamente un form tipizzato (menu a tendina per colonne categoriche, input numerici per feature continue) precompilato con una riga reale del dataset ed esegue la previsione tramite `predictSingleRow` restituendo classe/valore stimato, confidenza, distribuzione di probabilità e latenza locale misurata in millisecondi.
- **Visualizzatore log strutturati**: filtro per livello (`Tutti`, `Info`, `Successo`, `Avvisi`, `Errori`), ricerca testuale full-text su messaggio/categoria/dettagli, esportazione CSV e pulizia.

### Interfaccia, tooltip contestuali e temi
- Layout responsive con sidebar laterale fissa su desktop (`248px`) e drawer mobile.
- **Spiegazioni in hover (`InfoTooltip`)**: ogni pulsante di modello, controllo di pulizia, navigazione, acceleratore hardware e azione principale dispone di un tooltip descrittivo renderizzato tramite React Portal (mai tagliato da contenitori scrollabili) con descrizione operativa e suggerimento d'uso.
- Supporto completo **Tema chiaro / Tema scuro** (variante Tailwind v4 `@custom-variant dark`) salvato in `localStorage`.
- Numeri tabulari (`tabular-nums` + `JetBrains Mono`) per allineamento verticale preciso in tabelle, KPI, timestamp e codice.

---

## Architettura e funzionamento interno

```text
┌────────────────────────────────────────────────────────────────────────┐
│                           Browser (React 19)                           │
│                                                                        │
│  ┌──────────────┐   ┌────────────────────┐   ┌──────────────────────┐  │
│  │ datasetUtils │──▶│     mlEngine       │──▶│   MonitoringView     │  │
│  │ Parser/Clean │   │ Train / Predict /  │   │ KPI · Charts · PSI   │  │
│  │ Profiler     │   │ PSI Drift Detector │   │ Drift Table · Logs   │  │
│  └──────────────┘   └────────────────────┘   └──────────────────────┘  │
│         │                     │                          ▲             │
│         ▼                     ▼                          │             │
│  ┌──────────────┐   ┌────────────────────┐   ┌───────────┴──────────┐  │
│  │   hardware   │   │   localStorage     │   │  RegistryLogsView    │  │
│  │ WebGPU/WebNN │   │ Runs · Logs ·Theme │   │ Best Score · Sandbox │  │
│  │ WASM/CPU     │   │                    │   │ Log Filter / CSV     │  │
│  └──────────────┘   └────────────────────┘   └──────────────────────┘  │
│                               │                                        │
│                               ▼                                        │
│                     ┌────────────────────┐                             │
│                     │   codeGenerator    │──▶ Export .zip (JSZip)      │
│                     │ Bun/Vite/WGSL/Py   │    (Frontend + CUDA v13)    │
│                     └────────────────────┘                             │
└────────────────────────────────────────────────────────────────────────┘
```

### Flusso di avvio automatico (`src/App.tsx`)
1. Carica il tema salvato e gli eventuali modelli/log già presenti in `localStorage`.
2. Esegue il probe reale delle capacità hardware tramite `detectHardwareCapabilities()`.
3. Se il registro locale è vuoto (primo avvio), esegue automaticamente una rapida pulizia (duplicati + imputazione mediana) sul dataset precaricato **Rischio Churn Telecom**, addestra una **Rete Neurale MLP** iniziale (`28` epoche) e genera `8` batch reali di monitoraggio per popolare immediatamente grafici, deriva PSI e log senza schermate vuote.

### Ciclo di monitoraggio continuo
Quando il flusso è attivo (`isStreaming = true`), un timer esegue ogni `1800 ms` la funzione `computeMonitoringBatch(activeModel, dataset, step, driftIntensity)`:
1. Campiona un batch reale dal dataset associato al modello (`12–36` righe).
2. Applica una perturbazione gaussiana leggera più lo shift proporzionale a `driftIntensity` sulle feature numeriche.
3. Applica lo stesso `ScalerStats` del training e invoca i pesi reali del modello (`predictVector`).
4. Calcola accuratezza (o R² clamped `[0, 100]`) del batch, tasso errore, latenza media/p95 e **PSI** per ciascuna feature rispetto ai bin di baseline salvati nel modello.
5. Mantiene gli ultimi `30` punti sul grafico e genera automaticamente log `warning` (`PSI ≥ 0.12`, ogni 4 step) o `error` (`PSI ≥ 0.25`, ogni 3 step).

---

## Struttura del repository

```text
/
├── index.html                        # Entry HTML, meta SEO e Google Fonts (Plus Jakarta Sans, Public Sans, JetBrains Mono)
├── metadata.json                     # Nome e descrizione applicazione
├── package.json                      # Dipendenze e script Vite / TypeScript
├── tsconfig.json                     # Configurazione TypeScript
├── vite.config.ts                    # Configurazione Vite + Tailwind CSS v4 + copia src/assets
├── README.md                         # Documentazione completa del progetto
└── src/
    ├── main.tsx                      # Mount React root
    ├── index.css                     # Import Tailwind v4, @custom-variant dark, font e scrollbar
    ├── App.tsx                       # Shell applicativa, stato globale, loop monitoraggio e persistenza
    ├── types/
    │   └── ml.ts                     # Interfacce TypeScript condivise (dataset, training, pesi, drift, log, export)
    ├── lib/
    │   ├── hardware.ts               # Probe WebGPU, WebNN, WebAssembly SIMD, CPU core e deviceMemory
    │   ├── datasetUtils.ts           # Dataset campione, parser CSV/TSV/JSON/JSONL, profiler, pulizia, export CSV
    │   ├── mlEngine.ts               # Engine ML completo in TypeScript (train, eval, predict, PSI drift)
    │   ├── rnnEngine.ts              # Engine BPTT per RNN Vanilla, LSTM, GRU, Bi-LSTM e Stacked LSTM
    │   └── codeGenerator.ts          # Generatore codice multi-stack (Bun, Vite, WGSL, WebNN, ONNX, TF.js, Py CUDA 13)
    └── components/
        ├── InfoTooltip.tsx           # Tooltip viewport-aware via React Portal per pulsanti e modelli
        ├── MonitoringView.tsx        # Dashboard monitoraggio real-time, grafici Recharts, deriva feature e classifica
        ├── DatasetView.tsx           # Upload drag-and-drop, incolla dati, pulizia, tabella, profili e cronologia
        ├── ModelBuilderView.tsx      # Costruttore pipeline drag-and-drop, iperparametri e curve live
        ├── ModelGraphView.tsx        # Grafo SVG interattivo (Ingressi → Modello → Uscite) e previsione singola
        ├── ExportStackView.tsx       # Configuratore stack, anteprima codice multi-file ed export .zip
        └── RegistryLogsView.tsx      # Registro modelli, sandbox inferenza singola e log viewer esportabile
```

---

## Modelli di Machine Learning implementati

Tutti i modelli presenti in `src/lib/mlEngine.ts` sono addestrati realmente nel browser con vettori numerici, encoding automatico delle categoriche (**One-Hot Encoding** fino alle 10 categorie più frequenti per colonna), gestione dei valori nulli (imputazione mediana/moda durante l'encoding) e split train/validation mescolato con seed deterministico (`createRng`).

| Modello | Chiave interna | Compiti supportati | Funzionamento e dettagli implementativi |
| :--- | :--- | :--- | :--- |
| **Rete Neurale MLP** | `mlp` | Classificazione binaria/multiclasse & Regressione | Percettrone multistrato (`1–3` layer nascosti, `4–64` neuroni), attivazioni `ReLU`, `Tanh` o `Sigmoid`, inizializzazione Xavier/Glorot, backpropagation completa con mini-batch, regolarizzazione L2, ottimizzatore `Adam` o `SGD`. Per classificazione usa `Softmax + Cross-Entropy`; per regressione normalizza il target e minimizza `MSE`. Importanza feature stimata dalla somma dei pesi assoluti del primo strato. |
| **Regressione Logistica** | `logistic_regression` | Classificazione binaria e multiclasse | Modello lineare con uscita `Softmax` addestrato tramite mini-batch Gradient Descent con regolarizzazione L2. Importanza feature derivata dai pesi assoluti appresi. |
| **Regressione Lineare Ridge** | `linear_regression` | Regressione | Modello lineare con target standardizzato e penalizzazione L2 addestrato tramite mini-batch Gradient Descent per stabilità numerica. |
| **Random Forest** | `random_forest` | Classificazione & Regressione | Ensemble bagging di alberi decisionali **CART** (`3–40` alberi, profondità massima `2–10`). Campionamento bootstrap delle righe e sottoinsieme casuale di `√d` feature ad ogni nodo. Usa **impurità di Gini** per classificazione e **riduzione della varianza** per regressione. Le importanze delle feature derivano dal guadagno pesato sui nodi. |
| **K-Nearest Neighbors (KNN)** | `knn` | Classificazione & Regressione | Classificatore/regressore basato su distanza euclidea pesata per l'inverso della distanza (`1 / (d + 1e-4)`). Memorizza gli esempi di training scalati e genera la curva progressiva al variare di `K`. Importanza feature stimata tramite correlazione assoluta con il target. |
| **RNN Vanilla (Elman)** | `rnn_vanilla` | Classificazione & Regressione | Cella ricorrente classica $h_t = \tanh(W_{xh} x_t + W_{hh} h_{t-1} + b_h)$ addestrata tramite **BPTT** (*Backpropagation Through Time*) con *gradient norm clipping*. |
| **LSTM (Long Short-Term Memory)** | `lstm` | Classificazione & Regressione | Architettura a 4 porte (*forget*, *input*, *candidate*, *output*) con stato di cella $c_t$ e bias *forget* inizializzato a `1.0` per preservare il flusso dei gradienti su dipendenze lunghe. |
| **GRU (Gated Recurrent Unit)** | `gru` | Classificazione & Regressione | Variante compatta a 2 porte (*update* $z_t$ e *reset* $r_t$) che bilancia memoria a lungo termine e minor numero di parametri. |
| **Bi-LSTM Bidirezionale** | `bilstm` | Classificazione & Regressione | Elabora la sequenza in entrambe le direzioni (`forward` e `backward`) concatenando gli stati finali $[h_T^{\text{fwd}}, h_0^{\text{bwd}}]$ nello strato denso di uscita. |
| **Stacked LSTM (2 Layer)** | `stacked_lstm` | Classificazione & Regressione | Due celle LSTM impilate in profondità dove il secondo strato elabora l'intera sequenza di stati nascosti $\{h_t^{(1)}\}$ prodotta dal primo, con BPTT multi-strato. |

### Gestione delle sequenze per RNN e LSTM
I vettori tabulari codificati (di dimensione `numFeatures`) vengono suddivisi in `seqLen` passi temporali (`2–8` step configurabili) di dimensione `stepDim = ceil(numFeatures / seqLen)` tramite `vectorToSequence()`, con *padding* finale a zero se necessario. Questo consente di addestrare e interrogare tutti i modelli ricorrenti sia su **serie temporali con colonne lag** (come il dataset **Carico Energetico Orario**) sia su qualsiasi dataset tabellare o nella sandbox di previsione singola. Per stabilità numerica ogni modello ricorrente applica **global gradient norm clipping** (`0.5`, `1.0`, `2.0`, `5.0`).

### Scaling supportati nella pipeline di training
- **StandardScaler**: `(x − μ) / σ`
- **Min-Max `[0, 1]`**: `(x − min) / (max − min)`
- **RobustScaler**: `(x − mediana) / IQR`
- **Nessuno**: lascia invariati i valori (nota: per modelli diversi da `random_forest` viene applicato `standard` di sicurezza per evitare divergenza dei gradienti).

### Formati serializzati dei pesi (`SerializedWeights`)
Ogni addestramento produce un artefatto JSON autocontenuto (`TrainedModelArtifact`) salvabile ed esportabile con:
- `kind: 'linear'` → matrici `W` e bias `b`
- `kind: 'mlp'` → array di layer `{ W, b }` + funzione di attivazione
- `kind: 'forest'` → struttura ricorsiva dei nodi `DecisionTreeNode`
- `kind: 'knn'` → matrice di riferimento `X`, target `y` e valore `k`
- `scaler`, `featureSpecs`, `targetClasses` / `targetStats`, `baselines` e `metrics`.

---

## Metriche di valutazione e rilevamento della deriva (PSI)

### Classificazione
- **Accuratezza**: quota di predizioni corrette sul set di validazione.
- **Precisione, Recall e F1 Macro**: mediate equamente su tutte le classi.
- **Cross-Entropy / Log Loss**: penalità probabilistica logaritmica.
- **Matrice di confusione**: conteggi `[classe reale][classe predetta]`.

### Regressione
- **R² Score**: coefficiente di determinazione (limitato inferiormente a `-1` per visualizzazione stabile).
- **RMSE**: radice dell'errore quadratico medio.
- **MAE**: errore assoluto medio.
- **MAPE**: errore percentuale assoluto medio (sui target non nulli).
- **Residui / Scatter**: prime 80 coppie `(reale, previsto, errore)`.

### Metriche operative
- **Latenza media e p95 (`ms`)**: misurate durante la valutazione con `performance.now()`.
- **Throughput (`pred/s`)**: stimato come `1000 / avgLatencyMs`.
- **Durata training (`ms`)**.

### Population Stability Index (PSI)
Per ogni feature numerica il sistema costruisce un istogramma baseline a `6` bin sul set di training (con pavimento `0.005` per evitare divisioni per zero) e lo confronta con la distribuzione del batch live:

$$\text{PSI} = \sum_{b=1}^{6} (A_b - E_b) \cdot \ln\left(\frac{A_b}{E_b}\right)$$

dove $E_b$ è la quota attesa nel training e $A_b$ la quota osservata nel flusso live.

| Intervallo PSI | Stato in dashboard | Significato operativo |
| :--- | :--- | :--- |
| `< 0.10` | **Normale** | Distribuzione stabile rispetto al training |
| `0.10 – 0.249` | **Attenzione** | Scostamento moderato; genera log `warning` |
| `≥ 0.25` | **Critico** | Deriva significativa; genera banner di allerta e log `error` |

---

## Dataset precaricati e formati supportati

### Formati in ingresso accettati
- **CSV** (`.csv`): virgola `,` o punto e virgola `;` rilevati automaticamente, gestione campi tra virgolette e escape `""`.
- **TSV** (`.tsv`): separatore tabulazione `\t`.
- **JSON** (`.json`): array di oggetti oppure oggetto contenente una proprietà array.
- **JSONL / NDJSON** (`.jsonl`, `.ndjson`): un oggetto JSON valido per riga.
- **Testo incollato** (`.txt` / textarea dedicata).

> Tutti i file vengono letti ed elaborati interamente nel browser tramite `File.text()` senza alcun upload verso server remoti.

### Dataset campione inclusi (`src/lib/datasetUtils.ts`)
Ogni dataset include intenzionalmente valori mancanti, outlier e/o duplicati per permettere di testare concretamente la pulizia dati:

1. **Rischio Churn Telecom** (`Classificazione`, 320 righe + 4 duplicati)
   - Colonne: `anzianita_mesi`, `canone_mensile`, `gb_traffico`, `ticket_supporto`, `ritardi_pagamento`, `piano_tariffario`, `metodo_pagamento`, target `churn` (`Si` / `No`).
2. **Qualità Sensori Industriali** (`Classificazione`, 280 righe + 2 duplicati)
   - Colonne: `temperatura_c`, `vibrazione_mms`, `pressione_bar`, `rpm_motore`, `ore_esercizio`, `linea_produzione`, target `guasto` (`Normale` / `Anomalia`).
3. **Previsione Prezzi Immobiliari** (`Regressione`, 260 righe)
   - Colonne: `superficie_mq`, `locali`, `eta_edificio`, `distanza_centro_km`, `piano`, `zona`, `classe_energetica`, target `prezzo_eur`.
4. **Carico Energetico Orario** (`Regressione`, 280 righe — serie temporale)
   - Colonne: `ora_giorno`, `giorno_settimana`, `temperatura_c`, `umidita_pct`, `irradianza_wm2`, `carico_lag1_mw`, `carico_lag2_mw`, target `carico_mw`. Ideale per confrontare **LSTM**, **GRU**, **Bi-LSTM**, **Stacked LSTM** e **RNN Vanilla**.

---

## Guida passo-passo all'utilizzo

1. **Esplora il Monitoraggio**: all'apertura la vista **Monitoraggio** mostra già il flusso live sul modello base. Prova ad aumentare il cursore **Deriva in ingresso** verso il `60%–90%` per vedere scendere l'accuratezza e salire PSI, latenza e allerte nei log.
2. **Prepara o carica un dataset**: vai su **Dataset e Pulizia**, trascina un tuo file CSV/JSON (oppure scegli un dataset campione), ispeziona **Profilo colonne**, correggi i valori mancanti (`Mediana`), rimuovi i duplicati e applica il **Clipping outlier IQR**. Se vuoi cambiare variabile da prevedere, seleziona la nuova **Colonna target**.
3. **Costruisci e addestra il modello**: apri **Costruttore Modelli**, trascina le feature desiderate dentro `01. Feature in ingresso`, scegli **Scaling**, **Modello predittivo** (es. `Random Forest` o `Rete Neurale MLP`) e **Esecuzione locale**, regola gli iperparametri e clicca **Avvia addestramento**. Osserva le curve di Loss e punteggio e verifica matrice di confusione / importanza feature.
4. **Ispeziona il grafo e fai previsioni**: apri **Grafo Modello** per esplorare la topologia del modello (albero CART, rete neurale pesata, vicinato KNN o cella RNN/LSTM srotolata nel tempo), modifica gli ingressi o premi **Campione casuale** e clicca **Fai previsione col modello** per vedere evidenziato il risultato sul grafo.
5. **Confronta e testa le previsioni**: passa a **Registro e Log** per verificare se il modello appena addestrato ha battuto il record precedente, inserisci valori personalizzati nella **Sandbox di previsione singola** e scarica eventualmente il file `_checkpoint.json` dei pesi o i log in CSV.
6. **Esporta per la produzione**: apri **Stack ed Export**, seleziona ad esempio `Full-Stack Ibrido` + `PyTorch 2.x (CUDA v13)` + `CUDA v13.0`, ispeziona i file generati e clicca **Scarica progetto (`.zip`)**.

---

## Stack tecnologici esportabili e codice generato

In base alle opzioni scelte in **Stack ed Export**, `src/lib/codeGenerator.ts` genera dinamicamente i seguenti file adattati a colonne, target, cleaning history e iperparametri correnti:

| File generato | Condizione | Contenuto principale |
| :--- | :--- | :--- |
| `model_manifest.json` | Sempre | Metadati completi: stack scelto, schema dataset, passi di pulizia, metriche migliori, scaler e `featureSpecs`. |
| `package.json` | Runtime Bun / Vite / Hybrid | Script pronti per `bunx --bun vite` o `vite`, dipendenze `onnxruntime-web` o `@tensorflow/tfjs` se selezionate. |
| `vite.config.ts` | Runtime Bun / Vite / Hybrid | Header `COOP`/`COEP` per `SharedArrayBuffer`, compatibilità `esnext` e configurazione `optimizeDeps`. |
| `src/server.ts` | Runtime Bun / Hybrid | Server HTTP `Bun.serve` con endpoint `/health` e `/predict` (con proxy opzionale verso `CUDA_BACKEND_URL`). |
| `src/shaders/dense_layer.wgsl` | WebGPU o WGSL Nativo | Compute shader WGSL nativo (`@workgroup_size(64)`) per inferenza densa FP32 + attivazione. |
| `src/inference_webnn.ts` | Acceleratore WebNN | Grafo `MLGraphBuilder` W3C WebNN con `matmul`, `add` e `softmax` opzionale. |
| `src/inference_onnx.ts` | Libreria ONNX Runtime Web | Sessione `InferenceSession` con priorità provider `webgpu` e fallback `wasm`. |
| `src/inference_tfjs.ts` | Libreria TensorFlow.js | Modello `tf.sequential` compilato con backend `@tensorflow/tfjs-backend-webgpu`. |
| `backend/requirements.txt` | Python / FastAPI / PyTorch / Sklearn / XGB | Dipendenze Python con wheel index `cu130` (`--extra-index-url https://download.pytorch.org/whl/cu130`) e `prometheus-client` opzionale. |
| `backend/train.py` | Python / FastAPI / PyTorch / Sklearn / XGB | Script riproducibile con pulizia Pandas, `StandardScaler`, training PyTorch (con AMP FP16 su CUDA), XGBoost (`tree_method="hist"`) o Scikit-Learn (`RandomForest`) e salvataggio artefatti. |
| `backend/main.py` | Checkbox FastAPI attiva | API FastAPI con CORS, `/health` (stato CUDA, versione, latenza media/p95), `/predict` con validazione Pydantic e rilevamento `drift_alert`. |
| `Dockerfile.cuda13` | Checkbox Dockerfile attiva | Immagine basata su `nvidia/cuda:13.0.0-cudnn-runtime-ubuntu24.04` con Python 3.12 e avvio Uvicorn. |
| `docker-compose.yml` | Checkbox Dockerfile attiva | Configurazione locale con GPU passthrough NVIDIA (`capabilities: [gpu]`). |
| `artifacts/model_weights_browser.json` | Incluso nello `.zip` se esiste un modello | Pesi serializzati reali addestrati nel browser, scaler e metriche. |
| `README.md` | Incluso nello `.zip` | Istruzioni di avvio rapido per frontend Bun+Vite e backend Python+CUDA v13. |

---

## Rilevamento hardware locale

Il modulo `src/lib/hardware.ts` interroga direttamente le API standard del browser:
- **WebGPU**: verifica `navigator.gpu.requestAdapter()` e legge `vendor`, `architecture`, `description` / `device` se esposti.
- **WebNN**: verifica la presenza di `navigator.ml`.
- **WebAssembly & SIMD**: esegue una validazione reale di un modulo minimale con opcode SIMD (`WebAssembly.validate(...)`).
- **CPU & Memoria**: legge `navigator.hardwareConcurrency` e `navigator.deviceMemory` (dove supportato).

Questi dati vengono mostrati nella sidebar sotto **Capacità locali** e usati nel **Costruttore Modelli** per indicare disponibilità reale o fallback CPU.

---

## Persistenza locale e limiti operativi

Modula ML utilizza `localStorage` del browser senza database remoti:

| Chiave `localStorage` | Contenuto | Limite memorizzato |
| :--- | :--- | :--- |
| `modula_ml_runs_v1` | Storico dei modelli addestrati (inclusi pesi, scaler, baseline e metriche) | Ultime `20` esecuzioni |
| `modula_ml_logs_v1` | Log operativi strutturati (`info`, `success`, `warning`, `error`) | Ultimi `120` log salvati (`200` in memoria) |
| `modula_ml_theme_v1` | Preferenza tema (`light` / `dark`) | Singola stringa |

> **Nota sui dataset**: i dataset caricati dall'utente vivono nella memoria di sessione del browser (ricaricare la pagina ripristina i 3 dataset campione, mentre modelli addestrati e log restano salvati in `localStorage`).

---

## Installazione e comandi di sviluppo

### Prerequisiti
- **Node.js 20+** oppure **Bun 1.1+**
- Browser moderno (consigliato Chromium aggiornato per supporto completo WebGPU)

### Avvio locale con npm
```bash
npm install
npm run dev
```

### Avvio locale con Bun
```bash
bun install
bunx --bun vite --port 3000 --host 0.0.0.0
```

### Script disponibili in `package.json`
| Comando | Descrizione |
| :--- | :--- |
| `npm run dev` | Avvia il server Vite sulla porta `3000` (`--host 0.0.0.0`) |
| `npm run build` | Compila il bundle di produzione in `dist/` |
| `npm run preview` | Serve localmente il build di produzione |
| `npm run lint` | Esegue il controllo statico TypeScript (`tsc --noEmit`) |
| `npm run clean` | Rimuove `dist/` e `server.js` |

### Esecuzione del backend Python CUDA v13 esportato
Dopo aver scaricato il pacchetto `.zip` dalla scheda **Stack ed Export**:
```bash
unzip <nome_progetto>.zip -d deploy_ml
cd deploy_ml
python3 -m venv .venv && source .venv/bin/activate
pip install -r backend/requirements.txt
DATASET_PATH=data/dataset.csv python backend/train.py
uvicorn backend.main:app --host 0.0.0.0 --port 8000
```
Oppure con Docker e GPU NVIDIA (CUDA v13.0):
```bash
docker compose up --build
```

---

## Note tecniche trasparenti sull'esecuzione

Per correttezza ingegneristica è utile distinguere chiaramente cosa gira **già nativamente nel browser** da ciò che viene **generato per esecuzione esterna o GPU dedicata**:

- **Reale e immediato in-browser**: parsing multi-formato, profilazione statistica, pulizia dataset, addestramento matematico di MLP / Logistic / Ridge / Random Forest / KNN, calcolo metriche di validazione, matrice di confusione, importanza feature, inferenza nella sandbox, rilevamento **PSI** sui batch di monitoraggio, probe hardware (`WebGPU`/`WebNN`/`WASM SIMD`/`CPU`), persistenza in `localStorage` e generazione/download `.zip`.
- **Execution engine locale**: l'addestramento dentro la web app è implementato in **TypeScript puro** con yielding asincrono (`setTimeout(16ms)`) tra le epoche. La selezione `WebGPU` / `WebNN` / `WASM` / `CPU` nel costruttore definisce la configurazione registrata nel modello, la stima di overhead hardware nel monitoraggio e lo stack di esportazione; non compila né esegue ancora kernel WGSL/WebNN durante il loop di training interno al browser.
- **Backend Python CUDA v13**: la web app non richiede né esegue Python al proprio interno; genera invece codice FastAPI, script di training (`PyTorch`, `Scikit-Learn`, `XGBoost`), `Dockerfile.cuda13` e `docker-compose.yml` completi da eseguire localmente o in produzione.

---

## Roadmap ed estensioni future consigliate

1. **Web Worker dedicato per il training**: spostare `trainModelInBrowser` in un Web Worker per mantenere i 60 fps anche su dataset con decine di migliaia di righe e reti profonde.
2. **Backend di addestramento WebGPU / WGSL reale**: collegare gli shader WGSL (o `@tensorflow/tfjs-backend-webgpu` / `onnxruntime-web`) direttamente al loop di training in-browser per accelerazione matriciale su GPU.
3. **Connettore live verso `backend/main.py`**: aggiungere in `MonitoringView` una modalità *Backend Remoto* che interroga via `fetch`/WebSocket gli endpoint `/health` e `/predict` del server Python CUDA v13 o Bun.
4. **Esportazione pesi verso ONNX / Safetensors**: convertire `SerializedWeights` in un binario `.onnx` reale caricabile direttamente da `onnxruntime-web` e Python `onnxruntime`.
5. **Validazione incrociata e AutoML**: introdurre *k-fold cross-validation*, *grid/random search* automatico sugli iperparametri e promozione automatica del modello vincente.
6. **Persistenza dataset in IndexedDB**: salvare anche dataset caricati di grandi dimensioni localmente oltre la sessione corrente senza saturare il limite di `localStorage`.
7. **Supporto formati binari**: estendere `datasetUtils.ts` con supporto **Apache Parquet** (via `parquet-wasm`) ed **Excel `.xlsx`**.
8. **Deriva avanzata e explainability**: aggiungere test di **Kolmogorov-Smirnov**, **Jensen-Shannon divergence**, rilevamento drift sulle predizioni (*concept drift*) e spiegazioni locali per singola istanza (stile SHAP / permutazione).
9. **Metriche di produzione e alerting**: integrare export diretto verso Prometheus/Grafana, notifiche webhook al superamento delle soglie PSI e confronto A/B tra due versioni di modello sullo stesso flusso.
10. **Internazionalizzazione (i18n) e multi-utente**: estrarre le stringhe UI per supportare IT/EN e, in scenari enterprise, integrare autenticazione e storage condiviso dei registri esperimenti.
