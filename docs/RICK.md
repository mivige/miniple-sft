# Appunti di Rick — Track E, ruolo P1 (dati SFT + chat template)

Note personali di lavoro: spiegazioni, piano e **registro delle decisioni**.
Le regole del progetto stanno in `AGENTS.md`; i riferimenti ufficiali sono
`docs/TRACKS.md` (sezione E), `docs/PROTOCOL.md` (*What counts as a token*,
*Data and benchmark integrity*) e `docs/CODE_GUIDE.md` (riga SFT).

---

## Registro decisioni

Ogni scelta: data, decisione, motivo, con chi è stata concordata.

| Data | Argomento | Decisione | Motivo | Concordata con |
|---|---|---|---|---|
| 2026-11-26 | Ambiente | venv `.venv/` con Python 3.12.13, `torch==2.8.0` (CPU/MPS, macOS), `requirements.txt`; freeze in `environment.txt` | `scripts/install.sh` è solo Linux+CUDA; su Mac si usa il percorso CPU di `docs/SETUP.md` | — |
| | Allineamento maschera | *da decidere* (proposta: allineata a `ids`, P2 usa `mask[1:]`; è la convenzione di nanochat, [F1](#fonti)) | | P2 |
| 2026-11-27 | Ruolo `system` | Ammesso solo come primo messaggio, unito al primo `user` come `system + "\n\n" + user`; altrimenti `ValueError` | Il tokenizer non ha un token system; stessa scelta del chat template di nanochat (origine del nostro tokenizer), di Gemma 1–3 e di Llama 2 — vedi [F1–F3](#fonti) | da comunicare a tutti |
| 2026-11-27 | Contenuto vuoto | `content` vuoto o di soli spazi → `ValueError` (lo script dati lo conta come scartato) | Una risposta vuota con loss su `<\|assistant_end\|>` insegnerebbe a fermarsi subito. **Nessun paper trovato** che lo studi: motivazione nostra | — |
| 2026-11-27 | Loss multi-turn | v0: loss su **tutti** i turni assistente (implementata in `_build`) | Ogni risposta è un esempio buono, non sprecarla; anche nanochat supervisiona tutti i turni ([F1](#fonti)). Facile da cambiare se serve un'ablation | da comunicare a P2 |
| 2026-11-27 | Lunghezza massima | `len(ids) <= 2048` (`MAX_LEN`, helper `fits`); le conversazioni più lunghe vengono **scartate** dallo script dati, `render` non tronca mai | Scelta conservativa: va bene sia se il trainer usa `ids[:-1]` (basterebbe ≤ 2049) sia se usa `ids` intero; si perdono al massimo le conversazioni lunghe esattamente 2049. Scartare invece di troncare: preferenza dell'issue, evita risposte tagliate a metà | da confermare con P2 come taglia le sequenze |
| 2026-11-27 | Sanitization | `encode_special_tokens = True` su un'istanza privata del tokenizer (in `_load_tokenizer`); il contenuto non viene altrimenti modificato | Verificato che senza l'opzione `<\|assistant_end\|>` nel testo diventa l'ID 32763; con l'opzione resta testo e il round-trip è esatto. Equivale a `encode_ordinary` di nanochat ([F1](#fonti)) | — |
| 2026-11-27 | Dataset | **`HuggingFaceTB/smol-smoltalk` @ `f73fe857d519ff6ac5af2ea67c4d3834da7b8bcc`** — vedi [Confronto dataset](#confronto-dataset-sft-2026-11-27) | Costruito per modelli < 1B (SmolLM2-135M/360M), usato da nanochat per la SFT, Apache-2.0, inglese. Resta aperto il trattamento di `smol-contraints` (simile a IFEval) | **confermato dalla squadra** |
| 2026-11-27 | Conversazioni che finiscono con user | **Scartate** (e contate), non modificate | Nel campione 14/10k (~0.15%), tutte da `everyday-conversations`: perdita trascurabile; "scartiamo e contiamo, non modifichiamo" è più facile da difendere | — |
| 2026-11-27 | Chiave della deduplica esatta | Lato prompt = system + turni user (normalizzati), si tiene la prima occorrenza | Il solo lato user unirebbe compiti diversi di smollm-rewrite (stesso testo, system diverso). I near-duplicate (C2) si cercano sul lato user ma servono solo a decidere lo split, non a scartare | — |
| 2026-11-27 | Cluster grandi e split | Cluster con > 3 conversazioni (`MAX_EVAL_CLUSTER`) vanno **sempre in train**; dev e test si riempiono solo con cluster ≤ 3 | Un cluster grande (es. 316 indovinelli magpie) finito nel test ne occuperebbe il 16%; così dev/test restano vari e nessun quasi-duplicato attraversa gli split | — |
| 2026-11-27 | Unione dei quasi-duplicati | Tutte le coppie di ogni bucket LSH; unione se la somiglianza stimata è ≥ 0.75 | Un controllo con Jaccard esatto ha trovato 7 quasi-duplicati sfuggiti col confronto "solo col primo"; dopo la correzione 0. Il margine sotto 0.8 copre l'errore della stima MinHash; unire di più sposta solo conversazioni in train | — |
| 2026-11-27 | Decontaminazione benchmark | 13-grammi su ogni messaggio contro HellaSwag/PIQA/ARC (stesse revisioni del valutatore) + GSM8K test; GSM8K train solo marcato | Regola standard ed economica; conservativa (qualche falso positivo, 32 conversazioni in tutto). IFEval e prompt set: da aggiungere quando P3 li congela | — |
| 2026-11-27 | Dimensioni dev/test | **2,000 conversazioni ciascuno**; tutto il resto in train | Abbastanza per stime stabili della loss sui token assistente (~1.2M token con loss ciascuno, stima dal campione) senza togliere dati utili al train | — |
| 2026-11-28 | Decontaminazione IFEval + prompt set | Script di P3 `sft/eval_decontam.py` con file di match congelato `sft/eval_sets/decontam_ngrams.json` (SHA256 `bb4132f3…c4dc`); toglie solo da train → `data/sft_decontam/`, dev/test copiati identici | Rimosse 483 conversazioni di train (0.1%). Controllo mio: quasi tutte sono falsi positivi da boilerplate dei vincoli (13-grammi a cavallo tra due template IFEval, es. "…postscript starting with P.S. the…"); contenuto di task vero solo in ~4 (3 dal prompt set). Si accetta così: togliere troppo non crea contaminazione e costa lo 0.1% dei dati | P3 (file), P2 (usa `data/sft_decontam`) |

## Log di lavoro

- **2026-11-26** — Creato il venv; passano `scripts/check_starter.py`,
  `scripts/verify_artifacts.py --checkpoints none` e i 29 unit test.
- **2026-11-26** — Provato il tokenizer (vedi sotto "Fatti verificati").
  Prossimo passo: scrivere i passi 1–3 del chat template e farli rivedere.
- **2026-11-26** — Passo 1 fatto in `sft/chat_template.py`: costanti degli ID
  speciali, `TOKENIZER_PATH` costruito da `__file__` (funziona da qualsiasi
  cartella), `_load_tokenizer()` con `@lru_cache` (caricato una volta sola),
  `validate_nanochat_tokenizer` riusato, controllo dei 5 ID speciali,
  `encode_special_tokens = True` su istanza privata. Verificato: vocab 32768,
  `<|assistant_end|>` nel testo non produce più l'ID 32763.
- **2026-11-27** — Passo 2 fatto: `_encode_text(text)`, unico punto che chiama
  `tok.encode`; non modifica il contenuto (niente strip/lowercase). Verificato
  round-trip esatto e nessun ID speciale su 3 stringhe di prova.
- **2026-11-27** — Passo 3 fatto: `_validate(messages)`. Provata a mano su 2
  casi validi (con e senza system) e 8 non validi (lista vuota, ruolo
  sconosciuto, contenuto vuoto, due user di fila, inizio con assistant,
  system non in testa, system da solo, chiave mancante): tutti rifiutati con
  `ValueError`; l'input non viene modificato. Da trasformare in unit test.
- **2026-11-27** — Scoperto che il tokenizer del corso ha anche
  `<|python_start|>` 32764, `<|python_end|>` 32765, `<|output_start|>` 32766,
  `<|output_end|>` 32767 (eredità di nanochat, per i tool). Non li usiamo, ma
  anche queste stringhe vanno sanitizzate: aggiungerle al test di
  sanitization.
- **2026-11-27** — Passo 4 fatto: `_build(messages)` (logica comune, maschera
  allineata a `ids`) e `render(messages)` (valida + richiede che l'ultimo
  turno sia assistant). Verificato a mano su una conversazione a 2 turni: 29
  token, loss solo su "It is 4." + `<|assistant_end|>` e "6." +
  `<|assistant_end|>`; una conversazione che finisce con user viene rifiutata.
- **2026-11-27** — Passo 5 fatto: `render_prompt(messages)` = `_build` +
  `<|assistant_start|>`; richiede che l'ultimo turno sia user. Verificato a
  mano (con system): il prompt è un prefisso esatto di `render` sia al primo
  sia al secondo turno utente; una conversazione che finisce con assistant
  viene rifiutata. Prossimo: limite di lunghezza (passo 6), poi i test.
- **2026-11-27** — Passo 6 fatto: `fits(ids)` con `MAX_LEN = 2048`. Verificato:
  2048 → `True`, 2049 → `False`; conversazione di 3007 token → `False`.
  Docstring del modulo completata con tutte le convenzioni v0 (API, layout,
  maschera, ruoli, sanitization, lunghezza). I 29 test esistenti passano
  ancora. Prossimo: `tests/test_chat_template.py`.
- **2026-11-27** — Test blocco 1 fatto: `tests/test_chat_template.py`, classe
  `HandCheckedMask` con `test_single_turn` (17 token) e `test_multi_turn`
  (29 token): sequenza attesa (token decodificato, maschera) scritta per
  esteso e confrontata con `render`. Passano. Comando:
  `python -m unittest tests.test_chat_template -v`.
- **2026-11-27** — Test blocco 2 fatto: classe `ShiftAlignment` (3 test sulla
  conversazione multi-turn, con `x = ids[:-1]`, `y = ids[1:]`,
  `mask_y = mask[1:]`): lo shift non perde token con loss (`mask[0]` è `<|bos|>`
  = 0); i target con loss decodificati sono esattamente
  `"It is 4.<|assistant_end|>6.<|assistant_end|>"`; il primo target di ogni
  risposta ha come input `<|assistant_start|>`. 5/5 test passano.
- **2026-11-27** — Test blocco 3 fatto: classe `EndOfTurnAndPrompt` (4 test):
  ogni `<|assistant_end|>` ha loss (2 su 2 turni) e chiude la conversazione;
  `render_prompt` è prefisso esatto di `render` a ogni turno utente, con e
  senza system, finisce con `<|assistant_start|>` e il token successivo in
  `render` ha loss; `render` rifiuta conversazioni che finiscono con user,
  `render_prompt` quelle che finiscono con assistant. 9/9 test passano.
- **2026-11-27** — Test blocco 4 fatto: classe `Sanitization` (2 test: tutte le
  9 stringhe speciali, lette dal tokenizer, scritte in user e assistant
  producono solo i 5 ID strutturali; testo e maschera restano corretti) e
  classe `Validation` (8 conversazioni malformate rifiutate con `subTest`;
  system unito al primo user, input non modificato). **13/13 test passano**,
  suite completa della repo OK.
  Controprova: con `encode_special_tokens = False` il test sugli ID fallisce
  (trova 32759, 32760… dentro il testo), mentre quello sul round-trip passa
  lo stesso, perché il decode di un ID speciale dà la stessa stringa. Quindi
  è il test sugli **ID** a proteggere la sanitization; quello sul testo
  controlla che il contenuto non venga alterato.
- **Template v0 completo.** Mancano: esempi di maschera decodificati per la
  PR, conferma delle convenzioni con P2, commit/PR.
- **2026-11-27** — Script `sft/show_mask.py`: stampa in Markdown le tabelle
  (pos, id, loss, token) per 4 esempi (single turn, multi turn, system,
  sanitization) con conteggio token/token con loss e il `render_prompt`
  corrispondente (verifica del prefisso inclusa). Comando:
  `python -m sft.show_mask > mask_examples.md`, poi incollare nella PR.
- **2026-11-27** — Scelta dataset: confronto dei 4 candidati (licenze,
  revisioni, dimensioni, paper SmolLM2, nanochat) → proposta smol-smoltalk.
  Vedi "Confronto dataset SFT".
- **2026-11-27** — Script `sft/explore_sft_data.py` + esplorazione di un
  campione casuale di 10k conversazioni (seed 1337). Risultati nella sezione
  "Esplorazione campione smol-smoltalk".
- **2026-11-27** — Script `sft/show_examples.py` (3 esempi per sorgente →
  `data/sft_explore/examples.md`). Consiglio di 3 agenti (qualità,
  capacità, integrità) sulle regole automatiche: sintesi nella sezione
  "Consiglio dati"; script copiati in `data/sft_explore/council/`.
- **2026-11-27** — Squadra conferma smol-smoltalk; dev/test = 2,000 ciascuno.
- **2026-11-27** — `sft/prepare_sft_data.py` blocco A (caricamento di
  entrambi gli split originali + filtri di struttura e lunghezza, conteggi
  per regola e sorgente). Primo run sul dataset **intero** (484,570 righe):
  tenute 478,480; scartate 6,090 = `too_long` 5,822 (longalign 3,734,
  summarize-5k 1,491, summarize-20k 313) + `ends_with_user` 268 (tutte
  everyday-conversations). Tempo ~7 min, picco RAM 1.9 GB (Mac 8 GB).
- **2026-11-27** — Discussione col prof: possibile variante "solo
  conversazione generica" (senza codice/matematica). Decisione: run
  principale invariato; eventuale variante come split separato con il suo
  manifest, prodotta dallo stesso script tramite `EXCLUDED_SOURCES` (v1 =
  senza `self-oss-instruct`; togliere codice/matematica dentro magpie solo
  con un rilevatore validato a mano). "Solo matematica" sconsigliato (dataset
  diverso, valutazione di P3 diversa, rischio alto a 146M). Quale ablation
  fare: **da decidere in squadra**.
- **2026-11-27** — Blocco B: regole di qualità F1 (solo summarize-20k), F2,
  F4 riportate dallo script del consiglio; `EXCLUDED_SOURCES` (vuoto);
  `RULE_ORDER` documentato; scansione parallela con `ds.map` (8 processi) e
  cache di `datasets`. Run sul dataset intero: tenute **476,169**, scartate
  8,401 = ends_with_user 268, too_long 5,822 (identici al blocco A →
  parallelo = sequenziale), **F1 1,538** (tutte summarize-20k), **F2 734**
  (openhermes 655), **F4 39** (summarize-5k 36). Tempo 162 s, poi 14 s con
  cache. Numeri coerenti con le stime del campione.
- **2026-11-27** — Blocco C1, deduplica esatta. Chiave = SHA1 del lato
  prompt normalizzato (**system + turni user**, con i ruoli; NFKC, minuscolo,
  solo parole `[^\W_]+`). Il system è incluso apposta: in smollm-rewrite lo
  stesso testo user con system diversi è un compito diverso. Si tiene la
  prima occorrenza (train originale, poi test, per riga). Risultato:
  **3,166 rimosse** (smol-contraints 2,833, openhermes 213, magpie 115); 239
  erano copie a cavallo dello split originale. Tenute **473,003**. Controllo
  a occhio di 3 gruppi a caso: prompt identico, risposte diverse (più
  campioni dello stesso prompt); il gruppo più grande ha 146 copie.
- **2026-11-27** — Blocco C2, near-duplicate. MinHash su shingle di 5 parole
  del **solo lato user** (normalizzato, mai a cavallo tra messaggi; messaggi
  con < 5 parole = un solo shingle), hash CRC32, 128 permutazioni
  `h(x) = (a·x + b) mod 4294967291` con a, b dal seed 1337; LSH a 16 bande × 8
  righe; i membri di un bucket vengono confrontati col primo membro e uniti
  (union-find) se la somiglianza stimata è ≥ 0.8. **Nessuna rimozione**: i
  cluster servono per lo split. Verifica su una coppia di frasi: Jaccard vero
  0.933, stima 0.945.
  Risultato: **3,366 cluster** con più di una conversazione, **9,262
  conversazioni** coinvolte; il più grande ha **316** conversazioni.
  Sorgenti: smollm-rewrite 3,277 (stesso testo user, system diversi: la
  dedup esatta li tiene, il cluster li tiene nello stesso split — come
  voluto), smol-contraints 2,740, magpie 1,430, openhermes 994,
  summarize-20k 621. Il cluster da 316 = magpie con indovinelli classici
  ricombinati (palla e mazza da $1.10, lumaca nel pozzo).
  Prestazioni: errore iniziale (le firme tornano dalla cache come int64, la
  vista in byte presumeva uint32 → corretto con `astype` + dimensione
  calcolata + `assert`); lentezza dovuta alla lettura riga per riga delle
  colonne di `datasets` (oggetto `Column`, ~0.6 ms a riga) → corretto
  leggendo ogni colonna una volta con `[:]`. Run completo con cache: da 541 s
  a **8 s**; picco RAM ~2.7 GB.
  **Rischio per lo split:** un cluster grande finito in dev o test ne
  occuperebbe una parte enorme (316 su 2,000) → da gestire nel blocco D.
- **2026-11-27** — Blocco D, split per cluster (`assign_splits`): cluster
  ordinati e mescolati con `random.Random(1337)`; si riempiono dev e poi test
  fino a esattamente 2,000 usando solo cluster ≤ 3; il resto va in train.
  `assert` che dev/test siano esatti e che nessun cluster stia in due split.
  Risultato (due run identici, ~10 s con cache):

  | split | conversazioni | token di input | token con loss | magpie / oss / openhermes |
  |---|---:|---:|---:|---|
  | train | 469,003 | 365,842,451 | 299,023,766 | 60.2% / 10.7% / 10.3% |
  | dev | 2,000 | 1,568,543 | 1,286,987 | 61.5% / 11.3% / 10.8% |
  | test | 2,000 | 1,551,741 | 1,272,163 | 61.0% / 11.2% / 10.3% |

  Le proporzioni delle sorgenti in dev/test seguono quelle del train.
  Questi conteggi sono **prima** della decontaminazione (blocco E), che
  deve essere inserita **prima** dello split, così dev e test restano da
  2,000.
- **2026-11-27** — Blocco E, decontaminazione dai benchmark (dentro
  `check_rules`, quindi prima di dedup e split). Stessi dataset/revisioni/split
  di `scripts/evaluate.py`: HellaSwag validation, PIQA validation, ARC-Easy e
  ARC-Challenge test; in più GSM8K `openai/gsm8k@740312ad` (test = scartare,
  train = solo marcare). Per ogni item: domanda/contesto + **tutte** le
  risposte candidate; 13-grammi normalizzati, hash blake2b a 64 bit (un hash
  a 32 bit darebbe troppi falsi allarmi con ~2M n-grammi). Una conversazione
  è scartata se **un qualsiasi messaggio** (ogni ruolo) condivide almeno un
  13-gramma. Verifica: una domanda ARC incollata in un messaggio user viene
  trovata, un testo estraneo no.
  Risultato: HellaSwag 5, PIQA 0, ARC-Easy 22, ARC-Challenge 2, GSM8K test 3
  (totale 32; coerente col consiglio); GSM8K train marcate 2,495 (2,471 in
  train). Tenute **472,971**: train 468,971 / dev 2,000 / test 2,000.
  Controllo a occhio: veri casi (domanda ARC usata come prompt user, problema
  GSM8K test "Bella bought stamps"), ma anche frasi generiche che coincidono
  per caso (enunciato della prima legge di Newton, "if you don't have an
  account you'll need to create one" da WikiHow) → il 13-gramma è
  **conservativo**: toglie anche qualche falso positivo, costo trascurabile
  (32 conversazioni).
  Due problemi trovati e risolti:
  1. *Crash dei processi paralleli*: su macOS i worker di `ds.map` nascono per
     fork e chiamare `load_dataset` dentro un worker lo fa morire senza
     messaggio. Verificato con un esperimento (caricamento nei worker → crash;
     caricamento nel processo principale prima del map → OK). Soluzione: i
     benchmark si caricano nel processo principale, i worker li ereditano.
  2. *Cache vecchia*: importando il modulo da un altro script, `datasets`
     riconosceva le funzioni solo dal nome e restituiva risultati di un run
     precedente (0 contaminazioni invece di 32). Soluzione: `cached_map` con
     impronta = SHA256 di `prepare_sft_data.py` + `chat_template.py` +
     `tokenizer.json` → qualsiasi modifica al codice invalida la cache.
     Costo: ogni modifica fa ricalcolare tutto una volta (~5 min).
- **2026-11-27** — Blocco F: scrittura (`write_jsonl`, seconda passata
  sequenziale, file `.tmp` rinominati solo a fine scrittura), statistiche
  (`split_stats`), ricontrollo dei file scritti (`verify_outputs`: schema,
  conteggi, id unici e disgiunti, nessun duplicato esatto di prompt tra
  split, re-render di tutto dev/test + 0.5% del train) e
  `data/sft/manifest.json` (fonte, revisione, licenza, hash di tokenizer e
  codice, commit git, regole e scarti per sorgente, parametri di dedup,
  benchmark e revisioni, split, statistiche, SHA256 dei file).
  **Riproducibilità verificata**: due run → file identici (SHA256 uguali).
  Tempo: ~5 min la prima volta, ~1 min con cache; picco RAM ~2 GB.
- **2026-11-27** — Verifica completa (bug dei quasi-duplicati trovato e
  corretto, 11 test nuovi), commit `7f5a307` su `main`, manifest rigenerato,
  niente PR (riepilogo da pubblicare come commento sull'issue), messaggio di
  consegna mandato a P2 e P3. Dettagli nella sezione "Risultato finale dei
  dati SFT".

- **2026-11-28** — `git pull` (lavoro di P3: valutazione, IFEval, prompt set,
  `sft/eval_decontam.py`). I miei file non sono cambiati; 71/71 test passano.
  Lanciato `python -m sft.eval_decontam --src data/sft --out data/sft_decontam`
  (6,5 min su CPU). Risultati nella sezione "Decontaminazione IFEval e prompt set".

- **2026-12-08** — Recap dopo il lavoro di P2 e P3 (`git pull`, `main` = `ac4a65e`).
  I miei 24 test passano ancora.
  - *P2 (finito):* 3 arm × 3 seed (1337/1338/1339), LR 0.3×, 1 epoca, più un
    controllo a LR 0.1×. Control e A su `data/sft_decontam`; B su
    `data/sft_decontam_no_smol-contraints`, costruito da P2 con
    `sft/make_train_variant.py` e con un suo manifest (hash del padre, regola,
    conteggi, SHA256). Convenzioni confermate: `x = ids[:-1]`, `y = ids[1:]`,
    loss dove `mask[1:] == 1`, una conversazione per riga, padding a destra,
    niente packing.
  - *P3 (quasi finito):* il risultato chiave è legato ai dati. B (senza
    `smol-contraints`) crolla su IFEval prompt strict: 9.7% contro 19.4% del
    control (McNemar p ≈ 1e-9 su ogni seed). Tra A e control non c'è una
    differenza netta su IFEval. Il base "passa" IFEval soprattutto ricopiando
    il prompt. Dopo la SFT peggiorano i benchmark e la CE congelata (2.80 → 3.45).
  - *Issue P1, spuntate oggi:* decontaminazione IFEval + prompt set (solo train;
    5 match lasciati in dev/test, falsi positivi di boilerplate, scelta
    voluta), variante per l'ablation (fatta da P2) e "no evaluation prompt or
    benchmark example in the training data" (con il limite dei 13-grammi:
    non vedono le parafrasi).
  - *Da fare:* (1) votare le 300 risposte del set cieco (`sheet_P1.csv`,
    `docs/P3_blind_scoring.md`); (2) failure case con P3, dopo la valutazione
    cieca, con le cause legate ai dati; (3) sezione *Data and template* del
    report.
- **2026-12-08** — Bozza `docs/REPORT_P1_data.md` (in inglese, stile P2/P3),
  sezioni 1–9 + References scritte; manca solo la parte dei failure case con P3 (sez. 7).
  - Verificato sul paper di SmolLM2 (HTML v1 + Tabella 10 controllata da me sul
    PDF): IFEval UltraChat 27.26 contro SmolTalk 46.67 (base 1.7B, 1 epoca).
  - Nuovi script in repo (prima erano fuori da git):
    `sft/check_sft_data.py` (controllo indipendente, porting di
    `data/sft_explore/independent_check.py` con `--data-dir`),
    `sft/data_stats.py` (statistiche per split), `sft/instruction_patterns.py`
    (conteggi delle istruzioni IFEval nel train). Controllati: riproducono il
    manifest su dev/test e i numeri del ledger di P2.
  - Controllo indipendente su `data/sft_decontam`: Jaccard esatto ≥ 0.8 = 0
    (max 0.774), ≥ 0.5 = 197, nessun lato user uguale tra split, 0 benchmark,
    0 errori di struttura su 9,056 righe, SHA256 = manifest.
  - Risultato nuovo: senza `smol-contraints` il train ha 20 richieste di titolo
    `<<…>>` (su 6,261), 124 di placeholder (su 8,206), 2 di "My answer is
    yes/no" (su 69); "repeat the request" ha al massimo 13 casi in tutto il
    train. B toglie il 7.0% delle conversazioni ma solo l'1.5% dei token con loss.
- **2026-12-08** — Valutazione cieca del set preregistrato fatta (`sheet_P1.csv`,
  300 risposte, voti A/B/C/D secondo `sft/eval_sets/RUBRIC.md`), con
  `sft/blind_scorer.html` in Firefox (salvataggio con "Download CSV").
  Senza aprire `key.json` né gli output del prompt set e senza discutere le
  risposte con P2/P3. Controllo del file finale (solo celle dei voti, senza
  leggere risposte o voti): 300 righe, 0 celle vuote, 0 valori non validi.
  Copia tenuta in `runs/eval/blind/sheet_P1.csv` (fuori da git). Foglio mandato
  a P3 su WhatsApp, su sua richiesta.
  - *Prossimi passi:* P3 lancia `sft/score_blind.py` sui tre fogli; se escono
    disaccordi di 2 punti (`to_discuss.csv`) si discutono solo per id. Poi si
    scelgono i failure case con P3 e si completa la sezione 7 di
    `docs/REPORT_P1_data.md`.
- **2026-12-12** — Domande di P3 sui dati per i failure case (shortlist di 7 casi).
  Nuovi pattern in `sft/instruction_patterns.py`, conteggi su `data/sft_decontam/train.jsonl`:
  - "as an AI" in 668 conversazioni, 597 da `smol-summarize-5k` (17.5% della sorgente);
    risposte che **iniziano** con "I'm sorry for any confusion/inconvenience, but as an AI":
    276 conversazioni (320 turni), **tutte** `smol-summarize-5k`, tutte con system
    message (persona tipo "virtual assistant for email management"); "no real-time
    access" 256 (194 summarize-5k). Spiega il template di multi-06.
  - "Are you sure / check again" in un turno user successivo: solo 19 conversazioni.
  - Correzioni di premesse false: nessun insieme riconoscibile con regex; le 1,428
    occorrenze di "misconception / not true" sono quasi tutte lessico di logica e
    matematica (campione di 8 letto a mano). Risposta approssimativa, non un conteggio.
- **2026-12-12** — Failure case scelti con P3 (sua sezione 5): 1 template, 2 titolo
  (dati solo in smol-contraints), 3 repeat_prompt (dati assenti), 4 template di rifiuto
  da smol-summarize-5k, 5 loop (decoding); note brevi su `[Your Name]` e premesse false.
  Sezione 7 di `docs/REPORT_P1_data.md` completata con la tabella dei failure case.
  Verificati i system message delle 276 conversazioni del template di rifiuto: tutti
  presentano l'assistente come un'AI, di solito con un compito preciso (assistenza
  tecnica, voli, caffè). La frase "virtual assistant for email management" che avevo
  mandato a P3 veniva da una *risposta*, non da un system message: corretta.
  Correzioni proposte a P3 per la sua sezione 5: conversazioni e non "replies";
  descrizione dei system message; "13 match" invece di "at most 13" (i conteggi
  sono lower bound); "we did not look for" invece di "we found no data source".
- **2026-12-12** — Hash di treatment B ricevuti da P2 (controllati sul cluster, job
  1072714): `train.jsonl` `0d73237b…6e0f`, `manifest.json` `5518fba6…b21f`. Conteggi
  di P2 = i miei (435,849 conversazioni, 358,241,197 token di input, 294,562,082 con
  loss). Aggiunti alla sezione 9 del report: nessun punto aperto rimasto per P1.
- **2026-12-15** — Revisione delle parti P1 del report finale (`report/` sul branch
  `origin/p2/final-report`, commit `d2d09d3`): template, dati, arm B, failure case,
  bibliografia. Numeri corretti (484,570; 2.4%; 32; 483; 468,488; 365.2M / 299.0M;
  7.0% / 1.5%; 6,241 su 6,261; 276; 19; 82%). Correzioni proposte: i 32 scarti per
  benchmark sono già dentro il 2.4% e 3 sono GSM8K test (non retention); "7 dev/test
  conversations with a near-duplicate in train"; "19 with a later 'are you sure' /
  'check again'" invece di "19 challenge an answer" (conteggio regex).

### Decontaminazione IFEval e prompt set (2026-11-28)

File di match: `sft/eval_sets/decontam_ngrams.json`, SHA256
`bb4132f3dda608edc51b83f2dc15179b1820079b5cb3ba24a82fb53bd250c4dc` (verificato):
509 prompt IFEval + 60 del prompt set, 12,698 13-grammi, 54 testi corti.

| | valore |
|---|---:|
| train tenute | 468,488 |
| train rimosse | **483** |
| di cui `smol-contraints` | 480 |
| di cui `smol-magpie-ultra-short` | 2 |
| di cui `everyday-conversations` | 1 |
| match in dev (non rimossi) | 4 (tutti `smol-contraints`) |
| match in test (non rimossi) | 1 (`smol-contraints`) |

| file in `data/sft_decontam/` | sha256 |
|---|---|
| `train.jsonl` | `ed5e4b27b224695f6548fa55147f23a30d73ad57c11f2d0a624a5e8774aa241e` |
| `dev.jsonl` | `1e9cd359133fc7fd2417754187cb3f0870dd66937e42e1face7eb0395366e811` (= `data/sft`) |
| `test.jsonl` | `ac6c4ef12a7101c3963471cae325cdb3fbfc6ea85ef601a8d3913c8e4aff8ecb` (= `data/sft`) |
| `manifest.json` | `3a582ba8cb7c79e8e7410968144489d8263ce3f2217cec7de31b2132c8a1a3a2` |

**Cosa ho controllato a mano.** I 483 match toccano 27 elementi (485 hit IFEval, 3 prompt set);
5 prompt IFEval (1219, 2887, 2372, 2683, 2908) ne spiegano 375. I 13-grammi che scattano
sono frasi di vincolo, non il task: es. `of your response please explicitly add a postscript
starting with p s the`, cioè la **giuntura tra due template** (P3 esclude ogni template da
solo, non le coppie consecutive) o template riformulati. Se tratto come boilerplate i
13-grammi presenti in ≥ 2 conversazioni rimosse, ne restano 12, e anche queste sono quasi
tutte frasi di vincolo. Contenuto di task vero: 3 match sul prompt set (es. `write a python
function that returns the sum of a list of numbers`) e forse 1 su IFEval 2801.

**Conclusione.** Va bene così: togliere troppo non può contaminare, e costa lo 0.1% di train.
Però nel report **non** va scritto "483 conversazioni contaminate" ma "483 rimosse in modo
conservativo, quasi tutte per boilerplate dei vincoli". Stessa cosa per i 5 match in dev/test.

### Risultato finale dei dati SFT (2026-11-27)

Comando: `python -m sft.prepare_sft_data` → `data/sft/` (fuori da git).
id = `<sorgente>:orig_<split originale>:<riga>`.

| split | conversazioni | messaggi | turni assistente | con system | token di input (no padding) | token assistente con loss | lunghezza p50 / p90 / p99 / max |
|---|---:|---:|---:|---:|---:|---:|---|
| train | 468,971 | 2,169,162 | 1,049,786 | 69,590 | 365,839,560 | 299,032,421 | 854 / 1,310 / 1,481 / 2,048 |
| dev | 2,000 | 9,210 | 4,454 | 302 | 1,537,054 | 1,254,252 | 825 / 1,309 / 1,509 / 1,914 |
| test | 2,000 | 9,245 | 4,470 | 305 | 1,554,986 | 1,269,667 | 845 / 1,306 / 1,518 / 1,763 |

(Valori **dopo** la correzione dei cluster del 2026-11-27, vedi "Verifica
completa" sotto.) Token di input = somma di `len(ids)` incluso `<|bos|>`,
prima dello shift (il trainer vede `len(ids) - 1` input per conversazione).

SHA256 (prime 16 cifre; complete nel manifest): train `e71286d632a1b1e1`,
dev `1e9cd359133fc7fd`, test `ac6c4ef12a7101c3`,
`gsm8k_train_overlap_ids.txt` `0967b0be7710bba4`. Train ~1.8 GB.
Near-duplicate: 3,547 cluster con più di una conversazione, 13,149
conversazioni coinvolte, il più grande 1,886 (template smol-contraints uniti
per transitività; finiscono tutti in train).

Scarti totali: 11,599 su 484,570 (2.4%): lunghezza 5,822, duplicati esatti
3,166, F1 1,538, F2 734, ends_with_user 268, F4 39, benchmark 32.

### Verifica completa prima della consegna (2026-11-27)

Rilettura di tutto `prepare_sft_data.py` + **controllo indipendente** dei
file scritti (`data/sft_explore/independent_check.py`, metodo diverso dallo
script: somiglianza di Jaccard **esatta** tra ogni conversazione di dev/test e
tutto il train tramite indice invertito; duplicati del solo lato user;
13-grammi ricalcolati sui file; token speciali, lunghezze, ultimo ruolo;
SHA256).

Primo giro — **2 problemi reali trovati**:
1. 7 conversazioni di dev/test con Jaccard esatto ≥ 0.8 verso il train
   (quasi-duplicati sfuggiti, es. indovinello "bat and ball").
2. Causa: nel bucket LSH si confrontava ogni membro solo con il primo, quindi
   coppie simili tra loro ma non al primo non venivano unite.

Correzioni (una sola rigenerazione):
- confronto di **tutte le coppie** in ogni bucket (bucket piccoli: in tutto
  ~3.7M coppie) e unione con somiglianza **stimata ≥ 0.75**
  (`MERGE_ESTIMATE`), margine per l'errore della stima (~±0.035 con 128
  permutazioni); la definizione di quasi-duplicato resta 0.8;
- variante con `EXCLUDED_SOURCES` → cartella separata
  `data/sft_without_<...>` (prima avrebbe sovrascritto i dati principali);
- manifest: `stats_definitions` (cosa conta ogni numero di token) e limite
  dei 13-grammi (testi < 13 parole non confrontabili da soli);
- MinHash non va in crash su messaggi senza testo; SHA256 letto a blocchi;
- `gsm8k_train_overlap_ids.txt`: id delle 2,495 conversazioni marcate;
- logica dei cluster separata in `cluster_signatures(S)` per poterla testare;
- nuovo `tests/test_prepare_sft_data.py` (11 test su CPU, senza download):
  normalizzazione, chiave dei duplicati con/senza system, F1/F2/F4, ordine
  delle regole, 13-grammi in ogni ruolo, MinHash, cluster, split.

Secondo giro — risultati:
- dev/test vs train, Jaccard esatto ≥ 0.8: **0** (max 0.774); ≥ 0.5: 197,
  quasi tutti smol-contraints che condividono le frasi-formula dei vincoli
  (contenuto diverso; sotto la soglia definita, ma da citare nel report);
- lato user identico tra train e dev/test: **0**; tra dev e test: **0**
  (19 coppie identiche stanno **dentro** lo stesso split, es. stesso testo
  con system diversi in smollm-rewrite: ammesso per scelta);
- 13-grammi dei benchmark nei file scritti: **0**;
- 9,053 conversazioni ricontrollate: 0 troppo lunghe, 0 che finiscono con
  user, numero di token speciali sempre corretto, `source` corretto;
- SHA256 dei 4 file = manifest; due run → file identici;
- tutti i test della repo passano (chat template 13, dati 11, esistenti 29).

**Consegna (2026-11-27):** lavoro committato direttamente su `main`
(commit `7f5a307`, già su `origin/main`); manifest rigenerato dopo il commit
→ registra `7f5a307` senza modifiche pendenti, file di dati identici.
Decisione: **nessuna PR**. Il riepilogo per la squadra
(`data/sft_explore/PR_BODY.md`: tabelle di maschera decodificate,
statistiche, regole e conteggi, verifiche, punti aperti) va pubblicato come
**commento sull'issue**, perché la Definition of done chiede gli esempi di
maschera e il report dedup/decontaminazione. Per il lavoro futuro (es.
decontaminazione IFEval): branch → PR → merge.

**Messaggio di consegna a P2 e P3 (2026-11-27):**

> Ciao! La mia parte (P1) è pronta, potete iniziare.
>
> **Cosa ho fatto:** il chat template condiviso e i dati SFT. Il dataset è
> smol-smoltalk, filtrato (lunghezza, lingua, risposte troncate o rotte),
> deduplicato, decontaminato da HellaSwag, PIQA e ARC, e diviso in
> train/dev/test senza quasi-duplicati tra gli split. È tutto su `main`, con
> 24 test che passano.
>
> **Dati:** train 468.971 conversazioni, dev 2.000, test 2.000. Il train ha
> circa 366M token di input, di cui circa 299M con loss. I file non sono su
> git. Per generarli (circa 5 minuti): `python -m sft.prepare_sft_data`.
> Escono in `data/sft/`: `train.jsonl`, `dev.jsonl`, `test.jsonl` e
> `manifest.json`. Controllate che gli SHA256 coincidano con quelli del
> manifest; se preferite vi passo direttamente i file.
>
> **Come si usa il template:** `ids, loss_mask = render(messages)` per il
> training; `prompt = render_prompt(messages)` per la generazione (finisce
> con `<|assistant_start|>`).
>
> **P2:**
> - La maschera è lunga come `ids`. Con `x = ids[:-1]` e `y = ids[1:]`, per
>   `y` usa `mask[1:]`.
> - Le conversazioni sono tutte ≤ 2048 token. Dimmi se nel trainer tagli
>   `ids[:-1]` o `ids` intero.
> - Le posizioni di padding devono avere maschera 0.
> - Packing o padding? Cambia molto il costo di un'epoca: circa 365M
>   posizioni con il packing, circa 929M con il padding a 2048.
>
> **P3:**
> - Per generare usa `render_prompt` e fermati su `<|assistant_end|>`
>   (id 32763).
> - **Mi servono il sottoinsieme di IFEval e il prompt set, appena li
>   congelate:** devo toglierli dal train.
> - Da decidere insieme: il dataset contiene `smol-contraints` (7.5%),
>   costruito apposta in stile IFEval. La mia proposta è tenerlo e fare
>   un'ablation senza.
>
> I dettagli (regole, conteggi, verifiche) sono in `docs/RICK.md` e nel
> commento sull'issue. Ditemi se qualcosa non torna!

**In attesa di risposta** (stato al 2026-12-08):
- ~~**P2:** conferma di `mask[1:]`; taglio `ids[:-1]` o `ids`; packing o padding.~~
  Risolto: `x = ids[:-1]`, `y = ids[1:]`, `mask[1:]`; padding a destra, niente packing
  (`docs/REPORT_P2_training.md`, sezione 1).
- ~~**P3:** subset IFEval e prompt set congelati; decisione su `smol-contraints`.~~
  Risolto: set congelati il 2026-11-28; `smol-contraints` tenuto nel control e tolto
  nell'ablation (treatment B).
- ~~**P2:** trattamento B da costruire da `data/sft_decontam`.~~ Fatto:
  `data/sft_decontam_no_smol-contraints` (`docs/SFT_LEDGER.md`).
- **P3:** ~1 h insieme per scegliere i failure case (voce *After integration*
  dell'issue). **Ancora aperto**: da fare dopo la valutazione cieca.

**(Superato)** Da fare prima di consegnare: committare lo script e rilanciarlo (il
manifest registra il commit git e, al momento, una modifica non committata
in `sft/prepare_sft_data.py`; con la cache il rilancio dura ~1 min e i file
restano identici). Disco: 12 GB liberi (95%).

---

## Fonti

Lette il 2026-11-27. Non sono esperimenti che confrontano "unire" contro
"rifiutare" il system: sono le **convenzioni** adottate da implementazioni di
riferimento. Nessun paper trovato su questo confronto né sul filtro delle
risposte vuote.

- **F1 — nanochat** (A. Karpathy), `nanochat/tokenizer.py`, commit
  [`92d63d4e8bb4df75c3b71618f31ddde2378b2bcd`](https://github.com/karpathy/nanochat/blob/92d63d4e8bb4df75c3b71618f31ddde2378b2bcd/nanochat/tokenizer.py),
  funzione `render_conversation`. È il progetto da cui viene il tokenizer del
  corso (vedi commento in `tokenizer_utils.py`) e usa gli stessi token
  speciali. Cosa fa: unisce il system al primo user con `"\n\n"`; impone
  l'alternanza user/assistant; maschera della stessa lunghezza di `ids` con 1
  su contenuto assistente e `<|assistant_end|>`, 0 su `<|assistant_start|>`;
  codifica il testo con `encode_ordinary` (stringhe speciali come testo
  normale). **Differenza nostra:** nanochat *tronca* a 2048 token, noi
  *scartiamo* le conversazioni troppo lunghe (preferenza dell'issue).
- **F2 — Gemma prompt formatting**, documentazione ufficiale Google
  ([gemma.ai/get-started/prompt-formatting](https://gemma.ai/get-started/prompt-formatting/#gemma-1-3),
  redirect da ai.google.dev). Per Gemma 1–3: "the `system` role or a system
  turn is not supported"; "provide system-level instructions directly within
  the initial user prompt". Nota: **Gemma 4 ha introdotto un token system
  dedicato**; la tendenza recente è un ruolo separato quando il tokenizer ha
  il token, che noi non abbiamo.
- **F3 — Llama 2 prompt format**, model card ufficiale Meta
  ([dev.meta.ai/.../meta-llama-2](https://dev.meta.ai/llama/docs/model-cards-and-prompt-formats/meta-llama-2/)).
  Il template mette il blocco `<<SYS>>…<</SYS>>` dentro il primo `[INST]`,
  prima del primo messaggio utente, e non lo ripete nei turni successivi.
  (Paper: Touvron et al., 2023, *Llama 2: Open Foundation and Fine-Tuned Chat
  Models*, arXiv:2307.09288 — non letto direttamente, citato solo come
  riferimento del modello.)
- **F4 — SmolLM2 paper**: Ben Allal et al., 2025, *SmolLM2: When Smol Goes
  Big — Data-Centric Training of a Small Language Model*,
  [arXiv:2502.02737v1](https://arxiv.org/abs/2502.02737) (§5–§6 letti; tabella
  10 in appendice F solo tramite riassunto, numeri da verificare sul PDF).
  §6: per 135M/360M "a filtered version of SmolTalk … removing complex
  instruction-following tasks (e.g., function calling) and hard examples …
  to better align with the models' capacity" = smol-smoltalk. §5.1.2:
  Smol-Constraint = istruzioni "similar to the ones found in IFEval",
  decontaminate contro IFEval con overlap di 10-grammi. Ablation SFT
  (SmolTalk vs UltraChat, OpenHermes2.5, MagPie) fatta sul modello **1.7B**,
  non sui piccoli; Tulu e OASST non confrontati. Nessun IFEval riportato per
  i modelli 135M/360M; iperparametri SFT dei modelli piccoli non nel paper.
- **F5 — nanochat SFT**, stesso commit di F1: `scripts/chat_sft.py` usa
  `SmolTalk(split="train")` (460K righe, da `tasks/smoltalk.py`:
  `HuggingFaceTB/smol-smoltalk`, "more appropriate for smaller models") + MMLU
  auxiliary_train ×3 + GSM8K ×4; validazione su smol-smoltalk test (24K).
- **F6 — Dataset card e metadati HF** (lette il 2026-11-27 alle revisioni
  indicate nel confronto dataset): licenze, lingue, dimensioni, composizione.

---

## 1. Il quadro generale

Il modello base (`baselines/50b/final_l3_mix.pt`, 146M parametri, 50B token di
pretraining) sa solo **continuare testo**. La **SFT** (Supervised Fine-Tuning)
gli insegna a comportarsi da assistente, mostrandogli migliaia di conversazioni
"domanda → risposta buona".

Divisione del lavoro:
- **P1 (io):** dati SFT (train/dev/test) e chat template;
- **P2:** codice di training;
- **P3:** valutazione (IFEval, prompt set, benchmark).

Tutto il mio lavoro gira su **CPU**: nessuna GPU necessaria.

### Contratti fissati al kickoff (non cambiarli senza avvisare tutti)

Formato dati — un JSONL per split, una conversazione per riga:

```json
{"id": "src-000123", "source": "<dataset>@<revision>", "messages": [{"role": "user", "content": "..."}, {"role": "assistant", "content": "..."}]}
```

Modulo `sft/chat_template.py`:
- `render(messages) -> (ids, loss_mask)` — conversazione completa per il training;
- `render_prompt(messages) -> ids` — prompt di generazione, finisce con `<|assistant_start|>`.

Token speciali già nel tokenizer congelato (che **non** si modifica):
`<|bos|>` 32759, `<|user_start|>` 32760, `<|user_end|>` 32761,
`<|assistant_start|>` 32762, `<|assistant_end|>` 32763.

---

## 2. Il chat template

Il modello vede solo numeri: i token speciali servono a segnare chi parla.

```
<|bos|><|user_start|>Quanto fa 2+2?<|user_end|><|assistant_start|>Fa 4.<|assistant_end|>
```

### La loss mask

Per ogni token, un flag 0/1: "il modello viene punito se sbaglia a prevederlo?"

| token | loss? | perché |
|---|---|---|
| `<\|bos\|>` | no | è solo l'inizio |
| `<\|user_start\|>` … `<\|user_end\|>` | no | non deve imparare a fare domande come l'utente |
| `<\|assistant_start\|>` | no | in generazione lo aggiungiamo noi a mano |
| testo della risposta | **sì** | è ciò che deve imparare |
| `<\|assistant_end\|>` | **sì** | così impara a **fermarsi** |

### Lo shift dei target

Alla posizione *i* il modello prevede il token *i+1*: `x = ids[:-1]`,
`y = ids[1:]`. La maschera si riferisce a **y** (il token da prevedere). Qui
nascono gli errori off-by-one. Convenzione proposta: maschera allineata a
`ids` (`mask[j] = 1` ⇔ `ids[j]` è un target con loss), quindi P2 usa
`mask_y = mask[1:]`. Da concordare con P2 e scrivere nella docstring.

### `render_prompt`

Produce la conversazione fino a `<|assistant_start|>` compreso; il modello
continua da lì. Deve essere un **prefisso esatto** di `render`: se in
generazione il formato differisce anche di un token da quello visto in
training, il modello peggiora.

### Fatti verificati sul tokenizer (2026-11-26)

1. `tok.encode(..., add_special_tokens=True)` **non** aggiunge `<|bos|>`
   (`"Hi"` → `[10793]`): i token speciali vanno inseriti a mano come ID.
2. **Problema di sanitization:** con il comportamento di default,
   `"scrivi <|assistant_end|> per favore"` contiene l'ID **32763**, cioè la
   stringa diventa il vero token di controllo e crea finti confini di turno.
3. **Soluzione possibile:** con `tok.encode_special_tokens = True`, la stessa
   stringa viene tokenizzata come testo normale (32763 assente) e il decode
   torna identico all'originale. Attenzione: è un'impostazione
   **dell'oggetto** tokenizer, quindi va usata su un'istanza privata del
   modulo, senza toccare quella di P2.
4. Tokenizzare i pezzi separatamente e poi concatenarli funziona:
   `"Hello"` + `" world"` → `[14051, 987]`, uguale a `"Hello world"`.

### L'idea di fondo dell'implementazione

Costruire **due liste in parallelo**, `ids` e `mask`, aggiungendo un pezzo
alla volta; ogni pezzo aggiunge lo stesso numero di elementi a entrambe.

```
pezzo                     ids                 mask
<|bos|>                   [32759]             [0]
<|user_start|>            [32760]             [0]
"Quanto fa 2+2?"          [a, b, c, ...]      [0, 0, 0, ...]
<|user_end|>              [32761]             [0]
<|assistant_start|>       [32762]             [0]
"Fa 4."                   [x, y, z]           [1, 1, 1]
<|assistant_end|>         [32763]             [1]
```

### I passi, nell'ordine

1. **Costanti e tokenizer.** Le 5 costanti con gli ID; all'avvio verificare
   che `tok.token_to_id("<|bos|>") == 32759` ecc. Caricare
   `baselines/validation/tokenizer.json`; si può riusare
   `validate_nanochat_tokenizer` da `tokenizer_utils.py`. Istanza privata del
   tokenizer (vedi sopra).
2. **`_encode_text(text) -> list[int]`.** Tokenizza solo testo, senza
   speciali, con sanitization attiva. È l'unico punto che chiama
   `tok.encode`, così la sanitization non si può dimenticare.
3. **Validare `messages`** prima di tokenizzare, con errori chiari:
   - `role` ∈ {`user`, `assistant`, `system`};
   - `system`: applicare la scelta fatta (unire al primo `user` o errore);
   - turni alternati `user → assistant → user → …`, si comincia con `user`;
   - `content` stringa non vuota.

   In una funzione separata, usata da `render` e da `render_prompt`.
4. **`render(messages)`.** Deve finire con `assistant`. Ciclo:
   ```
   ids, mask = [BOS], [0]
   per ogni messaggio:
       se user:      aggiungi USER_START, testo, USER_END        mask 0
       se assistant: aggiungi ASSISTANT_START                    mask 0
                     aggiungi testo, ASSISTANT_END               mask 1
   ```
   Decisione da prendere: nel multi-turn, loss su **tutti** i turni
   assistente (comune) o solo sull'ultimo.
5. **`render_prompt(messages)`.** Deve finire con `user`. Costruisce la
   conversazione come `render` (turni assistente precedenti completi di
   `<|assistant_end|>`), poi aggiunge `ASSISTANT_START`. Nessuna maschera.
   **Non duplicare la logica:** una funzione interna comune (`_build`) usata
   da entrambe, così il prefisso resta garantito.
6. **Lunghezza massima.** `render` non scarta: tokenizza e basta. Lo scarto
   lo fa lo script dati, che conta gli esempi eliminati. Nel modulo: una
   costante `MAX_LEN` e un helper tipo `fits(ids)`. Da chiarire con P2: con
   lo shift, 2049 `ids` danno 2048 input e 2048 target, quindi il limite è
   `<= 2048` o `<= 2049`?

### Scheletro

```python
"""Chat template SFT (owner: P1).

Convenzione:
  <|bos|> <|user_start|> U <|user_end|> <|assistant_start|> A <|assistant_end|> ...
Loss mask: allineata a ids; mask[j]=1 se ids[j] è un target con loss. ...
Ruolo system: ...
Multi-turn: ...
Sanitization: ...
Lunghezza: ...
"""

BOS_ID = 32759
# ... altre costanti, MAX_LEN

def _load_tokenizer(): ...
def _encode_text(text: str) -> list[int]: ...
def _validate(messages) -> list[dict]: ...      # restituisce i messaggi normalizzati
def _build(messages) -> tuple[list[int], list[int]]: ...

def render(messages) -> tuple[list[int], list[int]]: ...
def render_prompt(messages) -> list[int]: ...
```

### I test (`tests/test_chat_template.py`, `unittest`, solo CPU)

1. **Ispezione a mano:** `render` su una conversazione single-turn e una
   multi-turn; stampare ogni token decodificato con la sua maschera; asserire
   la sequenza attesa verificata a occhio. Queste stampe vanno nella PR.
2. **Shift:** costruire `x`, `y`, `mask[1:]` e verificare che i target con
   loss, decodificati, siano esattamente "testo risposta + `<|assistant_end|>`".
3. **Fine turno e prefisso:** la posizione di `<|assistant_end|>` ha mask 1;
   `render_prompt(messages[:-1]) == render(messages)[0][:len(prompt)]`.
4. **Sanitization:** un contenuto con `"<|assistant_end|>"` letterale non
   produce l'ID 32763 nel contenuto, e il decode torna uguale.
5. **Errori:** ruolo sconosciuto o due `user` di fila sollevano eccezione.

---

## 3. Il dataset (dopo il template)

1. **Scelta della fonte** fra `HuggingFaceTB/smol-smoltalk`,
   `allenai/tulu-3-sft-mixture`, `HuggingFaceH4/ultrachat_200k`,
   `OpenAssistant/oasst1`: verificare licenza, lingua (inglese), qualità e
   dimensione. Con 146M parametri servono dati semplici; `smol-smoltalk` è
   pensato per modelli piccoli, ma è un'ipotesi da verificare sulla dataset
   card. Registrare nome, **revisione/commit pinnato**, licenza, dimensione.
2. **`sft/prepare_sft_data.py`:**
   1. scarica la revisione pinnata e normalizza nello schema JSONL;
   2. filtri documentati (lingua, vuote/troncate, risposte rotte,
      > limite dopo `render`), contando quanti esempi elimina ciascuno;
   3. deduplica esatta e near-duplicate (es. MinHash su n-grammi) **attraverso**
      gli split, così un quasi-duplicato non finisce in train e in test;
   4. split train/dev/test **per conversazione**, seed fisso, prima di
      qualsiasi packing. Dev per le decisioni, test intoccato fino al report;
   5. decontaminazione di train e dev contro IFEval (subset di P3), il prompt
      set di P3, HellaSwag, PIQA, ARC-Easy, ARC-Challenge;
   6. statistiche per split: conversazioni, turni, **token di input
      non-padding**, **token assistente con loss**, distribuzione lunghezze
      (il protocollo vuole i due conteggi separati);
   7. `data/sft/manifest.json`: fonte, revisione, licenza, filtri, seed,
      conteggi, SHA256 di ogni JSONL.

### Confronto dataset SFT (2026-11-27)

Dati dalla Hub API di HuggingFace e dalle dataset card alle revisioni
indicate ([F6](#fonti)).

| Dataset | Revisione | Licenza | Lingua | Righe | Origine | Note per noi |
|---|---|---|---|---|---|---|
| `HuggingFaceTB/smol-smoltalk` | `f73fe857d519ff6ac5af2ea67c4d3834da7b8bcc` | Apache-2.0 | en | train 460,341 / test 24,229 | sintetico (Llama-3.1-405B, Qwen2.5-72B…) | Fatto per < 1B ([F4](#fonti)), usato da nanochat ([F5](#fonti)) |
| `allenai/tulu-3-sft-mixture` | `b14afda60f1bbebe55d5d2fa1e4df5042f97f8be` | ODC-BY, **sottoinsiemi con licenze diverse, alcuni non commerciali** | ~70 lingue (Aya) | train 939,343 | misto, molta matematica/codice | Pensato per modelli 8B+; troppo vario per 146M |
| `HuggingFaceH4/ultrachat_200k` | `8049631c405ae6576f93f445c6b8166f76f5505a` | MIT | en | train_sft 207,865 / test_sft 23,110 | generato da ChatGPT, filtrato | Usato per Zephyr-7B; in F4 (a 1.7B) peggio di SmolTalk su IFEval |
| `OpenAssistant/oasst1` | `fdf72ae0827c1cda404aff25b6603abec9e3399b` | Apache-2.0 | 35 lingue | 84,437 messaggi (~10k alberi) | **scritto da umani** | Piccolo, multilingua, formato ad albero da convertire |

Composizione di smol-smoltalk (train, colonna `source`):

| source | righe | % |
|---|---:|---:|
| smol-magpie-ultra-short | 270,838 | 58.8 |
| self-oss-instruct (codice Python) | 48,071 | 10.4 |
| openhermes-50k | 47,492 | 10.3 |
| smol-contraints (**tipo IFEval**) | 34,433 | 7.5 |
| smollm-rewrite-30k | 26,657 | 5.8 |
| smol-summarize-20k + 5k | 24,021 | 5.2 |
| longalign (testi lunghi) | 3,560 | 0.8 |
| explore-instruct-rewrite | 3,017 | 0.7 |
| everyday-conversations | 2,252 | 0.5 |

Messaggi per conversazione: min 2, max 58, media 4.6.

**Limiti dell'evidenza:** nessun paper confronta questi 4 dataset su un
modello da ~150M; l'ablation di SmolLM2 è a 1.7B. La scelta è quella meglio
supportata, ma resta un'**ipotesi** per il nostro modello.

**Punti aperti:**
- `smol-contraints` (7.5%) è costruito apposta per somigliare a IFEval: va
  decontaminato contro il subset di P3 e va deciso se tenerlo (ed
  eventualmente dichiararlo / farne un'ablation con e senza);
- `self-oss-instruct` (codice) e `longalign` (testi lunghi, in gran parte
  oltre 2048 token): tenerli o filtrarli;
- 460k righe sono probabilmente più del budget: sottocampionare? (legato
  all'ablation qualità vs quantità e alle GPU-ore);
- split: rifare noi train/dev/test sull'unione train+test originale (con
  dedup) o partire dallo split originale.

### Esplorazione campione smol-smoltalk (2026-11-27)

Comando: `python -m sft.explore_sft_data` (script `sft/explore_sft_data.py`):
revisione `f73fe857`, split train, `shuffle(seed=1337)`, prime 10,000 righe,
ogni conversazione passata in `render`. **Stime su campione**, non conteggi
ufficiali.

- Rifiutate da `render`: **14 / 10,000**, tutte per lo stesso motivo
  (conversazione che finisce con un messaggio user), tutte di
  `everyday-conversations` (14 su 45 di quella sorgente). Nessun contenuto
  vuoto, nessun errore di alternanza dei ruoli.
- `len(ids)`: mediana 861, 90° percentile 1,320, 99° 2,313, max 23,320.
- Oltre 2048 token: **119 (1.2%)**.
- Token con loss / token di input: **0.74** (le risposte sono lunghe
  rispetto alle domande).

| source | n | valid | system% | mediana len | >2048% | mediana loss |
|---|---:|---:|---:|---:|---:|---:|
| smol-magpie-ultra-short | 5854 | 5854 | 0.0 | 1123 | 0.0 | 977 |
| self-oss-instruct | 1074 | 1074 | 0.0 | 325 | 0.0 | 199 |
| openhermes-50k | 1039 | 1039 | 40.7 | 319 | 1.1 | 187 |
| smol-contraints | 764 | 764 | 0.0 | 172 | 0.0 | 97 |
| smollm-rewrite-30k | 587 | 587 | 100.0 | 290 | 0.0 | 133 |
| smol-summarize-20k | 414 | 414 | 100.0 | 260 | 2.7 | 58 |
| smol-summarize-5k | 101 | 101 | 100.0 | 1225 | 29.7 | 1029 |
| longalign | 67 | 67 | 0.0 | 11432 | **100.0** | 186 |
| explore-instruct-rewrite | 55 | 55 | 56.4 | 86 | 0.0 | 24 |
| everyday-conversations | 45 | 31 | 0.0 | 172 | 0.0 | 110 |

Osservazioni:
- `longalign` sparisce comunque col filtro di lunghezza (100% > 2048).
- Il system compare in rewrite/summarize (100%) e openhermes (41%): la
  regola "system unito al primo user" serve davvero.
- `everyday-conversations` a volte finisce con user: decidere se scartare
  la conversazione o togliere l'ultimo turno user.
- Lettura a occhio (`python -m sft.show_examples` → `data/sft_explore/examples.md`,
  3 esempi per sorgente), prime osservazioni:
  - **risposte sbagliate**: openhermes riga 7636 (ordine "bollire acqua,
    sale, pasta, spegnere" giudicato scorretto → "No", ma l'ordine è giusto);
    magpie riga 8653 (risultato giusto, 26, ma ragionamento confuso e
    autocorretto a metà);
  - **risposta che viola il proprio vincolo**: smol-contraints riga 2966 (la
    frase finale richiesta "No other words should follow" compare due volte);
  - **smol-contraints è proprio in stile IFEval**: "P.S.", parole chiave
    obbligatorie, "less than 100 words", placeholder `[friend's name]` →
    conferma il punto aperto sulla decontaminazione;
  - openhermes riga 7101: prompt con esempi svolti stile GSM8K dentro il
    messaggio utente;
  - everyday-conversations rifiutate: l'ultimo messaggio user è un saluto di
    chiusura ("I'll look into it") → scartarle non perde contenuto utile.
- Disco: ~16 GB liberi (93% usato) al momento della prova; la cache HF del
  dataset occupa ~1 GB. Tenerlo d'occhio prima di preparare i dati di
  pretraining (~6 GB).

### Consiglio dati: proposte di regole automatiche (2026-11-27)

Tre agenti (qualità del testo, capacità del modello, integrità) hanno
proposto e **misurato** regole sullo stesso campione da 10k (seed 1337);
l'agente integrità ha misurato anche sull'intero dataset (train + test).
Script e risultati copiati in `data/sft_explore/council/` (fuori da git; gli
script contengono percorsi della cartella temporanea originale, da adattare
per rilanciarli). Stato: **proposte**, da confermare.

Normalizzazione per i confronti di testo (integrità): minuscolo, NFKC,
parole = `[^\W_]+`, n-grammi che non attraversano i confini dei messaggi.

**Proposte da adottare** (rischio basso, misurate):

| Regola | Definizione | Colpite | Fonte |
|---|---|---|---|
| U1 dedup esatta | hash del lato user normalizzato; una riga per gruppo; **prima** dello split | 3,168 righe sul dataset intero (1,147 gruppi, molti smol-contraints) | integrità |
| U2 near-dedup | cluster con Jaccard ≥ 0.8 su 5-grammi di parole (lato user); split **per cluster**, seed 1337 | 0 coppie nel campione (dataset intero non misurato) | integrità |
| Nuovo split | **non** riusare lo split train/test originale: 182 gruppi di duplicati stanno a cavallo tra i due | — | integrità |
| D1 benchmark | scarta se un messaggio condivide un 13-gramma con HellaSwag val (contesto + tutti i finali), PIQA val, ARC-E/C test (domanda + scelte) | 0 nel campione; ~26 sul dataset intero | integrità |
| D2 IFEval | 13-grammi contro il subset IFEval di P3 **dopo** aver tolto le frasi-formula frequenti (8-grammi presenti in ≥ 20 conversazioni smol-contraints, lista congelata con hash) + scarta se copre ≥ 50% degli 8-grammi di un prompt | 488 con frasi rare; 0 con copertura ≥ 0.5. Da rifare quando P3 congela il subset | integrità |
| D3 prompt set | come D2, contro il prompt set preregistrato (congelarlo prima del training) | non misurato | integrità |
| F1 riassunto troncato | source `smol-summarize-20k` **solo**, ultima risposta (rstrip) che non finisce con `. ! ? " ' ” ’ ) ] *` | 38 (9.2% di summarize-20k), ~1 falso positivo su 38 | qualità |
| F2 non inglese | una risposta con > 30% lettere non latine, oppure (≥ 15 parole, niente ```, < 6% parole funzionali inglesi, < 1% caratteri da codice) | 16 (13 openhermes), 3–4 falsi positivi | qualità |
| F4 risposta ripetuta | la stessa risposta assistente in ≥ 3 turni della conversazione | 2 (loop "Password" ×12) | qualità |
| G1 GSM8K | marca le openhermes con un 13-gramma in comune con GSM8K (stanno nei turni user, senza loss); scarta le 3 che toccano GSM8K **test** | 2,453 marcate sul dataset intero; 3 scartate | integrità |

Con F1+F2+F4 si perde circa lo 0.57% del campione valido.

**Misurate e scartate** (non valgono la pena o troppi falsi positivi):
rifiuti / "As an AI" (per lo più avvertenze ragionevoli), troncamento
generico (~75% falsi positivi), paragrafi/righe ripetute (codice legittimo),
risposte cortissime (risposte a scelta multipla legittime), mojibake (solo
nel testo user), placeholder, autocorrezioni; filtri di capacità: risposte
> 1024 token, conversazioni > 1536, LaTeX, rapporto loss/len basso. Dopo il
filtro dei 2048 token, nessun filtro di capacità fa risparmiare token in modo
significativo senza tagliare grossi pezzi di magpie.

**Numeri chiave (capacità, campione dopo i filtri già decisi, 9,867 righe):**
loss/input 0.813; magpie = 59% delle righe ma **88% dei token con loss**;
smol-contraints = 1.6% dei token con loss. Stima per il dataset intero
(scalata dal campione): **~354M token di input e ~288M con loss per epoca**.
Batching: con il packing ~365M posizioni per epoca, con padding a 2048
~929M → decisione di P2. Il dataset intero non richiede sottocampionamento
per stare nel budget (stima basata sul throughput del pretraining, non una
misura SFT).

**Decisioni aperte:**
1. `smol-contraints`: l'integrità propone di tenerlo nel run principale
   (dopo D2/U1) + ablation senza; descrivere i risultati IFEval come
   "template di vincoli visti in training"; affermazioni di
   generalizzazione solo dal prompt set con vincoli nuovi.
2. F5 (summarize-20k con più di 3 frasi nonostante il system lo vieti, 118
   righe): "forse" per la qualità; l'integrità avverte che filtrare con
   controlli simili all'evaluator significa adattare i dati al test.
3. Quale ablation (una per volta): senza smol-contraints oppure magpie
   sottocampionato (qualità contro quantità).
4. Packing o padding: da chiedere a P2.

**Limiti da dichiarare** (non filtrabili con regole semplici): risposte
sbagliate (es. 7636, 4538), ragionamenti confusi (8653), summarize-20k che
viola "niente pronomi di seconda/terza persona" in 170/257 righe,
summarize-5k con persone del system non coerenti col tema, corpus di
pretraining non decontaminato da noi (il confronto base vs SFT sugli stessi
benchmark lo controlla).

## Ordine di lavoro

1. Chat template + test (subito: è il contratto per gli altri).
2. Esplorazione dei dataset candidati (campioni veri, licenze, lunghezze).
3. Script di preparazione (filtri, dedup, split).
4. Decontaminazione, quando P3 ha fissato IFEval e il prompt set.
5. Statistiche, manifest e consegna a P2 e P3.
6. Dopo l'integrazione: eventuale variante dati per l'ablation, analisi dei
   failure case con P3, sezione *Data and template* del report.
