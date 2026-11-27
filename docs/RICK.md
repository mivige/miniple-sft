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
| | Dataset | *da decidere* | | tutti |
| | Dimensioni dev/test | *da decidere* | | tutti |
| | Sottoinsieme IFEval / prompt set | *aspetto P3* (serve per la decontaminazione) | | P3 |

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

## Ordine di lavoro

1. Chat template + test (subito: è il contratto per gli altri).
2. Esplorazione dei dataset candidati (campioni veri, licenze, lunghezze).
3. Script di preparazione (filtri, dedup, split).
4. Decontaminazione, quando P3 ha fissato IFEval e il prompt set.
5. Statistiche, manifest e consegna a P2 e P3.
6. Dopo l'integrazione: eventuale variante dati per l'ablation, analisi dei
   failure case con P3, sezione *Data and template* del report.
