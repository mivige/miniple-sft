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
| | Allineamento maschera | *da decidere* (proposta: allineata a `ids`, P2 usa `mask[1:]`) | | P2 |
| | Ruolo `system` | *da decidere* (proposta: unito al primo `user` con `"\n\n"`) | | tutti |
| | Loss multi-turn | *da decidere* (proposta: su tutti i turni assistente) | | P2 |
| | Lunghezza massima | *da decidere*: `len(ids) <= 2048` o `<= 2049`; conversazioni troppo lunghe scartate nello script dati | | P2 |
| | Sanitization | *da decidere* (proposta: `encode_special_tokens = True` su un'istanza privata del tokenizer) | | — |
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
