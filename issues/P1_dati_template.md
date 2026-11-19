## Obiettivo

Produrre i dati SFT reali (train/dev/test) e mantenere il chat template condiviso usato da trainer ed evaluator. Questo filone **non blocca nessuno**: P2 sviluppa su un mock nello stesso formato, P3 sul modello base.

Riferimenti: `docs/TRACKS.md` (sezione E), `docs/PROTOCOL.md` (*What counts as a token*, *Data and benchmark integrity*), `docs/CODE_GUIDE.md` (riga SFT nella tabella dei check).

## Contratti congelati al kickoff (non cambiarli senza avvisare tutti)

**Formato dati:** un file JSONL per split (`train.jsonl`, `dev.jsonl`, `test.jsonl`), una conversazione per riga:

```json
{"id": "src-000123", "source": "<dataset>@<revision>", "messages": [{"role": "user", "content": "..."}, {"role": "assistant", "content": "..."}]}
```

**Chat template:** modulo `sft/chat_template.py` (owner: P1), con:

- `render(messages) -> (ids, loss_mask)`: conversazione completa per il training;
- `render_prompt(messages) -> ids`: prompt per la generazione, termina con `<|assistant_start|>`.

Token speciali già presenti nel tokenizer congelato: `<|bos|>` 32759, `<|user_start|>` 32760, `<|user_end|>` 32761, `<|assistant_start|>` 32762, `<|assistant_end|>` 32763. Il tokenizer **non** si modifica.

## Task

### Chat template (da fare al kickoff / primo giorno)

- [ ] Scrivere la v0 di `sft/chat_template.py` e documentare la convenzione in un docstring:
  - `<|bos|>` all'inizio della conversazione;
  - turni `user` racchiusi da `<|user_start|>` … `<|user_end|>`, turni `assistant` da `<|assistant_start|>` … `<|assistant_end|>`;
  - **loss mask sui target**: contano solo i token del contenuto assistant **e** il `<|assistant_end|>` finale (così il modello impara a fermarsi); nessuna loss su `<|bos|>`, token user, `<|assistant_start|>`;
  - ruolo `system`: decidere (rifiutarlo oppure unirlo al primo messaggio user) e documentarlo;
  - comportamento oltre 2048 token: scartare la conversazione (preferito) o troncare, e documentarlo.
- [ ] `tests/test_chat_template.py` (CPU, piccolo):
  - [ ] decodificare `ids` e stampare/verificare a mano quali posizioni hanno loss, su una conversazione single-turn e una multi-turn;
  - [ ] verificare l'allineamento con lo shift dei target (`x = ids[:-1]`, `y = ids[1:]`, la maschera segue `y`);
  - [ ] verificare che `<|assistant_end|>` sia un target con loss e che `render_prompt` sia un prefisso esatto di `render` fino a `<|assistant_start|>`;
  - [ ] verificare che il testo non contenga stringhe dei token speciali che vengano tokenizzate come speciali (sanitizzazione).

### Dataset

- [ ] Scegliere il dataset SFT: annotare nome, revisione/commit pinned, licenza, dimensione. Candidati da verificare (licenza e qualità): `HuggingFaceTB/smol-smoltalk`, `allenai/tulu-3-sft-mixture`, `HuggingFaceH4/ultrachat_200k`, `OpenAssistant/oasst1`. Il modello ha 146M parametri: preferire dati semplici e in inglese.
- [ ] Script `sft/prepare_sft_data.py` che scarica la revisione pinned e normalizza nello schema JSONL.
- [ ] Filtri documentati: lingua, conversazioni vuote o troncate, lunghezza > 2048 token dopo `render`, risposte non verificabili/rotte.
- [ ] **Split per conversazione prima di qualsiasi packing**, seed fisso; dimensioni di dev e test dichiarate.
- [ ] Deduplicazione esatta e near-duplicate (es. MinHash su n-grammi) **tra** gli split; riportare quanti esempi sono stati rimossi.
- [ ] Decontaminazione: rimuovere dal train (e dal dev) gli esempi che si sovrappongono a:
  - [ ] prompt IFEval del sottoinsieme scelto da P3;
  - [ ] set di prompt preregistrato di P3 (quando viene congelato);
  - [ ] HellaSwag, PIQA, ARC-Easy, ARC-Challenge.
- [ ] Statistiche per split: numero di conversazioni, turni, **token di input non-padding**, **token assistant con loss**, distribuzione delle lunghezze.
- [ ] `data/sft/manifest.json`: sorgente, revisione, licenza, filtri, seed, conteggi, SHA256 di ogni file JSONL.

### Dopo l'integrazione

- [ ] Se l'ablation riguarda i dati (qualità vs quantità), preparare la variante come split separato con il suo manifest.
- [ ] Con P3: analisi dei casi di errore e possibili cause legate ai dati.
- [ ] Scrivere la sezione **Dati e template** nel report (vedi issue del report).

## Definition of done

- [ ] `sft/chat_template.py` + test che passano, con esempi di maschera decodificati incollati nella PR.
- [ ] `train/dev/test.jsonl` + `manifest.json` con hash, consegnati a P2 e P3.
- [ ] Tabella di statistiche sui token e report di dedup/decontaminazione.
- [ ] Nessun prompt di valutazione o esempio di benchmark nel train.
