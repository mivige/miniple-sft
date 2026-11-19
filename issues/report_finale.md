## Obiettivo

Coordinare la consegna della **traccia E — instruction tuning del modello base 50B**: proposta, report finale, evidenze grezze, artifact e demo, secondo `docs/DELIVERABLES.md` e `templates/REPORT.md`. Ogni sezione ha un responsabile, così il report si scrive in parallelo mentre procedono gli esperimenti.

Issue collegate: P1 – Dati e template · P2 – Trainer SFT · P3 – Valutazione.

## Fase 0 — Kickoff (tutti, prima di dividersi)

- [ ] Setup comune: `python3 scripts/check_starter.py`, `bash scripts/install.sh`, `python -m unittest discover -s tests -v`, `python3 scripts/verify_artifacts.py --checkpoints none`.
- [ ] Contratti congelati: formato JSONL `messages`, `sft/chat_template.py` v0, formato dei checkpoint (dettagli nelle issue P1–P3).
- [ ] Domanda di ricerca e ablation scelte (es. loss solo sulle risposte vs su tutti i token).
- [ ] Budget di ore GPU confermato dal docente e calendario GPU.
- [ ] `templates/PROPOSAL.md` compilato e committato **prima delle run finali**: ipotesi, controllo, trattamento, metrica e criterio di successo, parametri, checkpoint di partenza e hash, dati, budget di token e GPU, check di correttezza, criterio di stop, piano per il test split.

## Struttura del report (`REPORT.md`)

| Sezione | Responsabile | Contenuto |
|---|---|---|
| Domanda e claim | Tutti | Traccia E, partenza dal 50B, ipotesi, conclusione più forte supportata dalle evidenze |
| Metodo — dati e template | P1 | Dataset, revisione, licenza, filtri, split, dedup, decontaminazione, specifica del template con esempi di maschera decodificati |
| Metodo — training | P2 | Caricamento dei soli pesi, optimizer/schedule, full vs adapter, inventario parametri, normalizzazione della loss, conteggio token |
| Metodo — valutazione | P3 | Condizioni di prompting e decoding, IFEval (sottoinsieme e verificatore), set preregistrato e rubrica, retention |
| Riproduzione | P2 (+ tutti) | Comandi esatti di preparazione dati, training, valutazione, inferenza; commit, ambiente, hash, seed, hardware; output dei test di correttezza |
| Risultati | P3 | Tabelle base vs controllo vs trattamento, curve, retention |
| Interpretazione | Tutti | Cosa dimostra l'ablation, effetto rispetto alla variabilità, casi di errore, esperimenti negativi |
| Costi e limiti | P2 | Ore GPU di tutte le run (pilot falliti inclusi), budget di pretraining ereditato separato, claim su un solo seed o solo dev, prossimo esperimento |
| Indice degli artifact e bibliografia | Tutti | Log, config, manifest, plot, valutazioni, checkpoint con hash, codice, fonti con revisione |

## Tabelle obbligatorie nei risultati

- [ ] Base 50B vs SFT controllo vs SFT trattamento: parametri totali/addestrabili, token SFT non-padding, token assistant con loss, ore GPU, picco VRAM.
- [ ] Loss assistant held-out (dev durante lo sviluppo, test per il risultato finale).
- [ ] IFEval: accuratezza **a livello di prompt** e **a livello di istruzione**, in colonne separate.
- [ ] Set preregistrato: punteggio per categoria secondo la rubrica.
- [ ] Retention: HellaSwag `acc_norm`, PIQA `acc`, ARC-Easy `acc`, ARC-Challenge `acc_norm` (senza `--limit`) e CE congelata; numeri storici di `docs/BASELINE.md` distinti dalle nostre misure.
- [ ] Tutti i seed eseguiti, con media e dispersione se più di uno; altrimenti risultato etichettato come preliminare.

## Consegne (`docs/DELIVERABLES.md`)

- [ ] **Codice riproducibile:** sorgente o patch, comandi esatti, versioni dell'ambiente, seed, config, test di correttezza (maschere e shift, padding, accumulation, overfit).
- [ ] **Report** completo secondo `templates/REPORT.md`.
- [ ] **Evidenze grezze:** tutti i `metrics.jsonl`, JSON delle valutazioni, `data/sft/manifest.json`, `templates/result.json` compilato, ledger con le run fallite e il costo totale.
- [ ] **Grafici:** curve di train e dev della loss assistant rispetto ai token SFT, tabelle e grafici delle valutazioni specifiche; dati sottostanti allegati.
- [ ] **Artifact del modello:** checkpoint finale (o adapter) con SHA256, hash esatto del base `957249a427b31e4237063cdc70d789551da6971c3da106a27a8c623d043a7898`, istruzioni di caricamento e comando di inferenza; caricato sullo storage del corso, non su Git.
- [ ] **Specifica della traccia E:** serializzazione chat e maschere, valutazione delle istruzioni.
- [ ] **Demo breve:** ipotesi, una valutazione riproducibile dal vivo, un caso di errore significativo; prompt e impostazioni di generazione fissi e dichiarati.

## `templates/result.json` — campi rilevanti per la traccia E

- [ ] `track`: `"E"`; `starting_condition`: pesi del 50B con optimizer e schedule nuovi.
- [ ] `base_checkpoint_sha256` e `inherited_training_tokens`: `49999872000`.
- [ ] `parameters`: totali durante il training, addestrabili, deployed.
- [ ] `data`: manifest, SHA256 del tokenizer e della validazione, sorgenti e revisioni, `nonpadding_token_exposures`, `sft_unmasked_response_tokens`.
- [ ] `training`: optimizer e schedule, precisione, `all_attempts_gpu_hours`.
- [ ] `evaluation`: `checkpoint_sha256`, output dei benchmark, `task_specific_outputs` (IFEval, set preregistrato, loss assistant), `test_set_status`.
- [ ] `correctness_checks` e `limitations`.
- [ ] Campi non applicabili alla traccia E (es. target CE 3.008 e timing per la traccia C) marcati esplicitamente come non applicabili, senza riempirli con valori inventati.

## Controlli finali prima della consegna

- [ ] Nessun numero inventato: ogni valore nel report rimanda a un file di output.
- [ ] Il test split è stato usato solo per i risultati finali.
- [ ] Le run fallite e i risultati negativi sono nel ledger e nel report.
- [ ] I comandi di riproduzione sono stati eseguiti da qualcuno che non ha scritto quel codice.
- [ ] Hash di checkpoint, dati, tokenizer e validazione verificati.
