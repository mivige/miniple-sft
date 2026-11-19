## Obiettivo

Costruire la pipeline di valutazione generativa e di retention, e **valutare subito il modello base 50B**, che è il termine di confronto. Questo filone non aspetta il modello tuned: i checkpoint SFT avranno lo stesso formato del base.

Il harness attuale (`scripts/evaluate.py`) fa solo multiple-choice: `generate_until` alza `NotImplementedError`. Il generatore (`inference.py`) non gestisce stop token né prompt di lunghezze diverse nello stesso batch.

Riferimenti: `docs/TRACKS.md` (sezione E), `docs/PROTOCOL.md` (*Frozen loss measurement*, *Data and benchmark integrity*), `docs/BASELINE.md`, `scripts/evaluate.py`, `scripts/evaluate_loss.py`, `inference.py`, `scripts/generate.py`.

## Contratti congelati al kickoff

- Prompt costruiti **solo** tramite `sft/chat_template.render_prompt()` (issue P1).
- Checkpoint `.pt` nello stesso formato dei checkpoint forniti.

## Task

### Generazione chat

- [ ] Wrapper di generazione basato su `inference.py`: `render_prompt` → generate → taglio al primo `<|assistant_end|>` nel chiamante.
- [ ] Gestire prompt di lunghezze diverse (batch size 1 o raggruppamento per lunghezza uguale).
- [ ] Impostazioni di decoding fisse e documentate per la valutazione (greedy consigliato), `max_new_tokens`, seed.
- [ ] Comando riproducibile di chat inference, da usare anche nella demo.

### Condizioni di prompting del modello base

- [ ] Decidere e congelare come si interroga il base: stesso chat template e/o un prompt testuale semplice (es. `User: ... Assistant:`). Consigliato riportarli entrambi, dato che il base probabilmente non ha mai visto i token chat.

### IFEval

- [ ] Scegliere un sottoinsieme congelato di IFEval (fonte e revisione pinned) con istruzioni verificabili adatte a un modello piccolo; salvare la lista degli id.
- [ ] Verificare automaticamente le istruzioni: usare il verificatore ufficiale a un commit pinned, oppure implementare `generate_until` nel wrapper di `scripts/evaluate.py` se il task `ifeval` esiste nel harness al commit `d6de81643928d653435c431bae19945d41d32520` (da verificare).
- [ ] Riportare **separatamente** accuratezza a livello di prompt e a livello di istruzione (strict e, se usata, loose).
- [ ] Passare la lista dei prompt a P1 per la decontaminazione.

### Set di prompt preregistrato

- [ ] 50–100 prompt suddivisi in categorie (es. seguire un formato, rispondere brevemente, rifiutare richieste non sensate, multi-turn).
- [ ] Rubrica di punteggio (es. 0/1/2 per criterio) scritta **prima** di vedere qualunque output SFT; committare set e rubrica e annotarne l'hash.
- [ ] Valutazione umana alla cieca: output di base e SFT mescolati e anonimi. Se si usa un giudice LLM: dichiararlo e calibrarlo su esempi valutati a mano.
- [ ] Passare il set a P1 per la decontaminazione.

### Loss held-out sui token assistant

- [ ] Evaluator della loss mascherata su dev/test usando `render()`; normalizzazione identica a quella del trainer.
- [ ] Confronto incrociato con P2 sullo stesso checkpoint (i numeri devono coincidere).

### Retention

- [ ] Quattro benchmark completi, **senza `--limit`**, con `scripts/evaluate.py`: HellaSwag `acc_norm`, PIQA `acc`, ARC-Easy `acc`, ARC-Challenge `acc_norm`.
- [ ] CE congelata con `scripts/evaluate_loss.py`, registrando precisione, backend e batch size.

### Modello base (subito)

- [ ] Tabella completa del base 50B: IFEval, set preregistrato, loss assistant su dev, 4 benchmark, CE congelata.
- [ ] Sanity check del setup rispetto ai valori in `docs/BASELINE.md` (50B: CE 2.799718, HellaSwag 39.23%, PIQA 67.95%, ARC-E 58.38%, ARC-C 27.65%).

### Dopo l'integrazione

- [ ] Valutare ogni checkpoint di P2 sul **dev** appena è pronto; il **test** split solo per i checkpoint finali.
- [ ] Tabelle base vs controllo vs trattamento; curve di train/dev con P2.
- [ ] Raccolta dei casi di errore rappresentativi (con P1).
- [ ] Scrivere la sezione **Valutazione e risultati** nel report.

## Definition of done

- [ ] Pipeline di valutazione eseguibile con un solo comando per checkpoint, output in JSON.
- [ ] Sottoinsieme IFEval, set preregistrato e rubrica committati con hash prima dei risultati SFT.
- [ ] Tabella completa del modello base.
- [ ] Valutazione finale di controllo e trattamento sul test split, con retention.
