## Obiettivo

Implementare il trainer SFT che parte dai **pesi** del checkpoint 50B con optimizer e schedule nuovi, verificarne la correttezza, e lanciare pilot e run finali. P2 è anche **responsabile della coda GPU** e del ledger dei costi.

Il trainer di pretraining (`train.py`) non è una pipeline SFT: va scritto un nuovo script, riusando modello, gruppi di optimizer e utility esistenti.

Riferimenti: `docs/TRACKS.md` (sezione E), `docs/PROTOCOL.md` (*Size and starting conditions*, *What counts as a token*), `docs/CODE_GUIDE.md`, `model.py`, `muon.py`, `train.py`.

## Contratti congelati al kickoff

- **Input:** JSONL `messages` (vedi issue P1); tokenizzazione **solo** tramite `sft/chat_template.render()`.
- **Output:** checkpoint `.pt` nello stesso formato di quelli forniti (config + pesi), più metadata. L'evaluator di P3 lo deve caricare come il modello base.

Il filone non dipende dai dati reali: si sviluppa e si testa su un mock.

## Task

### Setup (primo giorno)

- [ ] Mock dataset: ~200 conversazioni di un dataset pubblico convertite nello schema JSONL in `data/sft_mock/` (anche multi-turn).
- [ ] Scaricare e verificare il checkpoint 50B:
  ```bash
  python3 scripts/download_checkpoints.py --checkpoint 50b
  python3 scripts/verify_artifacts.py --checkpoints 50b
  ```
  SHA256 atteso: `957249a427b31e4237063cdc70d789551da6971c3da106a27a8c623d043a7898`.
- [ ] Controllare gli embedding dei token chat (id 32759–32767) nel 50B rispetto alla norma media delle altre righe: se sembrano non addestrati, decidere e documentare come trattarli (devono restare addestrabili, anche con adapter).

### Trainer `sft_train.py`

- [ ] Caricare **solo i pesi del modello e la config** dal checkpoint 50B; non riusare optimizer, schedule, RNG o stato del loader. Loggare l'hash del checkpoint base.
- [ ] Batching: padding per conversazione (o bucketing per lunghezza). **Niente packing di più conversazioni nella stessa riga** senza mascheramento dell'attenzione tra documenti.
- [ ] Loss: CE solo dove `loss_mask = 1`, padding escluso. Documentare la normalizzazione (media sui token con loss dell'intero update, non per microbatch).
- [ ] Gradient accumulation con normalizzazione coerente al punto sopra.
- [ ] Optimizer: riusare i gruppi Muon/AdamW di `muon.py`; LR, warmup e cooldown configurabili e salvati nella config della run.
- [ ] Scelta full fine-tuning vs adapter: documentarla; con adapter il totale base + adapter deve stare in **131,846,415–161,145,617** parametri.
- [ ] Log `runs/<nome>/metrics.jsonl`: loss di train, loss assistant sul dev, token non-padding e token con loss cumulati, LR, grad norm, picco VRAM allocata/riservata, tempo.
- [ ] Checkpoint + metadata: hash del checkpoint base, hash del manifest dati, commit git/diff, config, seed.
- [ ] Opzione CLI `--data-dir` per passare dal mock ai dati reali senza modifiche al codice.

### Test di correttezza (CPU o GPU piccola)

- [ ] Overfit: su ~10 conversazioni la loss deve scendere vicino a 0.
- [ ] Padding invariante: loss e gradienti uguali per un esempio da solo e lo stesso esempio in un batch con padding.
- [ ] Accumulation: un update con batch pieno ≈ lo stesso batch spezzato in microbatch accumulati.
- [ ] Maschera nulla: se `loss_mask` è tutta 0 non deve esserci gradiente (o la run deve fallire esplicitamente).
- [ ] Confronto incrociato con P3: la loss assistant del trainer e quella dell'evaluator devono coincidere sullo stesso checkpoint e sugli stessi dati.
- [ ] Inventario parametri: totali, addestrabili, eventuali adapter.

### Pilot e run finali

- [ ] Pilot brevi sul dev split per scegliere LR e numero di epoche (le decisioni si prendono **solo** sul dev).
- [ ] Run finali con seed 1337: **controllo** e **trattamento** dell'ablation decisa al kickoff (es. loss solo su risposte vs loss su tutti i token).
- [ ] Se il budget lo permette, seed aggiuntivi 1338 e 1339.
- [ ] Consegnare a P3 ogni checkpoint con il suo SHA256.

### Ledger e GPU

- [ ] Gestire il calendario della GPU (finestre per le valutazioni di P3).
- [ ] Ledger di **ogni** run, pilot falliti inclusi: config, comando, commit, seed, token SFT (non-padding e con loss), ore GPU, risultato, decisione.
- [ ] Scrivere la sezione **Training e costi** nel report.

## Definition of done

- [ ] `sft_train.py` con tutti i test di correttezza che passano (output allegato alla PR).
- [ ] Pilot documentati e LR/epoche scelti sul dev.
- [ ] Checkpoint finali di controllo e trattamento, con hash e metadata.
- [ ] Ledger completo con ore GPU totali, separato dal budget di pretraining da 50B ereditato.
