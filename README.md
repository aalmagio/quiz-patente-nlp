# Quiz patente AB — estrazione, analisi, nuclei concettuali

Pipeline Python che trasforma il listato ministeriale dei quiz per la patente AB
(7.106 domande vero/falso, PDF di 590 pagine) in un dataset strutturato, ne misura
i pattern linguistici e lo comprime in schede di studio.

Tre cose, in ordine di utilità decrescente: un dataset pulito con le figure
associate alle domande, un raggruppamento in 1.524 nuclei concettuali, e una
misura onesta di quanto valgano i "trucchi linguistici" per indovinare le risposte.

---

## Il risultato principale è negativo

Il progetto era nato per rispondere a una domanda: **esiste nel testo delle domande
un bias sfruttabile per indovinare la risposta senza sapere il codice della strada?**

Statisticamente sì. Praticamente no, e la differenza è il contenuto interessante.

Con Fisher esatto e correzione FDR di Benjamini-Hochberg emergono 130 pattern
significativi su 1.839 testati. `esclusivamente` compare in domande FALSE nel 92,9%
dei casi, `in ogni caso` nel 90,5%, `moderare la velocità` in domande VERE nel 97,4%.
Sono associazioni reali.

Poi si misura quanto rendono:

| misura | valore |
|---|---|
| baseline (rispondere sempre FALSO) | 50,2% |
| modello completo tf-idf 1-3 gram + logistica, CV 5 fold | **63,4%** |
| stesso modello, CV raggruppata per quesito | **63,0%** |
| decision list dai pattern con Wilson low ≥ 0,70, fuori campione | **copertura 5,2%, accuratezza 79,1%** |
| soglia per superare l'esame (27/30) | **90%** |

Il tetto del segnale linguistico è il 63%. Le regole esplicite coprono una domanda
su venti e su quelle sbagliano una volta su cinque. Come strategia d'esame non
funziona, ed è utile che qualcuno lo scriva con i numeri invece di fermarsi alla
tabella dei pattern significativi.

Il valore del repo è quindi altrove: nel dataset e nei nuclei concettuali.

---

## Pipeline

```bash
pip install -r requirements.txt

# 1. Dal PDF al dataset strutturato
python estrai_quiz_patente.py "domande AB italiano 23 04 2025.pdf"

# 2. Estrazione figure e associazione alla singola domanda
python estrai_immagini.py "domande AB italiano 23 04 2025.pdf"

# 3. Embedding semantici — facoltativo, serve solo ai rimandi fra schede
python calcola_embeddings.py

# 4. Nuclei concettuali e schede di studio
python raggruppa_concetti.py

# 5. Analisi dei pattern linguistici
python analizza_pattern_rigoroso.py dataset_patente/dataset_quiz_patente.csv
```

Il passo 3 richiede `sentence-transformers` e scarica un modello da circa 470 MB.
Saltandolo, il passo 4 funziona comunque e produce le schede senza la colonna
dei rimandi.

---

## Cosa produce

### Dataset

`dataset_patente/dataset_quiz_patente_immagini.csv` — una riga per domanda:
`id_domanda`, `id_quesito`, `sezione`, `testo`, `risposta`, `pagina`,
`riferimento_immagine_testuale`, `file_immagine`.

Estrazione verificata: **7.106 domande su 7.106 ID presenti nel PDF**, zero
duplicati, zero risposte mancanti, zero anomalie strutturali. 715 quesiti,
25 sezioni ministeriali, distribuzione 49,85% VERO / 50,15% FALSO.

### Figure

`immagini/` — **409 figure distinte**, deduplicate per hash del contenuto, associate
a 3.946 domande. L'accoppiamento figura → domanda è geometrico: nel PDF ogni domanda
occupa una riga di tabella e la colonna Immagine sta sempre nella stessa fascia
orizzontale, quindi basta accoppiare per sovrapposizione verticale.

Zero figure non accoppiate, zero domande con riferimento testuale rimaste scoperte.
L'estrazione ha anche corretto un errore del dataset di partenza: **154 domande hanno
una figura senza che il testo contenga "raffigurato"**, quindi il flag basato su
espressione regolare sottostimava la componente figurativa.

### Nuclei concettuali

`nuclei/` — le 7.106 domande raggruppate in **1.524 nuclei**, compressione 4,66x.
Due tracce con logiche diverse:

| traccia | domande | nuclei | compressione | criterio |
|---|---|---|---|---|
| figurativa | 3.946 | 409 | 9,65x | la figura stessa, chiave esatta |
| testuale | 3.160 | 1.115 | 2,83x | clustering agglomerativo |

Il 92,6% dei nuclei resta dentro una sola sezione ministeriale; i 113 che sconfinano
sono evidenziati in giallo, da verificare a mano.

**726 nuclei (47,6%) contengono sia VERO sia FALSO.** Sono i più utili: affiancano la
formulazione corretta e la sua variante trappola, rendendo visibile il dettaglio che
le distingue.

```
FIG-0019 — Definizioni stradali — 12 domande (6 VERO / 6 FALSO)
  VERO   La strada rappresentata è composta da tre carreggiate
  VERO   La strada rappresentata è composta da otto corsie
  FALSO  La strada rappresentata è composta da quattro carreggiate, tutte a senso unico
  FALSO  La strada rappresentata è composta da tre corsie
```

`schede_studio.xlsx` è la resa leggibile: indice filtrabile, una scheda per nucleo,
le 409 figure incorporate nel foglio. È pubblicato come asset di Release, non nel
repository, perché è un binario da 3,3 MB che cambia per intero a ogni esecuzione.

---

## Note metodologiche

### Char n-gram batte gli embedding semantici

Sulla traccia testuale sono stati confrontati TF-IDF di char n-gram (3-5) ed
embedding multilingua (`paraphrase-multilingual-MiniLM-L12-v2`). A parità di numero
di nuclei, i char n-gram producono una purezza di sezione del 93% contro l'84% degli
embedding; l'indice di Rand corretto fra i due raggruppamenti è 0,41.

Il motivo è strutturale. Su italiano giuridico formulaico lo stesso concetto ricorre
con frasi quasi identiche, e il discriminante fra VERO e FALSO è una variazione
lessicale minima. Gli embedding sono addestrati a essere robusti proprio a quelle
variazioni: uniscono per campo semantico — accorpano *"è obbligatorio dare la
precedenza a destra e a sinistra"* con *"la manovra di sorpasso si effettua a
sinistra"* — e spezzano le coppie VERO/FALSO dello stesso fatto.

Restano usati per i rimandi fra nuclei, dove la robustezza semantica è un pregio:
1.518 schede su 1.524 hanno tre nuclei collegati suggeriti.

### Limite noto dell'analisi dei pattern

`analizza_pattern_rigoroso.py` tratta le 7.106 domande come osservazioni indipendenti,
ma la vera unità statistica è il quesito: 715 quesiti, in media 9,9 domande ciascuno,
spesso quasi identiche. Il test di Fisher assume indipendenza, quindi **i p-value
riportati sono ottimistici**. La correzione FDR e gli intervalli di Wilson mitigano
ma non eliminano il problema, e alla selezione dei pattern si somma la selection bias
di 1.839 test sullo stesso campione.

Le due cifre di validazione riportate sopra (63,0% con GroupKFold per quesito,
5,2%/79,1% per la decision list) sono invece calcolate fuori campione con
raggruppamento per quesito, e sono quelle su cui basare il giudizio.

Un'altra pulizia non fatta: l'effetto di molti pattern è confuso con la sezione.
`raffigurato indica una` è associato a FALSO all'82,3%, ma vive quasi solo nei segnali
di indicazione — misura la sezione, non la lingua. Servirebbe una regressione con la
sezione come covariata o una stratificazione Mantel-Haenszel.

---

## Dati e provenienza

Il repository **non ridistribuisce il PDF ministeriale**. Va scaricato dalla fonte
ufficiale e messo nella cartella del progetto:

> [Il Portale dell'Automobilista — Quiz per le patenti AM, B, superiori e CQC](https://www.ilportaledellautomobilista.it/web/portale-automobilista/dettaglio-comunicazioni/-/asset_publisher/KpkdgCToF6Aa/content/quiz-per-le-patenti-am-b-superiori-e-cqc)
>
> Voce "Patente AB", versione italiana del 23/04/2025.

I testi delle domande e i segnali stradali derivano da atti ufficiali dello Stato
italiano. L'art. 5 della legge 633/1941 esclude gli atti ufficiali delle
amministrazioni pubbliche dalla protezione del diritto d'autore. I file derivati
presenti nel repository (CSV, figure estratte, nuclei) sono pubblicati su questa base,
riportando i testi ministeriali senza modifiche.

Questa non è una consulenza legale. Chi riusa il materiale in contesti commerciali
valuti la questione per conto proprio.

Il listato viene aggiornato periodicamente dal Ministero: i risultati numerici in
questo README si riferiscono alla versione del 23/04/2025.

---

## Storia del repository

I primi commit ricostruiscono il percorso del progetto — versione iniziale, riscrittura
statistica, estrazione figure, nuclei concettuali — invece di presentare solo lo stato
finale. Sono commit datati tutti allo stesso giorno: la sequenza è reale, le date no.

`analizza_pattern.py`, prima versione dell'analisi, vive nella storia e non nella HEAD:
è stato sostituito da `analizza_pattern_rigoroso.py`, che aggiunge test esatti,
correzione per confronti multipli e intervalli di confidenza.

---

## Licenza

Codice: [MIT](LICENSE).

Dati derivati dal listato ministeriale: vedi la sezione *Dati e provenienza*.
