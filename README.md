# Simulazione del personale di magazzino: più dipendenti fissi o interinali?

Questo è il codice di supporto al report *"Dimensionamento del personale di un
magazzino di dispositivi medici: confronto fra organico stabile e lavoro
flessibile"*.

Domanda di partenza: servono **23 persone presenti ogni giorno**, cioè 22
operai più il capo magazzino. Quante persone bisogna assumere, e con quale
contratto, perché questo accada davvero, tenendo conto di ferie, malattie,
infortuni e mansioni non intercambiabili?

## Cosa fa

| Modulo | Contenuto | Strumento |
|---|---|---|
| `magazzino/assenze.py` | Genera le assenze di ogni lavoratore, giorno per giorno. Le ferie seguono un calendario programmato e, se interrotte da malattia, vengono recuperate in un altro giorno. Malattia e infortuni arrivano a episodi casuali, più frequenti d'inverno, con anni di influenza più o meno forte | Processo di Poisson, durate geometriche |
| `magazzino/simulazione.py` | Per ogni giorno calcola quanto lavoro riescono a coprire i presenti, rispettando chi sa fare cosa | **Massimo flusso / taglio minimo** su un grafo bipartito lavoratori → ruoli |
| `magazzino/ottimizzazione.py` | Cerca il mix più economico di fissi, part-time, interinali e straordinari. Applica i vincoli del CCNL Logistica: straordinario entro 165 h/anno (art. 13) e contingentamento al 41% (art. 58) | **Programmazione lineare intera** (HiGHS) e **prezzi ombra** (duale) |
| `magazzino/assegnazione.py` | Verifica il calcolo frazionario con assegnazioni intere, a mezze giornate o a giornata intera, su un campione di giorni | **Programmazione lineare intera** |
| `magazzino/analitico.py` | Binomiale, approssimazioni di Poisson e Normale, indice di dispersione, intervalli di confidenza sulle quote annue (anni simulati indipendenti) e di Wilson solo per confronto | Statistica inferenziale |
| `analisi_dati_reali.py` | Analizza i dati reali di assenza, se forniti dall'azienda: stima di p, test chi-quadro sulla stagionalità, test di sovradispersione | |

## Come si usa

```bash
pip install -r requirements.txt
python main.py              # analisi completa, circa 3 minuti
python main.py --veloce     # versione rapida per prove
```

I risultati vanno nella cartella `risultati/`: tabelle CSV, `risultati.json` e i grafici PNG.

### Usare i dati dell'azienda

Tutti i parametri stanno in `magazzino/parametri.py`. I valori marcati
**IPOTESI** sono assunzioni dichiarate da sostituire con dati reali: ruoli e
minimi per ruolo, polivalenza, stagionalità, curva di apprendimento degli
interinali, coefficienti di costo. Con un estratto delle assenze dell'ufficio
paghe:

```bash
python analisi_dati_reali.py assenze.csv
```

Lo script stampa il valore di `P_IMPREVISTI` da inserire nei parametri e dice se
le assenze sono stagionali o correlate fra loro.

## Fonti dei parametri

* Ministero del Lavoro, D.D. n. 135 del 19/12/2025: costo del lavoro del CCNL Logistica,
  Trasporto Merci e Spedizione (ore teoriche, ferie, ROL, festività, malattia/infortuni).
* INPS, Osservatorio *Polo unico di tutela della malattia*: durata media dei certificati.
* D.Lgs. 66/2003 (orario e straordinario), D.Lgs. 81/2015 (part-time, somministrazione).

## Limiti

I parametri di assenza sono **valori medi convenzionali**: non sono misurati in
questa azienda. Il modello non è una previsione: è uno strumento per
confrontare le opzioni a parità di ipotesi. Le conclusioni dipendono dai
parametri, e per questo il report contiene un'analisi di sensibilità.
