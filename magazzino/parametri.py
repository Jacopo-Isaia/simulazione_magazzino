"""
Parametri del modello.

Tutti i valori sono modificabili: chi dispone dei dati reali dell'azienda
(ufficio paghe) può sostituirli e rilanciare `python main.py`.

Fonti dei valori di default
---------------------------
* Ore e assenze: Ministero del Lavoro, D.D. n. 135 del 19/12/2025, tabelle del
  costo del lavoro CCNL Logistica, Trasporto Merci e Spedizione, operai non
  viaggianti (valori 2026: 13 festività, 1.512 ore mediamente lavorate).
* Durata media degli episodi di malattia: INPS, Osservatorio Polo unico di
  tutela della malattia (4,5-5 giorni per certificato nel settore privato, 2025).
* Limiti normativi: D.Lgs. 66/2003 (orario), D.Lgs. 81/2015 (part-time,
  somministrazione, intermittente). Da verificare sul CCNL applicato.

I valori marcati IPOTESI non provengono da fonti ufficiali: sono assunzioni
dichiarate, da sostituire con dati aziendali quando disponibili.
"""
from dataclasses import dataclass, field

ANNO = 2027

# ---------------------------------------------------------------- ore (D.D. 135/2025)
ORE_TEORICHE = 2036
ORE_FERIE = 172          # 22 giorni
ORE_FESTIVITA = 101      # 13 giorni dal 2026
ORE_EX_FESTIVITA = 32    # 4 giorni
ORE_ROL = 40
ORE_MALATTIA_ECC = 163   # malattia, maternità, permessi, infortuni (8% ore teoriche)
ORE_FORMAZIONE = 16
ORE_LAVORATE = 1512      # valore 2026

ORE_GIORNO = 8.0
# Il capo attuale, quando serve, dà una mano in produzione: ha svolto diverse
# mansioni in azienda. Indicazione del richiedente: 15% di un operaio.
# Si ipotizza che possa aiutare in tutti i ruoli tranne il retrattile.
PRODUTTIVITA_CAPO = 0.15

# giorni di assenza programmata per lavoratore a tempo pieno
# 260 h / 7,8 h (giornata media con orario CCNL di 39 h settimanali) = 33,3 -> 33 giorni
GIORNI_PROGRAMMATI = int((ORE_FERIE + ORE_ROL + ORE_EX_FESTIVITA + ORE_FORMAZIONE) / 7.8)  # 33

# quota di giorni lavorativi persa per assenze NON programmabili
P_IMPREVISTI = ORE_MALATTIA_ECC / (ORE_TEORICHE - ORE_FESTIVITA)  # ~0.084

# ---------------------------------------------------------------- malattia (INPS + IPOTESI)
DURATA_MEDIA_EPISODIO = 4.75      # giorni di calendario (INPS: 4,5-5)
QUOTA_EPISODI_LUNGHI = 0.05       # IPOTESI: infortuni / malattie lunghe
DURATA_EPISODI_LUNGHI = 30.0      # IPOTESI: giorni di calendario
# IPOTESI: stagionalità qualitativa (picco influenzale invernale), media = 1
STAGIONALITA_MALATTIA = [1.35, 1.30, 1.10, 0.95, 0.90, 0.85,
                         0.80, 0.70, 0.90, 1.00, 1.10, 1.25]
# IPOTESI: intensità dell'ondata influenzale variabile da un anno all'altro
# (shock comune a tutti i lavoratori -> assenze correlate, non indipendenti)
SIGMA_ONDATA_INFLUENZALE = 0.30

# ---------------------------------------------------------------- organizzazione (IPOTESI)
# Configurazione ESEMPLIFICATIVA dei ruoli: minimo di operai presenti per ruolo.
# Somma = 22 operai produttivi (+ 1 capo magazzino = 23).
RUOLI = {
    "Carrellisti (retrattile)": 3,
    "Accettazione e stoccaggio": 3,
    "Picking ventiloterapia": 7,
    "Nutrizione (apertura 5:30)": 4,
    "Imballo e spedizioni": 5,
}
# ruoli che un interinale può coprire (no retrattile: serve abilitazione ed esperienza)
RUOLI_INTERINALI = ["Accettazione e stoccaggio", "Picking ventiloterapia",
                    "Imballo e spedizioni", "Nutrizione (apertura 5:30)"]
POLIVALENZA = 0.35   # quota di operai che sa svolgere anche un secondo ruolo
# L'abilitazione al retrattile non si acquisisce "per caso": la seconda competenza
# casuale è scelta solo fra i ruoli senza abilitazione; in più l'azienda abilita
# deliberatamente un piccolo numero di operai di riserva (IPOTESI).
RUOLO_ABILITATO = "Carrellisti (retrattile)"
RISERVE_RETRATTILE = 2

# Picchi di volume indicati dal committente: giugno-luglio e novembre-dicembre
MESI_PICCO = [6, 7, 11, 12]
AUMENTO_PICCO = 0.10  # IPOTESI: +10% di fabbisogno nei mesi di picco
# Fattori di domanda per mese diversi da 1 (IPOTESI). Scenario base: agosto
# come gli altri mesi; scenario alternativo: agosto ridotto (vedi main.py).
FATTORI_MESE = {}

# Ferie estive: blocco di 2 settimane; peso per mese di inizio (IPOTESI: ferie
# concentrate in agosto, come avviene oggi)
GIORNI_BLOCCO_ESTIVO = 10
GIORNI_NATALE = 3
GIORNI_EPIFANIA = 2

# ---------------------------------------------------------------- straordinario / part-time
STRAORD_MAX_GIORNO = 2.0          # ore (coerente con 48h medie settimanali)
LIMITE_STRAORD_ANNUO = 165        # CCNL Logistica TU 6/12/2024 art. 13 c.1; oltre 165 h solo con accordo del lavoratore (Banca ore c.2)
LIMITE_STRAORD_LEGALE = 250       # D.Lgs. 66/2003 art. 5 c.3; CCNL art. 13: oltre 250 h solo riposi compensativi
PT_ORE_GIORNO = 4.0               # part-time orizzontale 50%
PT_SUPPLEMENTARE_MAX_GIORNO = 1.2 # 30% delle ore concordate (CCNL Logistica art. 56 c.16)

# ---------------------------------------------------------------- interinali (IPOTESI da colloquio)
# Produttività nelle prime 3 settimane (15 giorni lavorativi) e ore perse
# dall'operaio esperto che affianca.
PRODUTTIVITA_INTERINALE = [0.40] * 5 + [0.70] * 5 + [0.90] * 5   # poi 1.0
ORE_AFFIANCAMENTO = [4.0] * 5 + [2.0] * 5 + [1.0] * 5              # ore/giorno perse dal tutor
PROB_RIENTRO_STESSO_INTERINALE = 0.30   # IPOTESI: torna la stessa persona già formata
LIMITE_CONTINGENTAMENTO = 0.41          # CCNL Logistica art. 58 c.6 (non viaggianti; deroga art. 31 D.Lgs. 81/2015)

# ---------------------------------------------------------------- costi (indice, IPOTESI)
# unità = costo di 1 ora lavorata da un dipendente a tempo pieno
COSTO_ORA_STRAORD = 1.00     # maggiorazione 30% su retribuzione oraria, senza ratei ferie/ROL
COSTO_ORA_INTERINALE = 1.20  # margine agenzia sul costo orario
COSTO_ANNUO_FT = ORE_LAVORATE * 1.0
COSTO_ANNUO_PT = ORE_LAVORATE * 0.5 * 1.05   # +5% gestione amministrativa
COSTO_ANNUO_VICE = ORE_LAVORATE * 1.10       # IPOTESI: livello superiore (+10%)
# costo una tantum di inserimento di un nuovo dipendente (fisso o part-time):
# stesse 3 settimane di apprendimento e affiancamento degli interinali
ORE_INSERIMENTO = (ORE_GIORNO * sum(1 - x for x in PRODUTTIVITA_INTERINALE)
                   + sum(ORE_AFFIANCAMENTO))   # = 75 h


@dataclass
class Opzione:
    """Una configurazione organizzativa da valutare."""
    nome: str
    operai_ft: int = 22
    part_time: int = 0
    # interinali per mese {mese: numero}
    interinali: dict = field(default_factory=dict)
    ferie_scaglionate: bool = False
    vice_capo: bool = True
    descrizione: str = ""
