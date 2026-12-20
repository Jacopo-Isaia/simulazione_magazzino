"""
Generazione stocastica delle assenze.

Due componenti, trattate in modo diverso:
1. assenze PROGRAMMATE (ferie, ROL, ex festività, formazione): numero di
   giorni fisso per lavoratore (dal D.D. 135/2025), collocazione nel
   calendario casuale ma con regole realistiche (blocco estivo, Natale ...);
2. assenze IMPREVISTE (malattia, infortuni, permessi): processo a episodi.
   L'inizio di un episodio è un evento raro (processo di Poisson in tempo
   discreto, intensità stagionale), la durata è casuale (media INPS ~4,75
   giorni di calendario, con una piccola quota di episodi lunghi).
   Un fattore comune annuo ("ondata influenzale") rende le assenze dei
   lavoratori correlate: è il motivo per cui la distribuzione reale dei
   presenti ha code più pesanti di una binomiale.
"""
import datetime as dt
import numpy as np
from . import parametri as P


def _pesi_blocco_estivo(cal, scaglionate: bool):
    if scaglionate:
        # piano ferie: rotazione uniforme fuori dai mesi di picco (20 luglio - 30 settembre)
        a = cal.indici_tra(dt.date(cal.anno, 7, 20), dt.date(cal.anno, 9, 30))
        return a, np.ones(len(a)) / len(a)
    # situazione attuale: ferie concentrate nelle prime tre settimane di agosto
    a = cal.indici_tra(dt.date(cal.anno, 6, 14), dt.date(cal.anno, 9, 10))
    m = cal.mese[a]
    giorno = np.array([cal.lavorativi[i].day for i in a])
    w = np.where(m == 6, 0.3, np.where(m == 7, 1.0, np.where(m == 9, 0.3, 0.0)))
    w = np.where((m == 8) & (giorno <= 21), 3.0, w)
    return a, w / w.sum()


def assenze_programmate(rng, cal, R, W, scaglionate=False, giorni_tot=P.GIORNI_PROGRAMMATI):
    """Matrice booleana (R, D, W): True = in ferie/permesso programmato."""
    D = cal.D
    out = np.zeros((R, D, W), dtype=bool)
    inizi, w_est = _pesi_blocco_estivo(cal, scaglionate)
    natale = cal.indici_tra(dt.date(cal.anno, 12, 20), dt.date(cal.anno, 12, 31))
    epif = cal.indici_tra(dt.date(cal.anno, 1, 2), dt.date(cal.anno, 1, 10))
    # pesi per i giorni sparsi: meno ferie nei mesi di picco
    w_sparsi = np.where(np.isin(cal.mese, P.MESI_PICCO), 0.3 if scaglionate else 0.6, 1.0)
    # con il piano ferie i blocchi estivi ruotano: le date di inizio seguono una
    # sequenza a bassa discrepanza (rapporto aureo), così per qualunque numero
    # di lavoratori i blocchi sono distribuiti in modo uniforme sulla finestra
    n_fin = max(len(inizi) - P.GIORNI_BLOCCO_ESTIVO + 1, 1)
    for r in range(R):
        u0 = rng.random()
        for w in range(W):
            if scaglionate:
                s = inizi[int(((u0 + w * 0.6180339887) % 1.0) * n_fin)]
            else:
                s = rng.choice(inizi, p=w_est)
            out[r, s:s + P.GIORNI_BLOCCO_ESTIVO, w] = True
            out[r, rng.choice(natale, P.GIORNI_NATALE, replace=False), w] = True
            out[r, rng.choice(epif, P.GIORNI_EPIFANIA, replace=False), w] = True
            resto = giorni_tot - out[r, :, w].sum()
            libero = ~out[r, :, w]
            p = w_sparsi * libero
            out[r, rng.choice(D, resto, replace=False, p=p / p.sum()), w] = True
    return out


def assenze_impreviste(rng, cal, R, W, p_target=P.P_IMPREVISTI, sigma=P.SIGMA_ONDATA_INFLUENZALE):
    """Matrice booleana (R, D, W): True = assente per malattia/infortunio/permesso."""
    rodaggio = 60  # giorni simulati prima del 1° gennaio (episodi a cavallo d'anno)
    S = len(cal.giorni_solari) + rodaggio
    mesi_sol = np.array([g.month for g in cal.giorni_solari])
    mesi_sol = np.concatenate([np.full(rodaggio, 12), mesi_sol])
    stag = np.array(P.STAGIONALITA_MALATTIA)
    stag = stag / stag.mean()

    q = P.QUOTA_EPISODI_LUNGHI
    durata_media = (1 - q) * P.DURATA_MEDIA_EPISODIO + q * P.DURATA_EPISODI_LUNGHI
    # copertura di un processo di Poisson con episodi di durata media L:
    # P(assente) = 1 - exp(-lambda * L)  ->  lambda = -ln(1-p)/L
    lam = -np.log(1 - p_target) / durata_media

    # shock comune: intensità dell'ondata influenzale (dic-mar) per ogni anno simulato
    ondata = np.exp(rng.normal(0, sigma, R) - sigma ** 2 / 2)
    inverno = np.isin(mesi_sol, [12, 1, 2, 3])
    intensita = lam * stag[mesi_sol - 1][None, :] * np.where(inverno[None, :], ondata[:, None], 1.0)

    inizio = rng.random((R, S, W)) < intensita[:, :, None]
    rr, ss, ww = np.nonzero(inizio)
    lunghi = rng.random(len(ss)) < q
    dur = np.where(lunghi,
                   rng.geometric(1 / P.DURATA_EPISODI_LUNGHI, len(ss)),
                   rng.geometric(1 / P.DURATA_MEDIA_EPISODIO, len(ss)))
    diff = np.zeros((R, S + 1, W), dtype=np.int32)
    np.add.at(diff, (rr, ss, ww), 1)
    np.add.at(diff, (rr, np.minimum(ss + dur, S), ww), -1)
    malato = np.cumsum(diff, axis=1)[:, :S, :] > 0
    malato = malato[:, rodaggio:, :]
    return malato[:, cal.idx_solare, :]


def recupera_ferie(rng, cal, prog, sick, scaglionate=False):
    """Le ferie interrotte da malattia non sono perse: il giorno diventa di
    malattia e la ferie viene goduta in un altro giorno libero dell'anno
    (preferibilmente fuori dai mesi di picco). Senza questa correzione le due
    assenze si sovrapporrebbero e il modello sottostimerebbe le assenze totali."""
    out = prog & ~sick
    persi = (prog & sick).sum(axis=1)                       # (R, W)
    w_mese = np.where(np.isin(cal.mese, P.MESI_PICCO), 0.3 if scaglionate else 0.6, 1.0)
    R, D, W = prog.shape
    for r, w in zip(*np.nonzero(persi)):
        libero = ~(out[r, :, w] | sick[r, :, w])
        p = w_mese * libero
        k = min(int(persi[r, w]), int(libero.sum()))
        if k:
            out[r, rng.choice(D, k, replace=False, p=p / p.sum()), w] = True
    return out
