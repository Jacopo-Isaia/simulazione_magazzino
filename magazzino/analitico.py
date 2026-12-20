"""
Calcoli in forma chiusa (formulario di Statistica) e inferenza sulle stime
Monte Carlo.

* Modello binomiale: ogni operaio è assente con probabilità p, in modo
  indipendente dagli altri -> numero di assenti X ~ Bin(n, p).
  P(X >= k) = 1 - sum_{i<k} C(n,i) p^i (1-p)^(n-i)
* Approssimazioni: Poisson (lambda = n p) e Normale (np, np(1-p)).
* Indice di dispersione: Var/E. Per una binomiale vale (1-p); se nella realtà
  (o nella simulazione con stagionalità e ondate influenzali) è più alto,
  le assenze NON sono indipendenti e il modello binomiale sottostima i giorni
  critici.
* Intervallo di confidenza per una proporzione (Wilson) per le probabilità
  stimate con la simulazione.
"""
import numpy as np
from scipy import stats


def binomiale_coda(n, p, kmax=10):
    k = np.arange(0, kmax + 1)
    return {
        "k": k,
        "binomiale": stats.binom.sf(k - 1, n, p),
        "poisson": stats.poisson.sf(k - 1, n * p),
        "normale": stats.norm.sf(k - 0.5, n * p, np.sqrt(n * p * (1 - p))),  # correzione di continuità
    }


def coda_empirica(assenti, kmax=10):
    """assenti: array di conteggi giornalieri (qualsiasi forma)."""
    a = np.asarray(assenti).ravel()
    return np.array([(a >= k).mean() for k in range(kmax + 1)])


def indice_dispersione(assenti):
    a = np.asarray(assenti).ravel()
    return a.var(ddof=1) / a.mean()


def wilson(successi, n, conf=0.95):
    z = stats.norm.ppf(1 - (1 - conf) / 2)
    ph = successi / n
    den = 1 + z ** 2 / n
    centro = (ph + z ** 2 / (2 * n)) / den
    semi = z * np.sqrt(ph * (1 - ph) / n + z ** 2 / (4 * n ** 2)) / den
    return centro - semi, centro + semi


def copertura_annua(giorni_ok_anno, giorni_anno, livello=0.95):
    """Quota di giorni coperti con IC calcolato sulla variabilità FRA ANNI.

    I giorni dello stesso anno non sono indipendenti (episodi di malattia di
    più giorni, ondata influenzale annua, ferie concentrate): l'IC di Wilson
    sui giorni sarebbe troppo stretto. Gli anni simulati invece sono
    indipendenti, quindi si usa la media delle quote annue con IC t di Student.
    Si riporta anche l'IC di Wilson sui giorni, solo per confronto."""
    q = np.asarray(giorni_ok_anno, dtype=float) / giorni_anno
    R = len(q)
    m, se = q.mean(), q.std(ddof=1) / np.sqrt(R)
    t = stats.t.ppf(0.5 + livello / 2, R - 1)
    tot_ok, tot = q.sum() * giorni_anno, R * giorni_anno
    return {"stima": float(m), "ic95": (float(m - t * se), float(m + t * se)),
            "sd_annua": float(q.std(ddof=1)),
            "ic95_wilson_giorni": wilson(tot_ok, tot)}


def test_copertura(giorni_ok, giorni_tot, p0=0.95):
    """Test unilaterale esatto (binomiale)
    H0: P(giorno coperto) >= p0   contro   H1: P(giorno coperto) < p0.
    Restituisce stima, IC di Wilson e p-value."""
    pval = stats.binomtest(int(giorni_ok), int(giorni_tot), p0, alternative="less").pvalue
    lo, hi = wilson(giorni_ok, giorni_tot)
    return {"stima": giorni_ok / giorni_tot, "ic95": (lo, hi), "p_value": pval}
