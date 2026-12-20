"""
Verifica dell'ipotesi di "lavoro frazionabile".

Il massimo flusso usato nella simulazione permette a un operaio di dividere la
giornata fra più ruoli in qualunque proporzione: è il caso più OTTIMISTICO.
Qui, su un campione di giorni, si risolve lo stesso problema con assegnazioni
intere (Programmazione Lineare Intera, HiGHS):

* mezze giornate: ogni operaio lavora al massimo in 2 ruoli, 4 h ciascuno
  (ipotesi realistica);
* giornata intera: ogni operaio fa un solo ruolo per tutto il giorno
  (caso PESSIMISTICO).

Il confronto dà la "forbice" entro cui sta la scopertura vera.
"""
import numpy as np
from scipy.optimize import milp, LinearConstraint, Bounds


def _copertura_intera(cap, masks, dom, blocchi):
    """Max ore coperte con ogni lavoratore diviso in `blocchi` blocchi uguali,
    ciascuno assegnato a un solo ruolo. cap (W,), masks (W,), dom (K,)."""
    K = len(dom)
    w_ok = np.nonzero(cap > 1e-9)[0]
    archi = [(w, b, r) for w in w_ok for b in range(blocchi) for r in range(K) if masks[w] >> r & 1]
    nx = len(archi)
    n = nx + K                                   # x_(w,b,r) binarie + c_r continue
    c = np.zeros(n); c[nx:] = -1                 # massimizzare sum c_r
    righe, lo, hi = [], [], []
    # ogni blocco al più a un ruolo
    idx = {}
    for i, (w, b, r) in enumerate(archi):
        idx.setdefault((w, b), []).append(i)
    for lst in idx.values():
        row = np.zeros(n); row[lst] = 1
        righe.append(row); lo.append(0); hi.append(1)
    # c_r <= ore assegnate al ruolo r
    for r in range(K):
        row = np.zeros(n); row[nx + r] = 1
        for i, (w, b, rr) in enumerate(archi):
            if rr == r:
                row[i] = -cap[w] / blocchi
        righe.append(row); lo.append(-np.inf); hi.append(0)
    lb = np.zeros(n); ub = np.r_[np.ones(nx), dom]
    integ = np.r_[np.ones(nx), np.zeros(K)]
    res = milp(c, constraints=LinearConstraint(np.array(righe), lo, hi),
               bounds=Bounds(lb, ub), integrality=integ)
    return -res.fun


def forbice(scen, campione=1500, seed=5):
    """Usa scen.ultimo (impostato da valuta(..., dettagli=True))."""
    cap, masks = scen.ultimo["cap"], scen.ultimo["masks"]
    R, D, W = cap.shape
    rng = np.random.default_rng(seed)
    rr = rng.integers(0, R, campione)
    dd = rng.integers(0, D, campione)
    out = {"frazionaria": [], "mezze_giornate": [], "giornata_intera": []}
    for r, d in zip(rr, dd):
        dom = scen.domanda[d]
        cp, mk = cap[r, d], masks[r]
        out["frazionaria"].append(_taglio_minimo(cp, mk, dom))
        out["mezze_giornate"].append(_copertura_intera(cp, mk, dom, 2))
        out["giornata_intera"].append(_copertura_intera(cp, mk, dom, 1))
    tot = np.array([scen.domanda[d].sum() for d in dd])
    return {k: float(np.mean(np.maximum(tot - np.array(v), 0))) for k, v in out.items()}


def _taglio_minimo(cap, masks, dom):
    K = len(dom)
    best = np.inf
    for S in range(2 ** K):
        serve = (masks & S) != 0
        fuori = sum(dom[k] for k in range(K) if not S >> k & 1)
        best = min(best, fuori + cap[serve].sum())
    return best
