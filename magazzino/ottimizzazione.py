"""
Modello di Programmazione Lineare Intera per dimensionare il mix di personale.

Variabili (intere salvo lo straordinario)
  x      operai a tempo pieno AGGIUNTIVI rispetto ai 22 attuali
  p      part-time al 50%
  y_m    interinali in servizio nel mese m (m = 1..12)
  s_m    nuovi inserimenti di interinali nel mese m  (s_m >= y_m - y_{m-1})
  o_m    ore di straordinario nel mese m (continua)

Obiettivo: minimizzare il costo annuo aggiuntivo (indice: 1 = un'ora lavorata
da un dipendente a tempo pieno)

  min 1512 x + c_PT p + sum_m [ c_INT * h_m * y_m + c_OT * o_m ]

Vincoli
  copertura   (22+x)*a_m + c_m + p*a_m/2 + h_m*y_m - L*(1-r)*s_m + o_m >= F_m*(1+mu)  per ogni m
  straord.    o_m <= 2*g_m*pi_m*(22+x) + 1,2*g_m*pi_m*p                        per ogni m
  annuo       sum_m o_m <= 165 * (22+x)          (CCNL Logistica art. 13 c.1)
  contingent. y_m <= 0.41 * (organico a tempo indeterminato)   (CCNL art. 58 c.6)  per ogni m
  avvio       s_m >= y_m - y_{m-1}

a_m = ore ordinarie medie disponibili per operaio nel mese (dalla simulazione)
c_m = ore di produzione del capo nel mese (15% di un operaio nei giorni di presenza)
h_m = ore medie effettivamente lavorate da un interinale nel mese
L   = ore perse per ogni nuovo inserimento (curva di apprendimento + tutor)
mu  = maggiorazione per le ore perse a causa delle competenze non sovrapponibili

Il modello lavora sui VALORI ATTESI mensili: indica il mix più economico
"in media". La simulazione Monte Carlo verifica poi come quel mix si comporta
giorno per giorno, con la variabilità vera delle assenze.
"""
import numpy as np
from scipy.optimize import milp, linprog, LinearConstraint, Bounds
from . import parametri as P

BASE_FT = 22


def dati_mensili(scen, mismatch_quota, scaglionate=False):
    cal = scen.cal
    g = cal.giorni_per_mese.astype(float)
    pres = ~(scen.prog[scaglionate][:, :, :BASE_FT] | scen.sick[:, :, :BASE_FT])
    pi = np.array([pres[:, cal.mese == m + 1, :].mean() for m in range(12)])
    from .simulazione import I_INT0
    sick_i = scen.sick[:, :, I_INT0:]
    pi_int = np.array([1 - sick_i[:, cal.mese == m + 1, :].mean() for m in range(12)])
    F = np.array([scen.domanda[cal.mese == m + 1].sum() for m in range(12)])
    from .simulazione import I_CAPO
    pc = ~(scen.prog[scaglionate][:, :, I_CAPO] | scen.sick[:, :, I_CAPO])
    capo = np.array([pc[:, cal.mese == m + 1].mean() for m in range(12)]) * g * P.ORE_GIORNO * P.PRODUTTIVITA_CAPO
    a = pi * g * P.ORE_GIORNO
    h = pi_int * g * P.ORE_GIORNO
    L = (P.ORE_GIORNO * sum(1 - np.array(P.PRODUTTIVITA_INTERINALE))
         + sum(P.ORE_AFFIANCAMENTO))
    return dict(g=g, pi=pi, a=a, h=h, capo=capo, F=F * (1 + mismatch_quota), L=L)


def risolvi(d, ot_annuo=P.LIMITE_STRAORD_ANNUO, fissa=None, rilassato=False, contingentamento=True):
    """fissa: dict con eventuali valori imposti, es. {'p': 5, 'x': 0, 'y': 0}."""
    fissa = fissa or {}
    # ordine variabili: x, p, y1..y12, s1..s12, o1..o12
    n = 2 + 36
    ix, ip = 0, 1
    iy = lambda m: 2 + m
    is_ = lambda m: 14 + m
    io = lambda m: 26 + m
    c = np.zeros(n)
    c[ix] = P.COSTO_ANNUO_FT + P.ORE_INSERIMENTO     # + inserimento una tantum
    c[ip] = P.COSTO_ANNUO_PT + P.ORE_INSERIMENTO
    for m in range(12):
        c[iy(m)] = P.COSTO_ORA_INTERINALE * d["h"][m]
        c[io(m)] = P.COSTO_ORA_STRAORD

    A, lo, hi, nomi = [], [], [], []
    r = P.PROB_RIENTRO_STESSO_INTERINALE
    for m in range(12):
        row = np.zeros(n)
        row[ix] = d["a"][m]; row[ip] = d["a"][m] / 2
        row[iy(m)] = d["h"][m]; row[is_(m)] = -d["L"] * (1 - r); row[io(m)] = 1
        A.append(row); lo.append(d["F"][m] - BASE_FT * d["a"][m] - d["capo"][m]); hi.append(np.inf)
        nomi.append(f"copertura_{m+1}")
    for m in range(12):
        row = np.zeros(n)
        gp = d["g"][m] * d["pi"][m]
        row[io(m)] = 1; row[ix] = -P.STRAORD_MAX_GIORNO * gp
        row[ip] = -P.PT_SUPPLEMENTARE_MAX_GIORNO * gp
        A.append(row); lo.append(-np.inf); hi.append(P.STRAORD_MAX_GIORNO * gp * BASE_FT)
        nomi.append(f"straord_mese_{m+1}")
    row = np.zeros(n)
    for m in range(12):
        row[io(m)] = 1
    row[ix] = -ot_annuo
    A.append(row); lo.append(-np.inf); hi.append(ot_annuo * BASE_FT); nomi.append("straord_annuo")
    for m in range(12 if contingentamento else 0):
        row = np.zeros(n)
        row[iy(m)] = 1; row[ix] = -P.LIMITE_CONTINGENTAMENTO; row[ip] = -P.LIMITE_CONTINGENTAMENTO
        A.append(row); lo.append(-np.inf); hi.append(P.LIMITE_CONTINGENTAMENTO * (BASE_FT + 2))  # + capo e vice
        nomi.append(f"contingentamento_{m+1}")
    for m in range(12):
        row = np.zeros(n)
        row[is_(m)] = 1; row[iy(m)] = -1
        if m > 0:
            row[iy(m - 1)] = 1
        A.append(row); lo.append(0); hi.append(np.inf); nomi.append(f"avvio_{m+1}")

    lb = np.zeros(n); ub = np.full(n, np.inf)
    ub[ix] = 12; ub[ip] = 10
    for m in range(12):
        ub[iy(m)] = 12
    if "x" in fissa: lb[ix] = ub[ix] = fissa["x"]
    if "p" in fissa: lb[ip] = ub[ip] = fissa["p"]
    if "y" in fissa:
        for m in range(12):
            lb[iy(m)] = ub[iy(m)] = fissa["y"]
    if "mesi_int" in fissa:   # interinali ammessi solo in certi mesi
        for m in range(12):
            if m + 1 not in fissa["mesi_int"]:
                ub[iy(m)] = 0

    A = np.array(A); lo = np.array(lo); hi = np.array(hi)
    integr = np.zeros(n)
    if not rilassato:
        integr[:26] = 1
    res = milp(c, constraints=LinearConstraint(A, lo, hi), bounds=Bounds(lb, ub),
               integrality=integr)
    if not res.success:
        return None
    v = res.x
    out = dict(costo=res.fun, x=int(round(v[ix])), p=int(round(v[ip])),
               y={m + 1: int(round(v[iy(m)])) for m in range(12)},
               o=np.array([v[io(m)] for m in range(12)]), stato=res.message)
    if rilassato:
        out["x"], out["p"] = v[ix], v[ip]
    return out


def prezzi_ombra(d, ot_annuo=P.LIMITE_STRAORD_ANNUO, fissa=None):
    """Variabili duali dei vincoli di copertura nel problema rilassato:
    costo marginale di UN'ORA in più di fabbisogno in ciascun mese."""
    # risolviamo il rilassamento continuo con linprog (HiGHS) per avere i duali
    fissa = fissa or {}
    n = 38
    sol = risolvi(d, ot_annuo, fissa, rilassato=True)
    if sol is None:
        return None
    # ricostruzione in forma A_ub x <= b_ub per linprog
    c = np.zeros(n)
    c[0] = P.COSTO_ANNUO_FT + P.ORE_INSERIMENTO; c[1] = P.COSTO_ANNUO_PT + P.ORE_INSERIMENTO
    for m in range(12):
        c[2 + m] = P.COSTO_ORA_INTERINALE * d["h"][m]; c[26 + m] = P.COSTO_ORA_STRAORD
    Aub, bub = [], []
    r = P.PROB_RIENTRO_STESSO_INTERINALE
    for m in range(12):
        row = np.zeros(n)
        row[0] = d["a"][m]; row[1] = d["a"][m] / 2; row[2 + m] = d["h"][m]
        row[14 + m] = -d["L"] * (1 - r); row[26 + m] = 1
        Aub.append(-row); bub.append(-(d["F"][m] - BASE_FT * d["a"][m]))
    for m in range(12):
        row = np.zeros(n); gp = d["g"][m] * d["pi"][m]
        row[26 + m] = 1; row[0] = -P.STRAORD_MAX_GIORNO * gp; row[1] = -P.PT_SUPPLEMENTARE_MAX_GIORNO * gp
        Aub.append(row); bub.append(P.STRAORD_MAX_GIORNO * gp * BASE_FT)
    row = np.zeros(n); row[26:38] = 1; row[0] = -ot_annuo
    Aub.append(row); bub.append(ot_annuo * BASE_FT)
    for m in range(12):
        row = np.zeros(n); row[2 + m] = 1; row[0] = row[1] = -P.LIMITE_CONTINGENTAMENTO
        Aub.append(row); bub.append(P.LIMITE_CONTINGENTAMENTO * (BASE_FT + 2))
    for m in range(12):
        row = np.zeros(n); row[14 + m] = -1; row[2 + m] = 1
        if m > 0: row[2 + m - 1] = -1
        Aub.append(row); bub.append(0)
    bounds = [(0, 12), (0, 10)] + [(0, 12)] * 12 + [(0, None)] * 24
    for k, i in (("x", 0), ("p", 1)):
        if k in fissa: bounds[i] = (fissa[k], fissa[k])
    if "y" in fissa:
        for m in range(12): bounds[2 + m] = (fissa["y"], fissa["y"])
    res = linprog(c, A_ub=np.array(Aub), b_ub=np.array(bub), bounds=bounds, method="highs")
    return -res.ineqlin.marginals[:12]
