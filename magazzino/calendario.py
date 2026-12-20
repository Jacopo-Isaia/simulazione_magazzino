"""Calendario lavorativo (lunedì-venerdì, festività nazionali italiane)."""
import datetime as dt
import numpy as np


def pasquetta(anno: int) -> dt.date:
    """Lunedì dell'Angelo (algoritmo di Gauss/Meeus per la Pasqua)."""
    a = anno % 19
    b, c = divmod(anno, 100)
    d, e = divmod(b, 4)
    f = (b + 8) // 25
    g = (b - f + 1) // 3
    h = (19 * a + b - d - g + 15) % 30
    i, k = divmod(c, 4)
    l = (32 + 2 * e + 2 * i - h - k) % 7
    m = (a + 11 * h + 22 * l) // 451
    mese = (h + l - 7 * m + 114) // 31
    giorno = (h + l - 7 * m + 114) % 31 + 1
    return dt.date(anno, mese, giorno) + dt.timedelta(days=1)


def festivita(anno: int) -> set:
    fisse = [(1, 1), (1, 6), (4, 25), (5, 1), (6, 2), (8, 15),
             (10, 4),  # San Francesco, di nuovo festività nazionale dal 2026
             (11, 1), (12, 8), (12, 25), (12, 26)]
    s = {dt.date(anno, m, g) for m, g in fisse}
    s.add(pasquetta(anno))
    return s


class Calendario:
    def __init__(self, anno: int):
        self.anno = anno
        fest = festivita(anno)
        inizio = dt.date(anno, 1, 1)
        self.giorni_solari = [inizio + dt.timedelta(days=i)
                              for i in range((dt.date(anno + 1, 1, 1) - inizio).days)]
        self.lavorativi = [g for g in self.giorni_solari
                           if g.weekday() < 5 and g not in fest]
        self.D = len(self.lavorativi)
        self.mese = np.array([g.month for g in self.lavorativi])
        # indice del giorno lavorativo nel vettore dei giorni solari
        idx = {g: i for i, g in enumerate(self.giorni_solari)}
        self.idx_solare = np.array([idx[g] for g in self.lavorativi])
        self.giorni_per_mese = np.array([(self.mese == m).sum() for m in range(1, 13)])

    def indici_tra(self, da: dt.date, a: dt.date) -> np.ndarray:
        return np.array([i for i, g in enumerate(self.lavorativi) if da <= g <= a])
