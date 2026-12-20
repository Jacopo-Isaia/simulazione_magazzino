"""
Simulazione Monte Carlo della copertura giornaliera del magazzino.

Per ogni anno simulato e ogni giorno lavorativo:
  1. si estraggono gli assenti (programmati + imprevisti);
  2. si calcola quante ore di lavoro i presenti riescono a coprire
     rispettando le competenze (chi sa fare cosa).

Il punto 2 è un problema di MASSIMO FLUSSO su un grafo bipartito
lavoratori -> ruoli (sorgente -> lavoratore: ore disponibili;
lavoratore -> ruolo: solo se ha la competenza; ruolo -> pozzo: fabbisogno).
Con pochi ruoli il massimo flusso si calcola in forma chiusa grazie al
teorema MAX-FLOW / MIN-CUT: per ogni sottoinsieme S di ruoli il taglio vale

    cut(S) = sum_{r non in S} fabbisogno_r + sum_{w : w sa fare almeno un ruolo di S} ore_w

e il massimo flusso è il minimo dei tagli (2^5 = 32 sottoinsiemi). Il calcolo
diventa così vettoriale su tutti i giorni e tutti gli anni simulati.

La scopertura del giorno = fabbisogno totale - massimo flusso.
Si calcola due volte: con le sole ore ordinarie e con in più lo straordinario
(max 2 h/giorno per chi è presente; supplementare 1 h per i part-time).
La differenza è lo straordinario minimo necessario.
"""
import numpy as np
from . import parametri as P
from .calendario import Calendario
from .assenze import assenze_programmate, assenze_impreviste, recupera_ferie

NOMI_RUOLI = list(P.RUOLI)
K = len(NOMI_RUOLI)
DOMANDA_BASE = np.array([P.RUOLI[r] for r in NOMI_RUOLI], dtype=float)

# sottoinsiemi di ruoli ordinati per cardinalità (argmin -> taglio più piccolo)
SUBSETS = sorted(range(2 ** K), key=lambda s: (bin(s).count("1"), s))
SUBSETS = np.array(SUBSETS)
IN_S = ((SUBSETS[:, None] >> np.arange(K)[None, :]) & 1).astype(bool)   # (32, K)

MASK_INTERINALI = sum(1 << NOMI_RUOLI.index(r) for r in P.RUOLI_INTERINALI)

POOL_FT, POOL_PT, POOL_INT = 34, 10, 12
# indici dei lavoratori negli array delle assenze (intervalli disgiunti)
I_CAPO = POOL_FT + POOL_PT
I_VICE = I_CAPO + 1
I_INT0 = I_CAPO + 2
K_RETR = NOMI_RUOLI.index(P.RUOLO_ABILITATO)
MASK_CAPO = (2 ** K - 1) & ~(1 << K_RETR)


def sequenza_ruoli(n, base=None):
    """Ruolo principale dei primi n operai: i primi coincidono con l'organico
    base, i successivi sono assegnati in proporzione al fabbisogno (d'Hondt)."""
    cont = np.zeros(K)
    seq = []
    if base is not None:
        for k, c in enumerate(base.astype(int)):
            seq += [k] * c
            cont[k] += c
    while len(seq) < n:
        k = int(np.argmax(DOMANDA_BASE / (cont + 1)))
        seq.append(k)
        cont[k] += 1
    return np.array(seq[:n])


class Scenario:
    """Estrazioni casuali condivise fra tutte le opzioni (numeri casuali comuni):
    le differenze fra opzioni non dipendono dal caso ma solo dall'organizzazione."""

    def __init__(self, R=400, seed=2027, p_imprevisti=P.P_IMPREVISTI,
                 aumento_picco=P.AUMENTO_PICCO, polivalenza=P.POLIVALENZA,
                 fattori_mese=None, recupero_ferie=True):
        self.R = R
        self.cal = cal = Calendario(P.ANNO)
        rng = np.random.default_rng(seed)
        self.p_imprevisti = p_imprevisti
        self.aumento_picco = aumento_picco

        W = I_INT0 + POOL_INT
        self.sick = assenze_impreviste(rng, cal, R, W, p_imprevisti)
        nprog = I_INT0                       # dipendenti + capo + vice
        self.prog = {}
        for sg in (False, True):
            pr = assenze_programmate(rng, cal, R, nprog, scaglionate=sg)
            if recupero_ferie:
                pr = recupera_ferie(rng, cal, pr, self.sick[:, :, :nprog], scaglionate=sg)
            self.prog[sg] = pr

        # competenze: ruolo principale + eventuale secondo ruolo.
        # Il secondo ruolo casuale non è mai il retrattile (serve un'abilitazione);
        # le riserve abilitate sono scelte dall'azienda fra gli operai di base.
        prim_ft = sequenza_ruoli(POOL_FT, DOMANDA_BASE)
        prim_pt = sequenza_ruoli(POOL_PT)
        prim = np.concatenate([prim_ft, prim_pt])
        n = len(prim)
        altri = [k for k in range(K) if k != K_RETR]
        seconda = np.zeros((R, n), dtype=int)
        for j, pk in enumerate(prim):
            scelte = [k for k in altri if k != pk]
            seconda[:, j] = rng.choice(scelte, R)
        ha_seconda = rng.random((R, n)) < polivalenza
        self.mask = (1 << prim)[None, :] | np.where(ha_seconda, 1 << seconda, 0)
        riserve = [j for j in range(22) if prim[j] != K_RETR][:P.RISERVE_RETRATTILE]
        self.mask[:, riserve] |= 1 << K_RETR

        # rientro della stessa persona già formata (interinali)
        self.u_rientro = rng.random((R, POOL_INT, 12))

        picco = np.isin(cal.mese, P.MESI_PICCO)
        fatt = np.where(picco, 1 + aumento_picco, 1.0)
        fm = P.FATTORI_MESE if fattori_mese is None else fattori_mese
        fatt = fatt * np.array([fm.get(int(m), 1.0) for m in cal.mese])
        self.domanda = DOMANDA_BASE[None, :] * fatt[:, None] * P.ORE_GIORNO   # (D, K) ore

    # ------------------------------------------------------------------
    def _maxflow(self, cap, masks):
        """cap (R, D, W) ore; masks (R, W) bitmask competenze -> (flusso, argmin S)."""
        serve = (masks[:, :, None] & SUBSETS[None, None, :]) != 0            # (R, W, 32)
        cap_tagli = np.einsum("rdw,rws->rds", cap, serve.astype(np.float32), optimize=True)
        dom_fuori = self.domanda @ (~IN_S).T.astype(float)                   # (D, 32)
        tagli = cap_tagli + dom_fuori[None, :, :]
        return tagli.min(axis=2), tagli.argmin(axis=2)

    def valuta(self, op: P.Opzione, dettagli=False):
        R, cal, D = self.R, self.cal, self.cal.D
        nf, npt = op.operai_ft, op.part_time
        assert nf <= POOL_FT and npt <= POOL_PT
        prog = self.prog[op.ferie_scaglionate]

        # --- presenze dei dipendenti
        i_ft = np.arange(nf)
        i_pt = POOL_FT + np.arange(npt)
        idx = np.concatenate([i_ft, i_pt])
        pres = ~(prog[:, :, idx] | self.sick[:, :, idx])                    # (R, D, nf+npt)
        ore = np.concatenate([np.full(nf, P.ORE_GIORNO), np.full(npt, P.PT_ORE_GIORNO)])
        ore_ot = np.concatenate([np.full(nf, P.STRAORD_MAX_GIORNO),
                                 np.full(npt, P.PT_SUPPLEMENTARE_MAX_GIORNO)])
        cap = pres * ore[None, None, :]
        cap_ot = pres * ore_ot[None, None, :]
        masks = self.mask[:, idx]

        # --- interinali
        n_int_mese = np.array([op.interinali.get(m, 0) for m in range(1, 13)])
        n_slot = int(n_int_mese.max()) if len(op.interinali) else 0
        ore_aff = np.zeros((R, D))
        inserimenti = np.zeros(R)
        giornate_int = np.zeros(R)
        if n_slot:
            assert n_slot <= POOL_INT
            attivo_mese = n_int_mese[None, :] > np.arange(n_slot)[:, None]   # (slot, 12)
            attivo = attivo_mese[:, cal.mese - 1]                             # (slot, D)
            sick_i = self.sick[:, :, I_INT0: I_INT0 + n_slot]
            prod = np.ones((R, D, n_slot))
            for s in range(n_slot):
                inizi = np.nonzero(attivo[s] & ~np.r_[False, attivo[s][:-1]])[0]
                for st in inizi:
                    mese = cal.mese[st] - 1
                    nuovo = self.u_rientro[:, s, mese] >= P.PROB_RIENTRO_STESSO_INTERINALE
                    inserimenti += nuovo
                    L = min(len(P.PRODUTTIVITA_INTERINALE), D - st)
                    prod[nuovo, st:st + L, s] = np.array(P.PRODUTTIVITA_INTERINALE[:L])
                    pres_i = ~sick_i[nuovo, st:st + L, s]
                    ore_aff[nuovo, st:st + L] += pres_i * np.array(P.ORE_AFFIANCAMENTO[:L])
            pres_i = attivo.T[None, :, :] & ~sick_i
            # l'agenzia fattura le ore lavorate: si pagano i giorni di presenza
            giornate_int = pres_i.sum(axis=(1, 2)).astype(float)
            cap_i = pres_i * prod * P.ORE_GIORNO
            # l'affiancamento sottrae ore agli operai esperti (non ai carrellisti puri)
            tutor = (masks != 1 << K_RETR)
            tutor[:, nf:] = False
            cap_tutor = (cap * tutor[:, None, :]).sum(axis=2)
            f = np.clip(1 - ore_aff / np.maximum(cap_tutor, 1e-9), 0, 1)
            cap = np.where(tutor[:, None, :], cap * f[:, :, None], cap)
            cap = np.concatenate([cap, cap_i], axis=2)
            cap_ot = np.concatenate([cap_ot, np.zeros_like(cap_i)], axis=2)
            masks = np.concatenate([masks, np.full((R, n_slot), MASK_INTERINALI)], axis=1)

        # capo: contributo produttivo ridotto quando è presente (nessuno straordinario)
        pres_c = ~(prog[:, :, I_CAPO] | self.sick[:, :, I_CAPO])
        cap = np.concatenate([cap, (pres_c * P.ORE_GIORNO * P.PRODUTTIVITA_CAPO)[:, :, None]], axis=2)
        cap_ot = np.concatenate([cap_ot, np.zeros((R, D, 1))], axis=2)
        masks = np.concatenate([masks, np.full((R, 1), MASK_CAPO)], axis=1)

        if dettagli:
            self.ultimo = {"cap": cap, "masks": masks}
        tot = self.domanda.sum(axis=1)[None, :]
        f0, arg0 = self._maxflow(cap.astype(np.float32), masks)
        # ore perse SOLO perché le competenze non sono sovrapponibili:
        # le ore ci sarebbero, ma non le sa fare chi è presente
        mismatch = np.maximum(np.minimum(cap.sum(axis=2), tot) - f0, 0)
        f1, arg1 = self._maxflow((cap + cap_ot).astype(np.float32), masks)
        sc0 = np.maximum(tot - f0, 0)          # ore scoperte senza straordinario
        sc1 = np.maximum(tot - f1, 0)          # ore scoperte anche con straordinario
        ot = sc0 - sc1                         # straordinario necessario

        # ripartizione dello straordinario fra i presenti (proporzionale alla disponibilità)
        cap_ot_dip = cap_ot[:, :, :nf + npt]
        quota = cap_ot_dip / np.maximum(cap_ot_dip.sum(axis=2, keepdims=True), 1e-9)
        ot_lav = (quota * ot[:, :, None]).sum(axis=1)                         # (R, nf+npt)
        ot_ft = ot_lav[:, :nf]

        # ruoli collo di bottiglia: nei giorni in cui il taglio minimo NON è
        # "tutti i ruoli" la scopertura dipende dalle competenze, non dal numero
        coll = np.zeros(K)
        spec = (sc0 > 0.5) & (IN_S[arg0].sum(axis=2) < K)
        if spec.any():
            coll = IN_S[arg0[spec]].sum(axis=0) / spec.sum()

        # supervisione: capo (+ vice)
        ic, iv = I_CAPO, I_VICE
        capo_ass = prog[:, :, ic] | self.sick[:, :, ic]
        # capo e vice non vanno in ferie insieme: le ferie del vice sono quelle
        # del capo spostate di 3 settimane; la malattia resta indipendente
        vice_ass = np.roll(prog[:, :, ic], 15, axis=1) | self.sick[:, :, iv]
        senza_sup = capo_ass & vice_ass if op.vice_capo else capo_ass
        capo_assente = capo_ass.sum(axis=1)

        mesi = cal.mese - 1
        def per_mese(x):   # (R, D) -> (12,) media per mese di somma annua
            out = np.zeros(12)
            np.add.at(out, mesi, x.mean(axis=0))
            return out

        ore_int = (giornate_int * P.ORE_GIORNO)
        nuovi = max(nf - 22, 0) + npt          # nuovi dipendenti da inserire (una tantum)
        costo = (nf * P.COSTO_ANNUO_FT + npt * P.COSTO_ANNUO_PT
                 + P.COSTO_ANNUO_VICE * int(op.vice_capo)
                 + nuovi * P.ORE_INSERIMENTO
                 + ot.sum(axis=1) * P.COSTO_ORA_STRAORD
                 + ore_int * P.COSTO_ORA_INTERINALE)
        persone = nf + npt + 1 + int(op.vice_capo) + inserimenti
        n_dip = nf + npt + 1 + int(op.vice_capo)
        presenti = (pres[:, :, :nf].sum(axis=2) + 0.5 * pres[:, :, nf:].sum(axis=2))

        return {
            "opzione": op.nome,
            "descrizione": op.descrizione,
            "operai_ft": nf, "part_time": npt,
            "interinali_max_mese": n_slot,
            "interinali_mesi": {m: n for m, n in op.interinali.items() if n},
            "presenti_medi_eq": presenti.mean(),
            "giorni_sotto_organico": (sc0 > 0.5).sum(axis=1),       # senza straordinario
            "ore_straordinario": ot.sum(axis=1),
            "straord_medio_ft": ot_ft.mean(axis=1),
            "quota_ft_oltre_limite": (ot_ft > P.LIMITE_STRAORD_ANNUO).mean(axis=1),
            "quota_ft_oltre_250h": (ot_ft > P.LIMITE_STRAORD_LEGALE).mean(axis=1),
            "straord_max_ft": ot_ft.max(axis=1) if nf else np.zeros(R),
            "ore_scoperte": sc1.sum(axis=1),
            "giorni_scoperti": (sc1 > 0.5).sum(axis=1),
            "giorni_buco_grave": (sc1 >= P.ORE_GIORNO).sum(axis=1),   # manca >= 1 persona
            "inserimenti_interinali": inserimenti,
            "giornate_interinali": giornate_int,
            "ore_affiancamento": ore_aff.sum(axis=1),
            "giorni_senza_supervisore": senza_sup.sum(axis=1),
            "giorni_capo_assente": capo_assente,
            "ore_perse_competenze": mismatch.sum(axis=1),
            "giorni_limite_competenze": spec.sum(axis=1),
            "costo_indice": costo,
            "persone_gestite": persone,
            "rispetta_contingentamento": n_slot <= P.LIMITE_CONTINGENTAMENTO * n_dip,
            "collo_bottiglia": dict(zip(NOMI_RUOLI, coll)),
            "mese_sotto_organico_ore": per_mese(sc0),
            "mese_straordinario": per_mese(ot),
            "mese_scoperte": per_mese(sc1),
            "mese_presenti": np.array([presenti[:, mesi == m].mean() for m in range(12)]),
            "presenti_giornalieri": presenti,
        }
