"""Ödev 8: adalet denetimi yardımcıları.

Kararlar "yumuşak" tutulur: q_i ∈ [0, 1], i kişisinin yüksek risk (ret) olarak işaretlenme olasılığıdır.
Belirlenimci eşiklerde q ∈ {0, 1}; rastgeleleştirilmiş politikalarda (eşitlenmiş olasılıklar) arada bir
değer alır. Karışıklık sayıları beklenen değer olarak hesaplanır (TP = Σ q·y, ...), böylece rastgele
politikalar da aynı formüllerle ve rastgele tohum gürültüsü olmadan ölçülür.

Pozitif sınıf = temerrüt (y = 1). "Yüksek risk" = q = 1 (kredi reddi / limit kısma).
"""
from __future__ import annotations

from itertools import permutations

import numpy as np

METRICS = ["yüksek_risk_oranı", "TPR", "FPR", "FNR", "PPV", "NPV", "doğruluk", "taban_oranı"]


# ---------------------------------------------------------------- ölçütler
def confusion(q, y, w=None):
    """Beklenen karışıklık sayıları. w: (B, n) önyükleme ağırlıkları ya da None."""
    q = np.asarray(q, float)
    y = np.asarray(y, float)
    if w is None:
        w = np.ones((1, len(y)))
    tp = w @ (q * y)
    fp = w @ (q * (1 - y))
    fn = w @ ((1 - q) * y)
    tn = w @ ((1 - q) * (1 - y))
    return tp, fp, fn, tn


def rates(tp, fp, fn, tn):
    n = tp + fp + fn + tn
    with np.errstate(invalid="ignore", divide="ignore"):
        return {
            "yüksek_risk_oranı": (tp + fp) / n,
            "TPR": tp / (tp + fn),
            "FPR": fp / (fp + tn),
            "FNR": fn / (tp + fn),
            "PPV": tp / (tp + fp),
            "NPV": tn / (tn + fn),
            "doğruluk": (tp + tn) / n,
            "taban_oranı": (tp + fn) / n,
        }


def group_metrics(q, y, g, groups, w_by_group=None):
    """Grup başına ölçütler. w_by_group[k]: (B, n_k) ağırlıklar (önyükleme) ya da None."""
    out = {}
    for k in groups:
        m = g == k
        w = None if w_by_group is None else w_by_group[k]
        out[k] = rates(*confusion(q[m], y[m], w))
    return out


def ece(p, y, edges, w=None):
    """Beklenen kalibrasyon hatası (sabit kenarlı eş-frekans kutular)."""
    p = np.asarray(p, float)
    y = np.asarray(y, float)
    b = np.clip(np.searchsorted(edges, p, side="right") - 1, 0, len(edges) - 2)
    if w is None:
        w = np.ones((1, len(p)))
    onehot = np.zeros((len(p), len(edges) - 1))
    onehot[np.arange(len(p)), b] = 1
    cnt = w @ onehot
    sp = w @ (onehot * p[:, None])
    sy = w @ (onehot * y[:, None])
    with np.errstate(invalid="ignore", divide="ignore"):
        gap = np.abs(sp - sy) / np.maximum(cnt, 1e-12)
    return (gap * cnt).sum(1) / cnt.sum(1)


def reliability(p, y, n_bins=10):
    edges = np.quantile(p, np.linspace(0, 1, n_bins + 1))
    edges[0], edges[-1] = 0.0, 1.0
    b = np.clip(np.searchsorted(edges, p, side="right") - 1, 0, n_bins - 1)
    rows = []
    for i in range(n_bins):
        m = b == i
        if m.any():
            rows.append((i, int(m.sum()), float(p[m].mean()), float(y[m].mean())))
    return rows, edges


def boot_weights(n, B, rng):
    """(B, n) çok terimli önyükleme ağırlıkları."""
    idx = rng.integers(0, n, size=(B, n))
    w = np.zeros((B, n))
    np.add.at(w, (np.repeat(np.arange(B), n), idx.ravel()), 1.0)
    return w


# ---------------------------------------------------------------- Chouldechova
def fpr_identity(p, ppv, fnr):
    """Chouldechova (2017): FPR = p/(1−p) · (1−PPV)/PPV · (1−FNR)."""
    with np.errstate(invalid="ignore", divide="ignore"):
        return p / (1 - p) * (1 - ppv) / ppv * (1 - fnr)


def shapley_decomposition(a, b):
    """ΔFPR = F(b) − F(a)'yı (p, PPV, FNR) etkenlerine Shapley ile ayırır (6 sıranın ortalaması).
    a, b: (p, ppv, fnr) demetleri (dizi olabilir). Dönüş: {etken: katkı}."""
    names = ["taban_oranı", "PPV", "FNR"]
    contrib = {k: 0.0 for k in names}
    orders = list(permutations(range(3)))
    for order in orders:
        cur = list(a)
        prev = fpr_identity(*cur)
        for i in order:
            cur[i] = b[i]
            new = fpr_identity(*cur)
            contrib[names[i]] = contrib[names[i]] + (new - prev) / len(orders)
            prev = new
    return contrib


# ---------------------------------------------------------------- son işlem politikaları
def thr_for_rate(s, rate):
    """s ≥ t olanların oranı ≈ rate olacak eşik."""
    return float(np.quantile(s, 1 - rate))


def roc_points(s, y):
    """s ≥ θ kuralının (FPR, TPR, θ) noktaları; (0,0) ve (1,1) dahil."""
    order = np.argsort(-s, kind="stable")
    s_sorted, y_sorted = s[order], y[order]
    tps = np.cumsum(y_sorted)
    fps = np.cumsum(1 - y_sorted)
    last = np.r_[np.where(np.diff(s_sorted) != 0)[0], len(s) - 1]
    P, N = y.sum(), len(y) - y.sum()
    fpr = np.r_[0.0, fps[last] / N]
    tpr = np.r_[0.0, tps[last] / P]
    thr = np.r_[np.inf, s_sorted[last]]
    return fpr, tpr, thr


def upper_hull(fpr, tpr, thr):
    pts = sorted(zip(fpr, tpr, thr), key=lambda t: (t[0], t[1]))
    # aynı FPR'de yalnızca en yüksek TPR'yi tut (np.interp için x kesin artan olmalı)
    pts = [p for i, p in enumerate(pts) if i == len(pts) - 1 or pts[i + 1][0] != p[0]]
    hull = []
    for p in pts:
        while len(hull) >= 2:
            (x1, y1, _), (x2, y2, _) = hull[-2], hull[-1]
            if (x2 - x1) * (p[1] - y1) - (y2 - y1) * (p[0] - x1) >= 0:
                hull.pop()
            else:
                break
        hull.append(p)
    return np.array([h[0] for h in hull]), np.array([h[1] for h in hull]), np.array([h[2] for h in hull])


class Policy:
    """Grup başına karar kuralı. decide(s, g) → q (işaretlenme olasılığı)."""

    def __init__(self, name, family, rules, info=None, score_map=None):
        self.name, self.family, self.rules, self.info = name, family, rules, info or {}
        self.score_map = score_map            # grup başına puan dönüşümü (kalibrasyon) ya da None

    def scores(self, s, g):
        if self.score_map is None:
            return s
        out = np.empty_like(s, dtype=float)
        for k, f in self.score_map.items():
            out[g == k] = f(s[g == k])
        return out

    def decide(self, s, g):
        z = self.scores(s, g)
        q = np.zeros(len(s))
        for k, rule in self.rules.items():
            m = g == k
            q[m] = rule(z[m])
        return q


def step(t):
    return lambda s: (s >= t).astype(float)


def mix(t1, t2, lam, base=None, w=1.0):
    """λ·1[s≥t1] + (1−λ)·1[s≥t2]; ardından w ile karıştırılıp (1−w)·base sabit olasılık eklenir."""
    def f(s):
        q = lam * (s >= t1) + (1 - lam) * (s >= t2)
        if base is not None:
            q = w * q + (1 - w) * base
        return q.astype(float)
    return f


def overall_rate(q_by_group, n_by_group):
    tot = sum(n_by_group.values())
    return sum(q_by_group[k] * n_by_group[k] for k in q_by_group) / tot


def bisect(fun, lo, hi, target, iters=80):
    """fun artan; fun(x) = target'ı çözer."""
    for _ in range(iters):
        mid = 0.5 * (lo + hi)
        if fun(mid) < target:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def fit_policies(s, y, g, groups, rate=0.20):
    """Bütün politikalar eğitim (dev, katlama-dışı puan) kümesinde seçilir."""
    n = {k: int((g == k).sum()) for k in groups}
    S = {k: s[g == k] for k in groups}
    Y = {k: y[g == k] for k in groups}
    pols = []

    # P0: tek eşik (gruba kör)
    t = thr_for_rate(s, rate)
    pols.append(Policy("Tek eşik", "gruba kör", {k: step(t) for k in groups}, {"eşik": t}))

    # P1: bağımsızlık — her grupta aynı yüksek risk oranı
    ts = {k: thr_for_rate(S[k], rate) for k in groups}
    pols.append(Policy("Eşit ret oranı", "bağımsızlık", {k: step(ts[k]) for k in groups},
                       {f"eşik_{k}": v for k, v in ts.items()}))

    # P2: ayrışma — eşit fırsat (eşit TPR), genel oran = rate
    def thr_tpr(k, tpr):
        return float(np.quantile(S[k][Y[k] == 1], 1 - tpr))

    def rate_at(tpr):
        return overall_rate({k: float((S[k] >= thr_tpr(k, tpr)).mean()) for k in groups}, n)
    tau = bisect(rate_at, 0.0, 1.0, rate)
    ts = {k: thr_tpr(k, tau) for k in groups}
    pols.append(Policy("Eşit fırsat (TPR)", "ayrışma", {k: step(ts[k]) for k in groups},
                       {"hedef_TPR": tau, **{f"eşik_{k}": v for k, v in ts.items()}}))

    # P3: ayrışma — eşitlenmiş olasılıklar (Hardt vd., 2016), rastgeleleştirilmiş
    hulls = {k: upper_hull(*roc_points(S[k], Y[k])) for k in groups}
    base = {k: float(Y[k].mean()) for k in groups}

    def h(k, f):
        fx, ty, _ = hulls[k]
        return float(np.interp(f, fx, ty))

    def rate_eo(f):
        t = min(h(k, f) for k in groups)
        return overall_rate({k: base[k] * t + (1 - base[k]) * f for k in groups}, n)
    f_star = bisect(rate_eo, 0.0, 1.0, rate)
    t_star = min(h(k, f_star) for k in groups)
    rules, info = {}, {"ortak_FPR": f_star, "ortak_TPR": t_star}
    for k in groups:
        fx, ty, th = hulls[k]
        j = int(np.clip(np.searchsorted(fx, f_star, side="right") - 1, 0, len(fx) - 2))
        lam = (fx[j + 1] - f_star) / max(fx[j + 1] - fx[j], 1e-12)       # v_j ağırlığı
        hk = lam * ty[j] + (1 - lam) * ty[j + 1]
        w = 1.0 if hk - f_star <= 1e-12 else (t_star - f_star) / (hk - f_star)
        rules[k] = mix(th[j], th[j + 1], lam, base=f_star, w=min(max(w, 0.0), 1.0))
        info[f"karışım_{k}"] = dict(eşik1=float(th[j]), eşik2=float(th[j + 1]), lam=float(lam), w=float(w))
    pols.append(Policy("Eşitlenmiş olasılıklar", "ayrışma", rules, info))

    # P4: yeterlilik — grup içi kalibrasyon (Platt), sonra tek eşik
    from sklearn.linear_model import LogisticRegression
    maps = {}
    for k in groups:
        lr = LogisticRegression().fit(logit(S[k])[:, None], Y[k])
        a, b = float(lr.coef_[0, 0]), float(lr.intercept_[0])
        maps[k] = (lambda a, b: (lambda z: 1 / (1 + np.exp(-(a * logit(z) + b)))))(a, b)
    cal = np.empty_like(s)
    for k in groups:
        cal[g == k] = maps[k](S[k])
    t = thr_for_rate(cal, rate)
    pols.append(Policy("Grup içi kalibrasyon", "yeterlilik", {k: step(t) for k in groups},
                       {"kalibre_eşik": t}, score_map=maps))

    # P5: yeterlilik — eşit PPV (öngörüsel eşitlik), genel oran = rate
    a_k, b_k = groups[0], groups[1]
    best = None
    for qa in np.linspace(0.02, 0.6, 291):
        ta = thr_for_rate(S[a_k], qa)
        need = rate * sum(n.values()) - (S[a_k] >= ta).sum()
        qb = need / n[b_k]
        if not (0.005 < qb < 0.95):
            continue
        tb = thr_for_rate(S[b_k], qb)
        ppv_a = Y[a_k][S[a_k] >= ta].mean()
        ppv_b = Y[b_k][S[b_k] >= tb].mean()
        if best is None or abs(ppv_a - ppv_b) < best[0]:
            best = (abs(ppv_a - ppv_b), ta, tb)
    pols.append(Policy("Eşit PPV", "yeterlilik", {a_k: step(best[1]), b_k: step(best[2])},
                       {f"eşik_{a_k}": best[1], f"eşik_{b_k}": best[2], "dev_|ΔPPV|": best[0]}))
    return pols


def logit(p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))
