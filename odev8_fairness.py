"""Ödev 8 — Bir modelin adalet denetimi.

Veri ve model projenin kendisidir: UCI "Default of Credit Card Clients" ve Ödev 2'deki LightGBM.
Korunan öznitelik SEX (1 = erkek, 2 = kadın) modele hiç girmedi ("bilmeyerek adalet").
Karar bağlamı (Ödev 5–6 ile aynı): banka başvuruların en riskli %20'sini "yüksek risk" sayar (ret).

  python odev8_fairness.py --fast    # duman testi → results/odev8_fast
  python odev8_fairness.py           # tam deney  → results/odev8

Deney tasarımı
  - Politikalar EĞİTİM kümesinde (dev, 5 katlı katlama-dışı puanlar) seçilir, TEST kümesinde (holdout)
    ölçülür. Test puanları Ödev 2'nin dev'in tamamında eğitilmiş modelinden gelir.
  - Güven aralıkları: test kümesinde grup içinde tabakalı önyükleme (B = 1000), eşikler sabit.
  - Farklar hep "Kadın − Erkek".
"""
import argparse
import json
import sys
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from src.data import FEATURES, ROOT, SEED, TARGET, XLS_PATH, get_split, load_clean
from src.fairness import (METRICS, boot_weights, ece, fit_policies, fpr_identity, group_metrics, reliability,
                          shapley_decomposition)

GROUPS = ["Erkek", "Kadın"]                 # referans grup önce; farklar = Kadın − Erkek
SEX_MAP = {1: "Erkek", 2: "Kadın"}
RATE = 0.20
SHOW = ["yüksek_risk_oranı", "TPR", "FPR", "FNR", "PPV", "NPV"]
COL = {"Erkek": "#2a78d6", "Kadın": "#eb6834"}
PCOL = ["#52514e", "#1baf7a", "#2a78d6", "#7fb2ee", "#eb6834", "#f2a37a"]

plt.rcParams.update({"font.size": 8, "axes.titlesize": 8.5, "axes.labelsize": 8, "legend.fontsize": 7,
                     "xtick.labelsize": 7, "ytick.labelsize": 7, "axes.spines.top": False,
                     "axes.spines.right": False, "savefig.dpi": 200, "savefig.bbox": "tight"})


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--fast", action="store_true")
    p.add_argument("--data", default=str(XLS_PATH))
    return p.parse_args()


def cfg_for(fast):
    return dict(B=100, folds=3, n_shap=300, n_bg=100, perm_rep=2) if fast else \
        dict(B=1000, folds=5, n_shap=3000, n_bg=200, perm_rep=5)


# ---------------------------------------------------------------- model ve puanlar
def lgbm_params():
    budget = json.loads((ROOT / "results" / "odev2" / "budget.json").read_text(encoding="utf-8"))
    return {b["model"]: b["best_params"] for b in budget}["LightGBM"]


def oof_scores(X, y, params, folds, extra=None):
    from src.models import build_lgbm
    s = np.zeros(len(y))
    for tr, va in StratifiedKFold(folds, shuffle=True, random_state=SEED).split(X, y):
        m = build_lgbm(params, seed=SEED).fit(X.iloc[tr], y[tr])
        s[va] = m.predict_proba(X.iloc[va])[:, 1]
    return s


def load_model(Xd, yd, params, fast):
    import joblib
    from src.models import build_lgbm
    path = ROOT / ("models_fast" if fast else "models") / "odev2_LightGBM.joblib"
    if path.exists():
        return joblib.load(path), str(path.relative_to(ROOT))
    print(f"  UYARI: {path.name} yok; Ödev 2 ayarlarıyla dev üzerinde yeniden eğitiliyor")
    return build_lgbm(params, seed=SEED).fit(Xd, yd), "yeniden eğitildi (Ödev 2 ayarları)"


# ---------------------------------------------------------------- ölçüm
def ci(a):
    a = np.asarray(a, float)
    a = a[np.isfinite(a)]
    return (float(np.percentile(a, 2.5)), float(np.percentile(a, 97.5))) if len(a) else (np.nan, np.nan)


def measure(q, y, g, W, extra=None):
    """Nokta tahmini + önyükleme: grup başına ölçütler ve Kadın − Erkek farkları."""
    point = group_metrics(q, y, g, GROUPS)
    boot = group_metrics(q, y, g, GROUPS, W)
    rows = []
    for met in METRICS:
        for k in GROUPS:
            lo, hi = ci(boot[k][met])
            rows.append(dict(ölçüt=met, grup=k, değer=float(point[k][met][0]), GA_alt=lo, GA_üst=hi))
        d = boot["Kadın"][met] - boot["Erkek"][met]
        lo, hi = ci(d)
        rows.append(dict(ölçüt=met, grup="Fark (K−E)", değer=float(point["Kadın"][met][0] - point["Erkek"][met][0]),
                         GA_alt=lo, GA_üst=hi))
    return pd.DataFrame(rows), point, boot


def calib_rows(p, y, g, W, edges):
    rows = []
    vals = {}
    for k in GROUPS:
        m = g == k
        e_point = float(ece(p[m], y[m], edges)[0])
        e_boot = ece(p[m], y[m], edges, W[k])
        bias = float(p[m].mean() - y[m].mean())
        b_boot = (W[k] @ p[m] - W[k] @ y[m]) / W[k].sum(1)
        vals[k] = (e_boot, b_boot)
        rows += [dict(ölçüt="ECE", grup=k, değer=e_point, GA_alt=ci(e_boot)[0], GA_üst=ci(e_boot)[1]),
                 dict(ölçüt="ort_p − taban", grup=k, değer=bias, GA_alt=ci(b_boot)[0], GA_üst=ci(b_boot)[1])]
    for j, name in enumerate(["ECE", "ort_p − taban"]):
        d = vals["Kadın"][j] - vals["Erkek"][j]
        pt = [r["değer"] for r in rows if r["ölçüt"] == name]
        rows.append(dict(ölçüt=name, grup="Fark (K−E)", değer=pt[1] - pt[0], GA_alt=ci(d)[0], GA_üst=ci(d)[1]))
    return rows


# ---------------------------------------------------------------- şekiller
def err_bars(val, lo, hi):
    """Hata çubuğu uzunlukları. Yüzdelik önyükleme GA'sı nokta tahminini içermeyebilir (ör. ECE yukarı
    yanlıdır, önyükleme ortalaması noktanın üstünde kalır); matplotlib negatif uzunluk kabul etmez → 0'a kırp."""
    val, lo, hi = (np.asarray(a, float) for a in (val, lo, hi))
    return [np.clip(val - lo, 0, None), np.clip(hi - val, 0, None)]


def fig_metrics(tab, out):
    f, ax = plt.subplots(figsize=(7.4, 2.3))
    d = tab[tab["ölçüt"].isin(SHOW + ["ECE"])]
    labels = SHOW + ["ECE"]
    for i, k in enumerate(GROUPS):
        v = d[d["grup"] == k].set_index("ölçüt").loc[labels]
        x = np.arange(len(labels)) + (i - 0.5) * 0.25
        ax.errorbar(x, v["değer"], yerr=err_bars(v["değer"], v["GA_alt"], v["GA_üst"]), fmt="o", ms=4,
                    color=COL[k], capsize=2, lw=1, label=k)
    ax.set_xticks(range(len(labels)), [l.replace("yüksek_risk_oranı", "yüksek risk oranı") for l in labels])
    ax.set_ylabel("değer (test, %95 GA)")
    ax.set_ylim(0, 1)
    ax.legend(frameon=False)
    ax.set_title("Tek eşik politikası (genel ret oranı %20): grup başına ölçütler")
    f.savefig(out / "olcutler.png")
    plt.close(f)


def fig_calibration(rel, out):
    f, axes = plt.subplots(1, 2, figsize=(7.4, 2.6), sharey=True)
    for ax, kind in zip(axes, ["ham puan", "grup içi kalibrasyon"]):
        for k in GROUPS:
            r = rel[(rel["puan"] == kind) & (rel["grup"] == k)]
            ax.plot(r["ort_p"], r["gözlenen"], marker="o", ms=3, color=COL[k], label=k)
        ax.plot([0, 1], [0, 1], color="#999", lw=0.8, ls="--")
        ax.set_xlabel("ortalama tahmin (10 eş-frekans kutu)")
        ax.set_title(f"test kümesi · {kind}")
    axes[0].set_ylabel("gözlenen temerrüt oranı")
    axes[0].legend(frameon=False)
    f.tight_layout()
    f.savefig(out / "kalibrasyon.png")
    plt.close(f)


def fig_chouldechova(ch, dec, out):
    f, (a1, a2) = plt.subplots(1, 2, figsize=(7.4, 2.7), gridspec_kw={"width_ratios": [1, 1.25]})
    c0 = ch[ch["politika"] == "Tek eşik"].set_index("grup")
    pgrid = np.linspace(0.05, 0.5, 200)
    for k in GROUPS:
        r = c0.loc[k]
        a1.plot(pgrid, fpr_identity(pgrid, r["PPV"], r["FNR"]), color=COL[k], lw=1.2,
                label=f"{k}'in PPV ve FNR'si sabit")
        a1.scatter([r["taban_oranı"]], [r["FPR_gözlenen"]], color=COL[k], zorder=3, s=22, edgecolor="white")
    rE, rK = c0.loc["Erkek"], c0.loc["Kadın"]
    a1.annotate("", xy=(rK["taban_oranı"], fpr_identity(rK["taban_oranı"], rE["PPV"], rE["FNR"])),
                xytext=(rE["taban_oranı"], rE["FPR_gözlenen"]),
                arrowprops=dict(arrowstyle="->", color="#52514e", lw=0.8))
    a1.set_xlabel("taban oranı p")
    a1.set_ylabel("FPR = p/(1−p) · (1−PPV)/PPV · (1−FNR)")
    a1.set_title("Chouldechova özdeşliği (tek eşik)")
    a1.legend(frameon=False, fontsize=6.3)
    pols = list(dec["politika"].unique())
    parts = ["taban_oranı", "PPV", "FNR"]
    pc = {"taban_oranı": "#52514e", "PPV": "#1baf7a", "FNR": "#eda100"}
    x = np.arange(len(pols))
    w = 0.22
    for i, part in enumerate(parts):
        v = dec[dec["etken"] == part].set_index("politika").loc[pols]
        a2.bar(x + (i - 1) * w, v["katkı"], w, color=pc[part], label=f"{part} farkından",
               yerr=err_bars(v["katkı"], v["GA_alt"], v["GA_üst"]), capsize=1.5, error_kw=dict(lw=0.6))
    tot = dec[dec["etken"] == "toplam"].set_index("politika").loc[pols]
    a2.scatter(x, tot["katkı"], marker="D", color="black", s=14, zorder=3, label="ΔFPR (K−E)")
    a2.axhline(0, color="#999", lw=0.6)
    a2.set_xticks(x, [p.replace(" ", "\n", 1) for p in pols], fontsize=6.2)
    a2.set_ylabel("ΔFPR katkısı (Shapley)")
    a2.set_title("FPR farkının ayrıştırılması (test)")
    a2.legend(frameon=False, fontsize=6, ncol=2)
    f.tight_layout()
    f.savefig(out / "chouldechova.png")
    plt.close(f)


def fig_policies(pt, out):
    mets = ["yüksek_risk_oranı", "TPR", "FPR", "PPV"]
    f, axes = plt.subplots(1, 5, figsize=(7.4, 2.4), sharey=True, gridspec_kw={"width_ratios": [1, 1, 1, 1, 1]})
    pols = list(pt["politika"].unique())
    y = np.arange(len(pols))[::-1]
    for ax, met in zip(axes[:4], mets):
        d = pt[(pt["ölçüt"] == met) & (pt["grup"] == "Fark (K−E)")].set_index("politika").loc[pols]
        ax.errorbar(d["değer"], y, xerr=err_bars(d["değer"], d["GA_alt"], d["GA_üst"]), fmt="o", ms=3.5,
                    color="#2a78d6", capsize=2, lw=1)
        ax.axvline(0, color="#999", lw=0.7)
        ax.set_title(f"Δ {met.replace('yüksek_risk_oranı', 'ret oranı')}")
    d = pt[(pt["ölçüt"] == "doğruluk") & (pt["grup"] == "Genel")].set_index("politika").loc[pols]
    axes[4].errorbar(d["değer"], y, xerr=err_bars(d["değer"], d["GA_alt"], d["GA_üst"]), fmt="s", ms=3.5,
                     color="#52514e", capsize=2, lw=1)
    axes[4].set_title("doğruluk (genel)")
    axes[0].set_yticks(y, pols)
    f.tight_layout()
    f.savefig(out / "politikalar.png")
    plt.close(f)


def fig_unaware(gap, probes, out):
    f, (a1, a2) = plt.subplots(1, 2, figsize=(7.4, 2.7), gridspec_kw={"width_ratios": [1.5, 1]})
    d = gap[gap["öznitelik"] != "TOPLAM"].reindex(gap[gap["öznitelik"] != "TOPLAM"]["katkı"].abs()
                                                   .sort_values(ascending=False).index).head(10)[::-1]
    a1.barh(d["öznitelik"], d["katkı"], color=np.where(d["katkı"] > 0, "#eb6834", "#2a78d6"),
            xerr=err_bars(d["katkı"], d["GA_alt"], d["GA_üst"]), capsize=2, error_kw=dict(lw=0.6))
    a1.axvline(0, color="#999", lw=0.7)
    tot = gap[gap["öznitelik"] == "TOPLAM"].iloc[0]
    a1.set_title(f"Puan farkı (K−E, log-odds) = {tot['katkı']:+.3f}: öznitelik katkıları")
    a1.set_xlabel("ort. φ_j(Kadın) − ort. φ_j(Erkek)")
    labels = list(probes.keys())
    vals = [probes[k]["AUC"] for k in labels]
    a2.bar(range(len(labels)), vals, color=["#2a78d6", "#7fb2ee", "#eb6834"][:len(labels)],
           yerr=err_bars(vals, [probes[k]["GA"][0] for k in labels], [probes[k]["GA"][1] for k in labels]), capsize=2)
    a2.axhline(0.5, color="#999", lw=0.7, ls="--")
    for i, v in enumerate(vals):
        a2.text(i, v + 0.02, f"{v:.3f}", ha="center", fontsize=6.5)
    a2.set_xticks(range(len(labels)), [l.replace(" → ", "\n→ ") for l in labels], fontsize=6.3)
    a2.set_ylim(0.4, 1.0)
    a2.set_ylabel("SEX'i tahmin AUC (test)")
    a2.set_title("Korunan özniteliğin yoklanması")
    f.tight_layout()
    f.savefig(out / "farkindasizlik.png")
    plt.close(f)


# ---------------------------------------------------------------- ana akış
def main():
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(errors="replace")
    args = parse_args()
    cfg = cfg_for(args.fast)
    out = ROOT / "results" / ("odev8_fast" if args.fast else "odev8")
    (out / "figures").mkdir(parents=True, exist_ok=True)
    figs = out / "figures"
    rng = np.random.default_rng(SEED)
    t0 = time.time()

    # [0] veri, model, puanlar
    df = load_clean(args.data)
    dev_idx, hold_idx = get_split(df)
    Xd, Xh = df[FEATURES].iloc[dev_idx].reset_index(drop=True), df[FEATURES].iloc[hold_idx].reset_index(drop=True)
    yd, yh = df[TARGET].to_numpy()[dev_idx], df[TARGET].to_numpy()[hold_idx]
    gd = df["SEX"].map(SEX_MAP).to_numpy()[dev_idx]
    gh = df["SEX"].map(SEX_MAP).to_numpy()[hold_idx]
    params = lgbm_params()
    model, model_src = load_model(Xd, yd, params, args.fast)
    sh = model.predict_proba(Xh)[:, 1]
    sd = oof_scores(Xd, yd, params, cfg["folds"])
    print(f"[0] veri {len(df)} satır; model: {model_src}; test AUC {roc_auc_score(yh, sh):.4f}; "
          f"dev katlama-dışı AUC {roc_auc_score(yd, sd):.4f} ({time.time() - t0:.0f} sn)")

    W = {k: boot_weights(int((gh == k).sum()), cfg["B"], rng) for k in GROUPS}

    # [1] taban oranları ve grup büyüklükleri
    rows = []
    for name, g, y in (("dev (eğitim)", gd, yd), ("test", gh, yh), ("tümü", np.r_[gd, gh], np.r_[yd, yh])):
        for k in GROUPS:
            m = g == k
            rows.append(dict(küme=name, grup=k, n=int(m.sum()), pay=float(m.mean()), taban_oranı=float(y[m].mean())))
    groups_tab = pd.DataFrame(rows)
    base_boot = {k: W[k] @ yh[gh == k] / W[k].sum(1) for k in GROUPS}
    base_diff = dict(değer=float(yh[gh == "Kadın"].mean() - yh[gh == "Erkek"].mean()),
                     GA=ci(base_boot["Kadın"] - base_boot["Erkek"]))
    groups_tab.to_csv(out / "gruplar.csv", index=False)
    print(f"[1] gruplar\n{groups_tab.round(4).to_string(index=False)}")

    # [4] politikalar: eğitim (dev, katlama-dışı) kümesinde seç
    pols = fit_policies(sd, yd, gd, GROUPS, RATE)
    pd.DataFrame([dict(politika=p.name, aile=p.family, **{k: (json.dumps(v, ensure_ascii=False)
                  if isinstance(v, dict) else v) for k, v in p.info.items()}) for p in pols]).to_csv(
        out / "politika_parametreleri.csv", index=False)

    # [2] + [4] her politikada bütün ölçütler, test kümesinde, GA ile
    all_rows, dev_rows, ch_rows, dec_rows, points, boots = [], [], [], [], {}, {}
    for p in pols:
        q = p.decide(sh, gh)
        tab, point, boot = measure(q, yh, gh, W)
        sc = p.scores(sh, gh)
        tab = pd.concat([tab, pd.DataFrame(calib_rows(sc, yh, gh, W, reliability(sc, yh)[1]))])
        # genel doğruluk ve ret oranı
        wall = np.hstack([W[k] for k in GROUPS])
        order = np.r_[np.where(gh == GROUPS[0])[0], np.where(gh == GROUPS[1])[0]]
        acc_b = (wall @ (q[order] * yh[order] + (1 - q[order]) * (1 - yh[order]))) / wall.sum(1)
        rate_b = (wall @ q[order]) / wall.sum(1)
        extra = [dict(ölçüt="doğruluk", grup="Genel", değer=float(np.mean(q * yh + (1 - q) * (1 - yh))),
                      GA_alt=ci(acc_b)[0], GA_üst=ci(acc_b)[1]),
                 dict(ölçüt="yüksek_risk_oranı", grup="Genel", değer=float(q.mean()),
                      GA_alt=ci(rate_b)[0], GA_üst=ci(rate_b)[1])]
        tab = pd.concat([tab, pd.DataFrame(extra)])
        tab.insert(0, "aile", p.family)
        tab.insert(0, "politika", p.name)
        all_rows.append(tab)
        points[p.name], boots[p.name] = point, boot
        # aynı politikanın eğitim kümesindeki değerleri (seçimin yapıldığı yer)
        qd = p.decide(sd, gd)
        pdv = group_metrics(qd, yd, gd, GROUPS)
        for met in METRICS:
            dev_rows.append(dict(politika=p.name, ölçüt=met, Erkek=float(pdv["Erkek"][met][0]),
                                 Kadın=float(pdv["Kadın"][met][0])))
        dev_rows.append(dict(politika=p.name, ölçüt="genel_ret_oranı", Erkek=float(qd.mean()), Kadın=float(qd.mean())))
        # [3] Chouldechova özdeşliği ve FPR farkının ayrıştırılması
        for k in GROUPS:
            r = point[k]
            ch_rows.append(dict(politika=p.name, grup=k, taban_oranı=float(r["taban_oranı"][0]),
                                PPV=float(r["PPV"][0]), FNR=float(r["FNR"][0]), FPR_gözlenen=float(r["FPR"][0]),
                                FPR_özdeşlik=float(fpr_identity(r["taban_oranı"], r["PPV"], r["FNR"])[0])))
        A = tuple(point["Erkek"][m][0] for m in ("taban_oranı", "PPV", "FNR"))
        Bk = tuple(point["Kadın"][m][0] for m in ("taban_oranı", "PPV", "FNR"))
        dec = shapley_decomposition(A, Bk)
        Ab = tuple(boot["Erkek"][m] for m in ("taban_oranı", "PPV", "FNR"))
        Bb = tuple(boot["Kadın"][m] for m in ("taban_oranı", "PPV", "FNR"))
        decb = shapley_decomposition(Ab, Bb)
        for part in dec:
            lo, hi = ci(decb[part])
            dec_rows.append(dict(politika=p.name, etken=part, katkı=float(dec[part]), GA_alt=lo, GA_üst=hi))
        tot_b = boot["Kadın"]["FPR"] - boot["Erkek"]["FPR"]
        dec_rows.append(dict(politika=p.name, etken="toplam", katkı=float(point["Kadın"]["FPR"][0] -
                                                                         point["Erkek"]["FPR"][0]),
                             GA_alt=ci(tot_b)[0], GA_üst=ci(tot_b)[1]))
    pt = pd.concat(all_rows, ignore_index=True)
    pt.to_csv(out / "politikalar.csv", index=False)
    pd.DataFrame(dev_rows).to_csv(out / "politikalar_egitim.csv", index=False)
    ch = pd.DataFrame(ch_rows)
    ch["mutlak_hata"] = (ch["FPR_gözlenen"] - ch["FPR_özdeşlik"]).abs()
    ch.to_csv(out / "chouldechova.csv", index=False)
    dec = pd.DataFrame(dec_rows)
    dec.to_csv(out / "fpr_ayristirma.csv", index=False)
    # tek tablo: politika başına bütün ölçütler ve doğruluk
    wide = []
    for p in pols:
        d = pt[pt["politika"] == p.name]
        r = dict(politika=p.name, aile=p.family)
        for _, row in d.iterrows():
            key = f"{row['ölçüt']}|{row['grup']}"
            r[key] = row["değer"]
            if row["grup"] in ("Fark (K−E)", "Genel"):
                r[key + "|GA"] = f"[{row['GA_alt']:.3f}, {row['GA_üst']:.3f}]"
        wide.append(r)
    pd.DataFrame(wide).to_csv(out / "politika_tablosu.csv", index=False)
    base_tab = pt[pt["politika"] == "Tek eşik"]
    base_tab.to_csv(out / "olcutler_tek_esik.csv", index=False)
    print(f"[2–4] ölçütler, Chouldechova, politikalar ({time.time() - t0:.0f} sn)")
    print(pt[(pt["grup"].isin(["Fark (K−E)", "Genel"])) & pt["ölçüt"].isin(SHOW + ["doğruluk", "ECE"])]
          .pivot_table(index="politika", columns=["ölçüt", "grup"], values="değer", sort=False).round(3).to_string())

    # kalibrasyon eğrileri
    rel = []
    cal_pol = [p for p in pols if p.score_map is not None][0]
    for kind, sc in (("ham puan", sh), ("grup içi kalibrasyon", cal_pol.scores(sh, gh))):
        for k in GROUPS:
            m = gh == k
            rr, _ = reliability(sc[m], yh[m])
            rel += [dict(puan=kind, grup=k, kutu=i, n=n, ort_p=mp, gözlenen=oy) for i, n, mp, oy in rr]
    rel = pd.DataFrame(rel)
    rel.to_csv(out / "kalibrasyon.csv", index=False)

    # [5] bilmeyerek adalet
    from lightgbm import LGBMClassifier
    sex_d, sex_h = (gd == "Kadın").astype(int), (gh == "Kadın").astype(int)

    def auc_ci(score):
        bw = boot_weights(len(sex_h), min(cfg["B"], 200), np.random.default_rng(SEED + 1))
        vals = []
        for w in bw:
            idx = np.repeat(np.arange(len(w)), w.astype(int))
            vals.append(roc_auc_score(sex_h[idx], score[idx]))
        return ci(vals)

    probe = LGBMClassifier(n_estimators=300, learning_rate=0.05, num_leaves=31, random_state=SEED, verbose=-1)
    oof = np.zeros(len(sex_d))
    for tr, va in StratifiedKFold(cfg["folds"], shuffle=True, random_state=SEED).split(Xd, sex_d):
        oof[va] = LGBMClassifier(**probe.get_params()).fit(Xd.iloc[tr], sex_d[tr]).predict_proba(Xd.iloc[va])[:, 1]
    probe.fit(Xd, sex_d)
    ph = probe.predict_proba(Xh)[:, 1]
    logi = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000)).fit(Xd, sex_d)
    lh = logi.predict_proba(Xh)[:, 1]
    probes = {"öznitelikler → SEX (LightGBM)": dict(AUC=float(roc_auc_score(sex_h, ph)), GA=auc_ci(ph),
                                                     dev_katlama_dışı_AUC=float(roc_auc_score(sex_d, oof))),
              "öznitelikler → SEX (lojistik)": dict(AUC=float(roc_auc_score(sex_h, lh)), GA=auc_ci(lh)),
              "model puanı → SEX": dict(AUC=float(roc_auc_score(sex_h, sh)), GA=auc_ci(sh))}
    # yoklayıcıda öznitelik önemi: test AUC düşüşü (permütasyon)
    imp = []
    base_auc = probes["öznitelikler → SEX (LightGBM)"]["AUC"]
    prng = np.random.default_rng(SEED + 2)
    for f_ in FEATURES:
        drops = []
        for _ in range(cfg["perm_rep"]):
            Xp = Xh.copy()
            Xp[f_] = prng.permutation(Xp[f_].to_numpy())
            drops.append(base_auc - roc_auc_score(sex_h, probe.predict_proba(Xp)[:, 1]))
        imp.append(dict(öznitelik=f_, AUC_düşüşü=float(np.mean(drops)), sd=float(np.std(drops))))
    imp = pd.DataFrame(imp).sort_values("AUC_düşüşü", ascending=False)
    imp.to_csv(out / "yoklama_onem.csv", index=False)

    # puan farkını özniteliklere ayır: müdahaleci TreeSHAP (Ödev 5–6 ile aynı)
    from src.explainers import shap_interventional
    bg = Xd.sample(n=cfg["n_bg"], random_state=SEED).to_numpy(float)
    sub = np.sort(np.random.default_rng(SEED + 3).choice(len(Xh), size=min(cfg["n_shap"], len(Xh)), replace=False))
    phi, base_val = shap_interventional(model.booster_, Xh.iloc[sub].to_numpy(float), bg)
    gs = gh[sub]
    raw = model.booster_.predict(Xh.iloc[sub].to_numpy(float), raw_score=True)
    gap_rows = []
    Wg = {k: boot_weights(int((gs == k).sum()), cfg["B"], np.random.default_rng(SEED + 4)) for k in GROUPS}
    for j, f_ in enumerate(FEATURES + ["TOPLAM"]):
        v = phi.sum(1) if f_ == "TOPLAM" else phi[:, j]
        pnt = v[gs == "Kadın"].mean() - v[gs == "Erkek"].mean()
        bt = (Wg["Kadın"] @ v[gs == "Kadın"]) / Wg["Kadın"].sum(1) - (Wg["Erkek"] @ v[gs == "Erkek"]) / Wg["Erkek"].sum(1)
        gap_rows.append(dict(öznitelik=f_, katkı=float(pnt), GA_alt=ci(bt)[0], GA_üst=ci(bt)[1]))
    gap = pd.DataFrame(gap_rows)
    gap.to_csv(out / "puan_farki_ayristirma.csv", index=False)
    raw_gap = float(raw[gs == "Kadın"].mean() - raw[gs == "Erkek"].mean())

    # farkında model: SEX modele eklenirse ne değişir?
    from src.models import build_lgbm
    Xd2, Xh2 = Xd.assign(SEX=sex_d), Xh.assign(SEX=sex_h)
    sd2 = oof_scores(Xd2, yd, params, cfg["folds"])
    m2 = build_lgbm(params, seed=SEED).fit(Xd2, yd)
    sh2 = m2.predict_proba(Xh2)[:, 1]
    t2 = float(np.quantile(sd2, 1 - RATE))
    aware_tab, _, _ = measure((sh2 >= t2).astype(float), yh, gh, W)
    aware_tab.insert(0, "model", "farkında (SEX dahil)")
    unaware = pt[(pt["politika"] == "Tek eşik") & pt["ölçüt"].isin(METRICS)
                 & pt["grup"].isin(GROUPS + ["Fark (K−E)"])].drop(columns=["politika", "aile"])
    unaware.insert(0, "model", "farkında değil (Ödev 2)")
    pd.concat([unaware, aware_tab]).to_csv(out / "farkinda_model.csv", index=False)
    print(f"[5] bilmeyerek adalet ({time.time() - t0:.0f} sn): "
          + ", ".join(f"{k}: AUC {v['AUC']:.3f}" for k, v in probes.items()))

    # şekiller
    fig_metrics(base_tab, figs)
    fig_calibration(rel, figs)
    fig_chouldechova(ch, dec, figs)
    fig_policies(pt, figs)
    fig_unaware(gap, probes, figs)

    import lightgbm
    import sklearn
    summ = dict(
        kurulum=dict(veri=len(df), dev=len(dev_idx), test=len(hold_idx), model=model_src,
                     korunan_öznitelik="SEX (1 = Erkek, 2 = Kadın); modele girmez",
                     karar="en riskli %20 yüksek risk (ret); eşikler dev katlama-dışı puanlarda seçilir",
                     önyükleme=cfg["B"], katlama=cfg["folds"], shap_örnek=len(sub), shap_arka_plan=cfg["n_bg"],
                     lightgbm=lightgbm.__version__, sklearn=sklearn.__version__),
        AUC=dict(test=float(roc_auc_score(yh, sh)), dev_katlama_dışı=float(roc_auc_score(yd, sd)),
                 test_Erkek=float(roc_auc_score(yh[gh == "Erkek"], sh[gh == "Erkek"])),
                 test_Kadın=float(roc_auc_score(yh[gh == "Kadın"], sh[gh == "Kadın"])),
                 farkında_model_test=float(roc_auc_score(yh, sh2))),
        taban_oranı_farkı_test=base_diff,
        chouldechova_maks_hata=float(ch["mutlak_hata"].max()),
        yoklama=probes,
        puan_farkı=dict(ham_log_odds=raw_gap, shap_toplamı=float(gap.loc[gap["öznitelik"] == "TOPLAM", "katkı"].iloc[0])),
        politikalar={p.name: dict(aile=p.family, **{k: v for k, v in p.info.items()}) for p in pols},
        süre_sn=round(time.time() - t0, 1),
    )
    (out / "summary.json").write_text(json.dumps(summ, ensure_ascii=False, indent=2, default=float), encoding="utf-8")
    print(f"bitti → {out}  ({time.time() - t0:.0f} sn)")


if __name__ == "__main__":
    main()
