"""
Application Streamlit : prévision du cours de l'action Sonatel (BRVM).
Mémoire de Master 2 Data Science et IA (ISI) – Djelia Ndiaye.

C'est le module 6 du système (fonctionnalité F5) : une page pour chaque acteur.
  - L'actionnaire : le cours attendu à la prochaine séance et la zone probable, en chiffres simples.
  - L'analyste de la BRVM : la série corrigée, ses graphiques et le journal des corrections.
  - L'analyste financier : les huit modèles comparés avec la même règle.
  - Le chercheur : la méthode, les tests statistiques et les données à télécharger.

Mise à jour automatique : à chaque lancement, l'application télécharge les derniers cours publiés dans le dépôt
public blakro/brvm (GitHub), les corrige avec les mêmes règles que le notebook, puis recalcule la prévision.
Sans connexion internet, elle utilise les fichiers du dossier « donnees » produits par le notebook (Google Colab).

Lancer sur l'ordinateur :   streamlit run app.py
"""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
import xgboost as xgb
from scipy import stats

DOSSIER = Path(__file__).parent / "donnees"
VARIABLES = [f"r_lag{k}" for k in range(5)] + ["moy5", "moy20", "ect5", "ect20", "log_montant", "div_demain"]
REGLAGE_XGB = {"max_depth": 2, "n_estimators": 100, "learning_rate": 0.03}   # réglage retenu sur la validation
NIVEAU, FENETRE = 0.90, 250                                                   # fourchette à 90 %, 250 dernières erreurs
FIN_ENTRAINEMENT = "2022-12-30"
DATE_DEBUT = "2015-01-02"
SOURCE = "https://raw.githubusercontent.com/blakro/brvm/main/data/"     # dépôt public blakro/brvm (licence MIT)
REESTIMATION = 20                                                       # ré-estimer XGBoost toutes les 20 séances
MODELE_PUBLIE = "M2 XGBoost"
# Couleurs du thème sombre
FOND, CARTE, BORD, TEXTE, GRIS = "#000000", "#0F1115", "#262B33", "#E5E7EB", "#9CA3AF"
BLEU, ORANGE, VERT, ROUGE = "#6EA8FE", "#F28C38", "#34D399", "#F87171"
PALETTE = [ORANGE, BLEU, VERT, "#C084FC", "#FACC15", ROUGE, "#22D3EE", "#F472B6"]
plt.rcParams.update({
    "figure.facecolor": FOND, "axes.facecolor": FOND, "savefig.facecolor": FOND,
    "axes.edgecolor": BORD, "axes.labelcolor": TEXTE, "text.color": TEXTE,
    "xtick.color": GRIS, "ytick.color": GRIS, "grid.color": BORD, "grid.alpha": 1.0,
    "legend.facecolor": CARTE, "legend.edgecolor": BORD, "legend.labelcolor": TEXTE,
    "axes.prop_cycle": plt.cycler(color=PALETTE), "font.size": 9,
    "axes.spines.top": False, "axes.spines.right": False,
})


# ----------------------------------------------------------------------------- outils
def fcfa(x):
    return f"{x:,.0f} FCFA".replace(",", " ")


def nombre(x, d=0):
    return f"{x:,.{d}f}".replace(",", " ").replace(".", ",")


def virgule(v, d=3):
    return "–" if pd.isna(v) else f"{v:.{d}f}".replace(".", ",")


@st.cache_data
def charger_resultats():
    """Les résultats du test, calculés par le notebook (ils ne changent pas avec la mise à jour)."""
    prev = pd.read_csv(DOSSIER / "previsions_test.csv", parse_dates=["date_cible"])
    prev["vrai"] = prev["cours_vrai"] / prev["cours_t"] - 1          # rendement réel
    prev["pred"] = prev["cours_prevu"] / prev["cours_t"] - 1         # rendement prévu
    res = pd.read_csv(DOSSIER / "resultats_test.csv", index_col=0)
    return prev, res


@st.cache_data
def charger_local():
    serie = pd.read_csv(DOSSIER / "serie_sonatel_corrigee.csv", parse_dates=["date"]).set_index("date")
    fichier = DOSSIER / "journal_des_corrections.csv"
    journal = pd.read_csv(fichier) if fichier.exists() else None
    return serie, journal


def seances_recopiees(table, seuil=0.75, minimum=5):
    """Les dates où la source a recopié la séance de la veille (même règle que l'étape 2 du notebook)."""
    t = table.sort_values(["ticker", "date"]).reset_index(drop=True)
    vol = pd.to_numeric(t["volume_titres"], errors="coerce").fillna(0)
    clo = pd.to_numeric(t["cloture"], errors="coerce")
    g = t.groupby("ticker")
    echangee = vol > 0
    repetee = echangee & (vol == g["volume_titres"].shift()) & (clo == g["cloture"].shift()) & (g.cumcount() > 0)
    bilan = pd.DataFrame({"date": t["date"], "e": echangee, "r": repetee}).groupby("date").agg(
        lignes=("e", "size"), echangees=("e", "sum"), repetees=("r", "sum"))
    recopiee = (bilan["echangees"] >= minimum) & (bilan["repetees"] >= seuil * bilan["echangees"])
    sans_echange = (bilan["lignes"] >= minimum) & (bilan["echangees"] == 0)
    return set(bilan.index[recopiee | sans_echange])


def preparer(cours, dividendes, fractionnements, ticker="SNTS"):
    """Les étapes de préparation du notebook (étape 2), appliquées aux données les plus récentes."""
    journal = []
    cours = cours[cours["date"] >= DATE_DEBUT].copy()
    brut = cours[cours["ticker"] == ticker].sort_values("date").reset_index(drop=True)
    if brut["date"].duplicated().any() or brut["cloture"].isna().any() or (brut["cloture"] <= 0).any():
        raise ValueError("contrôle de la série échoué")
    journal.append({"étape": "1-2. Sélection et contrôle", "correction": f"{len(brut)} lignes Sonatel du "
                    f"{brut['date'].min()} au {brut['date'].max()} ; aucun doublon, aucun cours manquant ou nul."})
    a_retirer = seances_recopiees(cours)
    snts = brut[~brut["date"].isin(a_retirer)].reset_index(drop=True)
    retirees = len(brut) - len(snts)
    texte = (f"{retirees} dates retirées ; il reste {len(snts)} séances réelles." if retirees else
             f"aucune date à retirer : la source a déjà retiré les séances recopiées (102 dans la version du mémoire) ; "
             f"{len(snts)} séances réelles.")
    journal.append({"étape": "3. Séances recopiées", "correction": texte})
    for _, f in fractionnements[fractionnements["ticker"] == ticker].iterrows():
        avant = snts["date"] < f["date"]
        for col in ["ouverture", "haut", "bas", "cloture"]:
            if col in snts.columns:
                snts.loc[avant, col] = snts.loc[avant, col] / f["rapport"]
        snts.loc[avant, "volume_titres"] = snts.loc[avant, "volume_titres"] * f["rapport"]
        journal.append({"étape": "4. Fractionnement",
                        "correction": f"le {f['date']} (1 pour {f['rapport']:.0f}) : {avant.sum()} séances ajustées."})
    dates_div = sorted(set(dividendes.loc[dividendes["ticker"] == ticker, "date_detachement"]))
    snts["dividende"] = 0
    for d in dates_div:
        suivantes = snts.index[snts["date"] >= d]
        if len(suivantes):
            snts.loc[suivantes[0], "dividende"] = 1
    journal.append({"étape": "5. Dividendes", "correction": f"{snts['dividende'].sum()} jours de détachement marqués."})
    journal.append({"étape": "5. Dividendes", "correction": "ATTENTION : les dates 2015-2018 ne sont pas encore complétées."})
    snts["date"] = pd.to_datetime(snts["date"])
    snts = snts.set_index("date")
    snts["r"] = snts["cloture"].pct_change()
    snts = snts.dropna(subset=["r"])
    journal.append({"étape": "6. Rendement", "correction": f"rendement calculé pour {len(snts)} séances."})
    return snts, pd.DataFrame(journal), dates_div


@st.cache_data(ttl=6 * 3600, show_spinner="Téléchargement des derniers cours de la BRVM…")
def charger_en_ligne():
    """Télécharge les derniers cours publiés (dépôt blakro/brvm) ; renvoie None sans connexion."""
    try:
        cours = pd.read_csv(SOURCE + "cours.csv")
        dividendes = pd.read_csv(SOURCE + "dividendes.csv")
        fractionnements = pd.read_csv(SOURCE + "fractionnements.csv")
        return preparer(cours, dividendes, fractionnements)
    except Exception:
        return None


def variables(serie):
    """Les variables connues le soir de chaque séance (mêmes règles que l'étape 4 du notebook)."""
    df = pd.DataFrame(index=serie.index)
    for k in range(5):
        df[f"r_lag{k}"] = serie["r"].shift(k)
    df["moy5"], df["moy20"] = serie["r"].rolling(5).mean(), serie["r"].rolling(20).mean()
    df["ect5"], df["ect20"] = serie["r"].rolling(5).std(), serie["r"].rolling(20).std()
    df["log_montant"] = np.log1p(serie["volume_fcfa"])
    df["div_demain"] = serie["dividende"].shift(-1)
    df["y"] = serie["r"].shift(-1)
    return df


@st.cache_data
def prevoir(serie, erreurs, dividende_annonce):
    """Ré-entraîne XGBoost (M2) sur toutes les séances et prévoit la séance suivante (comme l'étape 14 du notebook)."""
    df = variables(serie)
    modele = entrainer(df.dropna())
    x = df[VARIABLES].iloc[[-1]].copy()
    x["div_demain"] = 1.0 if dividende_annonce else 0.0
    r = float(modele.predict(x.values)[0])
    e = np.asarray(erreurs)[-FENETRE:]
    q = (1 - NIVEAU) / 2
    return r, r + np.quantile(e, q), r + np.quantile(e, 1 - q)


def entrainer(df_appr):
    X, y = df_appr[VARIABLES].values, df_appr["y"].values
    coupe = int(len(X) * 0.9)
    modele = xgb.XGBRegressor(**REGLAGE_XGB, subsample=0.8, random_state=42, n_jobs=2, early_stopping_rounds=20)
    modele.fit(X[:coupe], y[:coupe], eval_set=[(X[coupe:], y[coupe:])], verbose=False)
    return modele


@st.cache_data(show_spinner="Prévisions des nouvelles séances…")
def prevoir_nouvelles_seances(serie, depuis, erreurs_test):
    """Pour les séances publiées après le test, refait les prévisions pas à pas (walk-forward), comme le notebook :
    chaque prévision n'utilise que le passé, et le modèle est ré-estimé toutes les 20 séances."""
    df = variables(serie)
    positions = [i for i, d in enumerate(df.index[:-1]) if df.index[i + 1] > depuis]   # séances t dont t+1 est nouveau
    lignes, erreurs = [], list(erreurs_test)
    modele = None
    for k, i in enumerate(positions):
        if k % REESTIMATION == 0:
            modele = entrainer(df.iloc[:i].dropna())                # le passé seulement
        x = df[VARIABLES].iloc[[i]].fillna(0.0)
        r = float(modele.predict(x.values)[0])
        e = np.asarray(erreurs)[-FENETRE:]
        q = (1 - NIVEAU) / 2
        cours_t = serie["cloture"].iloc[i]
        vrai = df["y"].iloc[i]
        lignes.append({"date_cible": df.index[i + 1], "cours_t": cours_t, "cours_prevu": cours_t * (1 + r),
                       "cours_bas": cours_t * (1 + r + np.quantile(e, q)),
                       "cours_haut": cours_t * (1 + r + np.quantile(e, 1 - q)),
                       "cours_vrai": cours_t * (1 + vrai), "vrai": vrai, "pred": r})
        erreurs.append(vrai - r)
    return pd.DataFrame(lignes).set_index("date_cible") if lignes else None, np.asarray(erreurs)


def test_dm(e1, e2, perte="abs"):
    """Diebold-Mariano à horizon 1, avec la correction de Harvey et al. (1997)."""
    d = (np.abs(e1) - np.abs(e2)) if perte == "abs" else (e1 ** 2 - e2 ** 2)
    n = len(d)
    s = d.mean() / np.sqrt(d.var(ddof=0) / n) * np.sqrt((n - 1) / n)
    return 2 * stats.t.sf(abs(s), df=n - 1)


def pval(v):
    return "< 0,001" if v < 0.001 else virgule(v)


def holm(pv):
    """Correction de Holm (1979) pour les comparaisons multiples."""
    pv = pd.Series(pv).dropna()
    ordre = pv.sort_values()
    corr = (ordre * np.arange(len(pv), 0, -1)).cummax().clip(upper=1)
    return corr.reindex(pv.index)


def graphique():
    fig, ax = plt.subplots(figsize=(8, 3.6))
    ax.grid(True, lw=0.6)
    return fig, ax


def bandeau(titre, sous_titre=""):
    """Le titre de chaque page, dans un bandeau."""
    st.markdown(f'<div class="bandeau"><div class="bandeau-titre">{titre}</div>'
                f'<div class="bandeau-sous-titre">{sous_titre}</div></div>', unsafe_allow_html=True)


def carte(titre, texte):
    st.markdown(f'<div class="carte"><div class="carte-titre">{titre}</div><div>{texte}</div></div>',
                unsafe_allow_html=True)


# ----------------------------------------------------------------------------- données communes
st.set_page_config(page_title="Prévision Sonatel – BRVM", page_icon="📈", layout="centered")
st.markdown(f"""
<style>
.stApp {{ background-color: {FOND}; }}
section[data-testid="stSidebar"] {{ background-color: {CARTE}; border-right: 1px solid {BORD}; }}
h1, h2, h3 {{ color: {TEXTE}; letter-spacing: -0.01em; }}
h3 {{ border-left: 4px solid {ORANGE}; padding-left: 0.6rem; margin-top: 1.6rem; }}
div[data-testid="stMetric"] {{ background: {CARTE}; border: 1px solid {BORD}; border-radius: 14px;
    padding: 0.9rem 1rem; }}
div[data-testid="stMetricLabel"] p {{ color: {GRIS}; font-size: 0.85rem; }}
div[data-testid="stMetricValue"] {{ color: white; font-weight: 700; font-size: 1.7rem; }}
.bandeau {{ background: linear-gradient(135deg, #14181F 0%, #000000 100%); border: 1px solid {BORD};
    border-radius: 18px; padding: 1.4rem 1.6rem; margin-bottom: 1.2rem; }}
.bandeau-titre {{ color: white; font-size: 1.9rem; font-weight: 800; line-height: 1.2; }}
.bandeau-sous-titre {{ color: {GRIS}; font-size: 0.95rem; margin-top: 0.4rem; }}
.carte {{ background: {CARTE}; border: 1px solid {BORD}; border-radius: 14px; padding: 1rem 1.1rem;
    margin-bottom: 0.8rem; color: {TEXTE}; font-size: 0.92rem; }}
.carte-titre {{ color: {ORANGE}; font-weight: 700; margin-bottom: 0.3rem; }}
div[data-testid="stTable"] table {{ background: {CARTE}; }}
footer, #MainMenu {{ visibility: hidden; }}
</style>""", unsafe_allow_html=True)
PREV, RES = charger_resultats()
MODELES = list(RES.index)
FIN_TEST = PREV["date_cible"].max()
en_ligne = charger_en_ligne()
if en_ligne is not None:
    serie, JOURNAL, DATES_DIV = en_ligne
else:
    (serie, JOURNAL), DATES_DIV = charger_local(), []
derniere_date, dernier_cours = serie.index[-1], float(serie["cloture"].iloc[-1])


def previsions(nom):
    return PREV[PREV["modele"] == nom].set_index("date_cible")


with st.sidebar:
    st.markdown("## Sonatel · BRVM")
    st.caption("Prévision du cours de l'action Sonatel (SNTS)")
    page = st.radio("Je suis…", ["Accueil", "Actionnaire", "Analyste de la BRVM", "Analyste financier", "Chercheur"])
    st.divider()
    if en_ligne is not None:
        st.success(f"Données à jour : dernière séance le {derniere_date:%d/%m/%Y}.")
    else:
        st.warning(f"Hors ligne : données du notebook, jusqu'au {derniere_date:%d/%m/%Y}.")
    if st.button("Mettre à jour maintenant", use_container_width=True):
        charger_en_ligne.clear()
        st.rerun()
    st.caption("Source : cours publiés par la BRVM, via le dépôt public github.com/blakro/brvm.")
    st.divider()
    st.caption("Mémoire de Master 2 Data Science et IA – ISI · Djelia Ndiaye")
    st.caption("Cette application n'est pas un conseil d'achat ou de vente.")

anciennete = (pd.Timestamp.today().normalize() - derniere_date).days
if anciennete > 7:
    st.warning(f"Les données s'arrêtent à la séance du {derniere_date:%d/%m/%Y}. Vérifiez votre connexion internet, "
               "puis cliquez sur « Mettre à jour maintenant » dans le menu à gauche.")


# ============================================================================= ACCUEIL
if page == "Accueil":
    bandeau("Prévision du cours de l'action Sonatel",
            f"BRVM · code SNTS · dernière séance connue : {derniere_date:%d/%m/%Y}")
    st.write("Cette application aide chaque acteur de la BRVM à suivre et à prévoir le cours de l'action "
             "Sonatel (SNTS), la première capitalisation du marché. **Choisissez votre profil dans le menu à gauche.**")
    c1, c2 = st.columns(2)
    with c1:
        carte("Actionnaire", "Le cours attendu à la prochaine séance, la zone où il devrait rester, "
                             "et ce que cela représente pour vos actions.")
        carte("Analyste financier", "Huit méthodes de prévision comparées avec la même règle, "
                                    "pour savoir laquelle utiliser.")
    with c2:
        carte("Analyste de la BRVM", "La série des cours corrigée (séances recopiées, fractionnement, dividendes) "
                                     "et le journal des corrections.")
        carte("Chercheur", "La méthode, les tests statistiques et toutes les données à télécharger.")
    c1, c2 = st.columns(2)
    c1.metric("Dernière séance connue", f"{derniere_date:%d/%m/%Y}")
    c2.metric("Dernier cours", fcfa(dernier_cours))


# ============================================================================= ACTIONNAIRE
elif page == "Actionnaire":
    bandeau("Mon cours pour la prochaine séance", "Le prix attendu de l'action Sonatel et la zone où il devrait rester")

    prochain_div = [d for d in DATES_DIV if derniere_date < pd.Timestamp(d) <= derniere_date + pd.Timedelta(days=7)]
    dividende = st.toggle("Un dividende est détaché à la prochaine séance", value=bool(prochain_div),
                          help="Ce jour-là, le cours baisse en général d'environ le montant du dividende versé.")
    if prochain_div:
        st.caption(f"Un détachement de dividende est annoncé pour le {pd.Timestamp(prochain_div[0]):%d/%m/%Y}.")
    m2 = previsions(MODELE_PUBLIE)
    nouvelles, erreurs = prevoir_nouvelles_seances(serie, FIN_TEST, (m2["vrai"] - m2["pred"]).values)
    if nouvelles is not None:
        m2 = pd.concat([m2[nouvelles.columns.intersection(m2.columns)], nouvelles])
    r, r_bas, r_haut = prevoir(serie, erreurs, dividende)
    cours_prevu = dernier_cours * (1 + r)
    bas, haut = dernier_cours * (1 + r_bas), dernier_cours * (1 + r_haut)
    fiabilite = RES.loc[MODELE_PUBLIE, "Couverture 90 % (%)"]

    c1, c2, c3 = st.columns(3)
    c1.metric(f"Dernier cours ({derniere_date:%d/%m/%Y})", fcfa(dernier_cours))
    c2.metric("Cours attendu", fcfa(cours_prevu), f"{cours_prevu - dernier_cours:+.0f} FCFA")
    c3.metric("Zone probable", f"{nombre(bas)} – {nombre(haut)}")

    st.success(f"À la prochaine séance, le cours de Sonatel devrait rester **entre {fcfa(bas)} et {fcfa(haut)}**. "
               f"Sur les deux années du test, le vrai cours est resté dans une zone comme celle-ci "
               f"**environ {round(fiabilite / 10):.0f} fois sur 10**.")

    st.subheader("Ce que cela représente pour mes actions")
    nb = st.number_input("Nombre d'actions Sonatel que je possède", min_value=0, value=100, step=10)
    if nb:
        c1, c2, c3 = st.columns(3)
        c1.metric("Valeur aujourd'hui", fcfa(nb * dernier_cours))
        c2.metric("Valeur basse probable", fcfa(nb * bas), f"{nb * (bas - dernier_cours):+,.0f} FCFA".replace(",", " "))
        c3.metric("Valeur haute probable", fcfa(nb * haut), f"{nb * (haut - dernier_cours):+,.0f} FCFA".replace(",", " "))

    st.subheader("Vérifier la prochaine séance")
    vrai = st.number_input("Après la séance, entrez le cours de clôture publié par la BRVM (FCFA)",
                           min_value=0.0, value=0.0, step=5.0)
    if vrai > 0:
        if bas <= vrai <= haut:
            st.success(f"{fcfa(vrai)} est **dans la zone probable** : c'est une séance normale.")
        else:
            cote = "au-dessus" if vrai > haut else "en dessous"
            st.warning(f"{fcfa(vrai)} est **{cote} de la zone probable** : c'est une séance inhabituelle. "
                       "Cherchez une information récente sur Sonatel ou sur le marché (résultats, dividende, annonce…).")

    st.subheader("Les 60 dernières séances")
    t = m2.iloc[-60:]
    fig, ax = graphique()
    ax.fill_between(t.index, t["cours_bas"], t["cours_haut"], color=ORANGE, alpha=0.35, label="zone probable")
    ax.plot(t.index, t["cours_vrai"], color="white", lw=1.6, label="cours réel")
    ax.set_ylabel("FCFA")
    ax.legend(loc="upper left", fontsize=8)
    fig.autofmt_xdate()
    st.pyplot(fig)
    dedans = ((t["cours_vrai"] >= t["cours_bas"]) & (t["cours_vrai"] <= t["cours_haut"])).mean() * 100
    st.caption(f"Sur ces 60 séances, le vrai cours est resté dans la zone probable {dedans:.0f} % du temps.")

    fiche = (f"FICHE DE PRÉVISION – SONATEL (SNTS)\n"
             f"Après la séance du {derniere_date:%d/%m/%Y}\n"
             f"Dernier cours : {dernier_cours:.0f} FCFA\n"
             f"Cours attendu à la prochaine séance : {cours_prevu:.0f} FCFA\n"
             f"Zone probable : {bas:.0f} – {haut:.0f} FCFA (environ {round(fiabilite / 10):.0f} fois sur 10)\n"
             f"Pour {nb} actions : entre {nb * bas:,.0f} et {nb * haut:,.0f} FCFA\n".replace(",", " ") +
             "Cette prévision est une aide à la décision, pas un conseil d'achat ou de vente.\n")
    st.download_button("Télécharger ma fiche", fiche, "fiche_prevision_sonatel.txt", use_container_width=True)
    st.caption("Cette prévision est une aide à la décision. Ce n'est pas un conseil d'achat ou de vente.")


# ============================================================================= ANALYSTE BRVM
elif page == "Analyste de la BRVM":
    bandeau("La série Sonatel, corrigée et documentée", "Cours ajustés, rendements et journal des corrections")
    r = serie["r"] * 100
    c1, c2, c3 = st.columns(3)
    c1.metric("Séances (rendements)", nombre(len(serie)))
    c2.metric("Écart-type du rendement", f"{virgule(r.std(), 2)} %")
    c3.metric("Valeur échangée (médiane)", f"{nombre(serie['volume_fcfa'].median() / 1e6)} M FCFA")

    annees = list(serie.index.year.unique())
    debut, fin = st.select_slider("Période affichée", options=annees, value=(annees[0], annees[-1]))
    s = serie[(serie.index.year >= debut) & (serie.index.year <= fin)]

    st.subheader("Le cours ajusté")
    fig, ax = graphique()
    ax.plot(s.index, s["cloture"], color=BLEU, lw=1.2, label="cours de clôture ajusté")
    d = s[s["dividende"] == 1]
    ax.scatter(d.index, d["cloture"], color=ORANGE, marker="v", s=50, zorder=3, label="jour de dividende")
    ax.set_ylabel("FCFA (base actuelle)")
    ax.legend(loc="upper left", fontsize=8)
    st.pyplot(fig)
    st.caption("Les cours d'avant le 26/10/2026 sont divisés par 10 pour tenir compte du fractionnement (1 pour 10).")

    st.subheader("Les rendements quotidiens")
    fig, ax = graphique()
    ax.bar(s.index, s["r"] * 100, width=2, color=np.where(s["r"] >= 0, VERT, ROUGE))
    ax.set_ylabel("rendement (%)")
    st.pyplot(fig)
    h, b, z = (s["r"] > 0).mean() * 100, (s["r"] < 0).mean() * 100, (s["r"] == 0).mean() * 100
    st.write(f"Hausses : **{virgule(h, 1)} %** des séances · baisses : **{virgule(b, 1)} %** · "
             f"sans changement : **{virgule(z, 1)} %**")

    st.subheader("Les 5 plus fortes variations de la période")
    fortes = s.reindex(s["r"].abs().sort_values(ascending=False).index[:5])
    st.table(pd.DataFrame({"Cours (FCFA)": [nombre(v) for v in fortes["cloture"]],
                           "Rendement (%)": [virgule(v * 100, 2) for v in fortes["r"]],
                           "Jour de dividende": ["oui" if v else "non" for v in fortes["dividende"]]},
                          index=fortes.index.strftime("%d/%m/%Y")))

    st.subheader("Le journal des corrections")
    if JOURNAL is not None:
        st.table(JOURNAL.set_index(JOURNAL.columns[0]))
    else:
        st.write("Fichier journal_des_corrections.csv absent du dossier « donnees ».")
    st.download_button("Télécharger la série corrigée (CSV)",
                       serie[["cloture", "volume_titres", "volume_fcfa", "dividende", "r"]].to_csv(),
                       "serie_sonatel_corrigee.csv", "text/csv")


# ============================================================================= ANALYSTE FINANCIER
elif page == "Analyste financier":
    bandeau("Quelle méthode de prévision utiliser ?", "Huit méthodes comparées avec la même règle")
    st.caption("Ces résultats viennent du test du mémoire. Pour les recalculer avec de nouvelles données, "
               "relancez le notebook dans Google Colab.")
    st.write(f"Huit méthodes comparées avec la même règle, sur {len(previsions(MODELES[0]))} séances de test "
             f"(du {PREV['date_cible'].min():%d/%m/%Y} au {PREV['date_cible'].max():%d/%m/%Y}), "
             "prévues pas à pas sans jamais regarder l'avenir.")

    tab = RES[["MAE (%)", "RMSE (%)", "MASE", "Bonne direction (%)", "Couverture 90 % (%)", "Largeur fourchette (FCFA)"]].copy()
    tab.columns = ["MAE (%)", "RMSE (%)", "MASE", "Bonne direction (%)", "Couverture (%)", "Largeur (FCFA)"]
    for col, d in [("MAE (%)", 3), ("RMSE (%)", 3), ("MASE", 3), ("Bonne direction (%)", 1), ("Couverture (%)", 1),
                   ("Largeur (FCFA)", 0)]:
        tab[col] = [virgule(v, d) for v in tab[col]]
    st.table(tab)
    st.caption("MAE : erreur moyenne. RMSE : pénalise les grosses erreurs. MASE < 1 : meilleur que le modèle naïf.")

    st.success("**À retenir.** Aucune méthode ne bat le modèle naïf (« demain = aujourd'hui ») sur l'erreur moyenne. "
               "La moyenne pondérée (M6) a la plus petite RMSE, mais l'écart est très petit et non significatif. "
               "À une séance, une méthode complexe n'apporte rien de plus qu'une règle simple.")

    mesure = st.radio("Erreur affichée", ["MAE (%)", "RMSE (%)"], horizontal=True)
    v = RES[mesure].sort_values()
    fig, ax = graphique()
    ax.barh(v.index, v.values, color=[ORANGE if n == "M0 Naïf" else BLEU for n in v.index])
    ax.set_xlim(v.min() * 0.97, v.max() * 1.01)
    ax.invert_yaxis()
    ax.set_xlabel(mesure)
    st.pyplot(fig)
    st.caption("L'axe ne commence pas à zéro : les écarts réels sont très petits.")

    st.subheader("Trimestre par trimestre")
    p = PREV.copy()
    p["erreur"] = (p["vrai"] - p["pred"]).abs() * 100
    p["trimestre"] = p["date_cible"].dt.to_period("Q").astype(str)
    trim = p.pivot_table(index="modele", columns="trimestre", values="erreur", aggfunc="mean").reindex(MODELES)
    choix = st.multiselect("Méthodes", MODELES, default=["M0 Naïf", "M2 XGBoost", "M6 Moyenne pondérée (parallèle)"]
                           if "M6 Moyenne pondérée (parallèle)" in MODELES else MODELES[:3])
    fig, ax = graphique()
    for n in choix:
        ax.plot(trim.columns, trim.loc[n], marker="o", label=n)
    ax.set_ylabel("MAE (%)")
    ax.legend(fontsize=7)
    st.pyplot(fig)

    st.subheader("Marché calme ou agité")
    df = variables(serie)
    seuil = df.loc[:FIN_ENTRAINEMENT, "ect20"].quantile(0.75)          # seuil fixé sur l'entraînement
    ect_veille = df["ect20"]
    lignes = []
    for n in MODELES:
        t = previsions(n)
        dates_t = serie.index[serie.index.get_indexer(t.index) - 1]     # séance t (la veille de la date prévue)
        agitee = (ect_veille.loc[dates_t] > seuil).values
        e = (t["vrai"] - t["pred"]).abs().values * 100
        lignes.append({"Méthode": n, "MAE calme (%)": virgule(e[~agitee].mean()),
                       "MAE agitée (%)": virgule(e[agitee].mean()),
                       "Rapport agitée / calme": virgule(e[agitee].mean() / e[~agitee].mean(), 2)})
    st.table(pd.DataFrame(lignes).set_index("Méthode"))
    st.caption("Quand le marché s'agite, toutes les méthodes se trompent davantage, de la même façon.")


# ============================================================================= CHERCHEUR
else:
    bandeau("Méthode, tests et reproductibilité", "Pour vérifier et refaire le travail")
    st.markdown(
        "- **Données** : dépôt public github.com/blakro/brvm (licence MIT), version du 13/11/2026 (commit 3e60b93).\n"
        "- **Découpage dans l'ordre du temps** : entraînement 2015-2022 · validation 2023-2024 · "
        "test du 02/01/2025 au 06/11/2026.\n"
        "- **Évaluation pas à pas (walk-forward)** : modèles ré-estimés toutes les 20 séances, sur le seul passé.\n"
        "- **Cible** : le rendement de la séance suivante ; cours prévu = dernier cours × (1 + rendement prévu).\n"
        "- **Fourchette à 90 %** : valeurs à 5 % et 95 % des 250 dernières erreurs du modèle.\n"
        "- **Règle de décision fixée à l'avance** pour H1 et H2. Graine aléatoire : 42.")

    st.subheader("Les écarts sont-ils réels ?")
    st.write("Test de Diebold-Mariano (correction de Harvey et al., 1997) contre le modèle naïf, "
             "avec la correction de Holm (1979) pour les comparaisons multiples.")
    naif = MODELES[0]
    e0 = (previsions(naif)["vrai"] - previsions(naif)["pred"]).values
    bouge = (previsions(naif)["vrai"] != 0).values
    lignes, p_mae, p_rmse, p_bouge = [], {}, {}, {}
    for n in MODELES[1:]:
        e = (previsions(n)["vrai"] - previsions(n)["pred"]).values
        p_mae[n], p_rmse[n] = test_dm(e, e0, "abs"), test_dm(e, e0, "carre")
        p_bouge[n] = test_dm(e[bouge], e0[bouge], "abs")
    h_mae, h_rmse = holm(p_mae), holm(p_rmse)
    tab = pd.DataFrame({"MAE : p (Holm)": [f"{pval(p_mae[n])} ({pval(h_mae[n])})" for n in p_mae],
                        "RMSE : p (Holm)": [f"{pval(p_rmse[n])} ({pval(h_rmse[n])})" for n in p_rmse],
                        "MAE, séances où le cours bouge : p": [pval(p_bouge[n]) for n in p_bouge]},
                       index=list(p_mae))
    st.table(tab)
    st.caption(f"Une p-value inférieure à 0,05 indique un écart significatif. Le cours n'a pas bougé dans "
               f"{virgule(100 * (1 - bouge.mean()), 1)} % des séances du test : ces jours-là, le naïf ne se trompe pas.")

    st.subheader("Les réponses aux hypothèses")
    c1, c2 = st.columns(2)
    c1.info("**H1 – Précision : partiellement vérifiée.** M6 et M4 font un peu mieux que le meilleur modèle seul "
            "sur la RMSE, pas sur la MAE, et le gain n'est pas significatif.")
    c2.info("**H2 – Robustesse : non vérifiée.** Le meilleur hybride n'est pas plus stable d'un trimestre à l'autre "
            "que le meilleur modèle seul.")

    st.subheader("Toutes les données")
    c1, c2, c3 = st.columns(3)
    c1.download_button("Prévisions des 8 modèles", PREV.drop(columns=["vrai", "pred"]).to_csv(index=False),
                       "previsions_test.csv", "text/csv")
    c2.download_button("Tableau des résultats", RES.to_csv(), "resultats_test.csv", "text/csv")
    c3.download_button("Série corrigée", serie.to_csv(), "serie_sonatel_corrigee.csv", "text/csv")
    st.caption("Code complet : notebook « Systeme_data_science_Sonatel.ipynb », à exécuter dans Google Colab.")
