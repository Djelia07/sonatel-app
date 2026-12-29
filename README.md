# Application Streamlit – Prévision du cours de Sonatel (BRVM)

Mémoire de Master 2 Data Science et IA (ISI) – Djelia Ndiaye.

Une page pour chaque acteur (menu « Je suis… » à gauche) :
- **Actionnaire** : le cours attendu à la prochaine séance, la zone probable, la valeur de ses actions, et une vérification après la séance.
- **Analyste de la BRVM** : la série corrigée, ses graphiques et le journal des corrections.
- **Analyste financier** : les huit méthodes comparées avec la même règle.
- **Chercheur** : la méthode, les tests statistiques (Diebold-Mariano, Holm) et les données.

## Lancer l'application (VS Code ou terminal)
1. Ouvrir ce dossier dans VS Code, puis Terminal → Nouveau terminal.
2. Une seule fois : `pip install -r requirements.txt`
3. Lancer : `streamlit run app.py` (le navigateur s'ouvre sur http://localhost:8501)
4. Arrêter : Ctrl + C dans le terminal.

## Mise à jour automatique des données
À chaque lancement (et au plus toutes les 6 heures), l'application télécharge les derniers cours publiés dans le dépôt
public github.com/blakro/brvm, les corrige avec les mêmes règles que le notebook (séances recopiées, fractionnement,
dividendes), refait les prévisions des nouvelles séances pas à pas et calcule la prévision de la prochaine séance.
Le bouton « Mettre à jour maintenant », dans le menu à gauche, force le téléchargement.
Sans connexion internet, l'application utilise les fichiers du dossier `donnees` (résultats du mémoire, jusqu'au 06/11/2026).
Les pages « Analyste financier » et « Chercheur » montrent toujours les résultats du test du mémoire.

## Mettre à jour les fichiers du dossier donnees
Relancer le notebook dans Google Colab, puis copier les 4 fichiers du dossier `donnees` de `donnees_application.zip`
dans le dossier `donnees` de l'application (serie_sonatel_corrigee.csv, previsions_test.csv, resultats_test.csv,
journal_des_corrections.csv).

Cette application est une aide à la décision, pas un conseil d'achat ou de vente.
