# Prédiction du départ des clients d'une banque et IA générative pour la rétention

Projet d'analyse de données de bout en bout : repérer à l'avance les clients d'une banque qui risquent de résilier leur carte de crédit, expliquer pourquoi, puis préparer avec l'IA générative des messages de rétention et des fiches pour les conseillers, encadrés par des garde-fous automatiques.

Projet individuel réalisé dans le cadre du titre RNCP *Expert en ingénierie des données* (École Hexagone, Bloc 2 — Analyse de données et IA générative).

**Stack :** Python · pandas · scikit-learn · SciPy · matplotlib / seaborn · yfinance · API Anthropic (LLM) · HTML / JavaScript (tableau de bord)

## Résultats clés

Données : 10 127 clients, 19 variables explicatives, 16 % de clients partis (classes déséquilibrées).

| Modèle final : Random Forest, sans variables sensibles | Jeu de test |
|---|---|
| AUC-ROC | 0,984 |
| AUC-PR | 0,930 |
| Rappel (clients partis détectés) | 91 % |
| Précision | 83 % |
| F1 | 0,87 |

- **Utilité métier :** les 20 % de clients au score le plus élevé regroupent 95 % des départs ; sur les 10 % les plus risqués, le modèle repère 5,9 fois plus de départs qu'un ciblage au hasard.
- **Équité :** le genre, l'âge, la situation familiale et le nombre de personnes à charge ont été retirés du modèle final, pour une perte d'AUC de 0,001 seulement. L'écart de rappel entre hommes et femmes est de 0,2 point ; il atteint 16 points entre tranches d'âge, un point à surveiller.
- **Explicabilité :** les signaux les plus forts sont le nombre et le montant des transactions sur 12 mois et leur évolution entre le premier et le dernier trimestre.
- **Sobriété :** le temps d'entraînement et une estimation de l'énergie et du CO₂ sont mesurés pour chaque modèle.

![Tableau de bord conseiller](figures/d1_dashboard_conseiller.png)

![Courbes ROC et précision-rappel](figures/13_roc_pr.png)

## Contenu

| Partie | Ce qui est fait | Fichier |
|---|---|---|
| 1. Analyse et modélisation | Préparation et typage des données, analyse exploratoire, ACP, AFD et AFC, régression logistique vs arbre de décision vs Random Forest, validation croisée, seuil de décision, calibration, courbes de gains, segmentation des clients par niveau de risque | `01_projet_churn.ipynb` |
| 2. Données externes | Extraction et visualisation de cours de bourse (Tesla, Stellantis) avec yfinance pour enrichir l'analyse d'un contexte de marché | `02_cotations_marches.ipynb` |
| 3. IA générative | Cas d'usage (message de rétention, fiche de préparation du conseiller), prototype LLM via l'API Anthropic comparé à un gabarit classique, garde-fous et grille d'évaluation | `03_ia_generative.ipynb` |
| Tableau de bord | « Radar Rétention » : vues conseiller, manager, client et mobile | `dash/index.html` |

## IA générative : garde-fous

Le modèle prédictif décide **qui** contacter ; le LLM aide seulement à **rédiger**. Chaque texte généré est vérifié par du code avant d'être proposé au conseiller :

- **Conformité :** rejet de tout texte qui révèle le score ou le risque de départ, promet une offre, un taux ou une gratuité, ou mentionne une donnée personnelle sensible.
- **Anti-hallucination :** chaque nombre du texte doit figurer dans les faits fournis au modèle.
- **Repli maîtrisé :** si le LLM échoue ou enfreint une règle, le message du gabarit classique est utilisé.
- **Évaluation :** lisibilité en français (Kandel et Moles), longueur, pertinence métier, conformité, inclusivité et jetons consommés, plus une grille de relecture humaine.

> Dans la version publiée, le notebook 3 a été exécuté **sans clé API** : seuls le gabarit, les garde-fous et la grille d'évaluation ont des résultats. La génération par LLM s'active en définissant `ANTHROPIC_API_KEY`.

## Lancer le projet

```bash
pip install -r requirements.txt
# Télécharger BankChurners.csv depuis Kaggle et le placer dans data/
jupyter notebook   # exécuter 01, puis 02 (accès Internet), puis 03
export ANTHROPIC_API_KEY=...   # optionnel, pour la génération par LLM dans le notebook 3
python -m http.server --directory dash   # tableau de bord sur http://localhost:8000
```

Données : [Credit Card customers — Kaggle (S. Goyal)](https://www.kaggle.com/sakshigoyal7/credit-card-customers). Le fichier n'est pas inclus dans ce dépôt.
