# Le processus d'Ornstein–Uhlenbeck appliqué à EUR/USD
 
### *Le retour vers la moyenne décrit-il la dynamique des variations de EUR/USD ?*
 
![Python](https://img.shields.io/badge/Python-3.9%2B-blue)
![Jupyter](https://img.shields.io/badge/Notebook-Jupyter-orange)
![Sujet](https://img.shields.io/badge/Sujet-Processus%20stochastiques%20%7C%20Finance%20quantitative-informational)
![Licence](https://img.shields.io/badge/Licence-MIT-green)
 
> Projet éducatif de data science : théorie du processus d'Ornstein–Uhlenbeck (OU), estimation par maximum de vraisemblance (EMV), simulation de Monte Carlo et test critique du modèle sur 19 ans de données journalières EUR/USD.
 
📄 Présentation : [`presentation/Ornstein_Uhlenbeck_EURUSD.pptx`](presentation/Ornstein_Uhlenbeck_EURUSD.pptx)

📓 Notebook : [`notebooks/OU_EURUSD_Kaggle_Historical_Data.ipynb`](notebooks/OU_EURUSD_Kaggle_Historical_Data.ipynb)

🇬🇧 English version: [`README.md`](README.md)
 
---
 
## Sommaire
 
1. [Problématique](#1-problématique)
2. [Résultats principaux](#2-résultats-principaux)
3. [Le processus d'Ornstein–Uhlenbeck](#3-le-processus-dornsteinuhlenbeck)
4. [Données](#4-données)
5. [Méthodologie](#5-méthodologie)
6. [Résultats](#6-résultats)
7. [Figures et légendes](#7-figures-et-légendes)
8. [Limites](#8-limites)
9. [Perspectives](#9-perspectives)
10. [Structure du dépôt](#10-structure-du-dépôt)
11. [Installation et exécution](#11-installation-et-exécution)
12. [Références](#12-références)
13. [Auteur](#13-auteur)
 
---
 
## 1. Problématique
 
Le processus OU est le modèle de référence en temps continu du **retour vers la moyenne** : une variable est rappelée vers un niveau d'équilibre. Ce projet pose une question précise :
 
> **Le retour vers la moyenne, modélisé par le processus OU, décrit-il correctement les variations journalières du taux EUR/USD ?**
 
L'objectif est à la fois pédagogique (démontrer et implémenter chaque étape) et critique (tester l'ajustement du modèle au lieu de le supposer).
 
## 2. Résultats principaux
 
| Diagnostic | Résultat | Interprétation |
|---|---|---|
| Autocorrélation des variations (retards 1 à 20) | Tous \|ACF\| < 0,036 ; retard 1 = **−0,023** | Quasiment aucune dépendance temporelle |
| Coefficient de la régression AR(1) `b` | **−0,0234** (doit être dans ]0, 1[ pour un OU) | `θ = −ln(b)/Δt` **non défini** |
| EMV du processus OU (L-BFGS-B, borné) | `θ` et `σ` **atteignent leurs bornes** (100 et 10) | Pas d'optimum intérieur trouvé |
| Queues épaisses | Kurtosis = **6,83** (loi normale = 3) | Bruit gaussien trop léger en queues |
 
**Conclusion.** Les variations journalières de EUR/USD se comportent comme un **bruit quasi blanc centré en zéro** plutôt que comme un processus à mémoire avec retour vers la moyenne. Le modèle OU est un excellent outil d'apprentissage, mais sur cette série il n'apporte pas de preuve statistique d'un mécanisme de retour vers la moyenne.
 
> **Remarque sur l'EMV.** Les valeurs `θ = 100` et `σ = 10` sont des valeurs de borne, pas un vrai maximum. Un test de cohérence montre que la vraisemblance continue de croître quand `θ → ∞` (limite « bruit blanc » du modèle OU) : ce sont les bornes qui arrêtent l'optimiseur. Il ne faut donc **pas** lire ces valeurs comme un « retour très rapide vers la moyenne » ; elles traduisent l'absence de structure à capter à cette fréquence. La régression AR(1) confirme ce résultat.
 
## 3. Le processus d'Ornstein–Uhlenbeck
 
**Équation différentielle stochastique**
 
```
dX_t = θ (μ − X_t) dt + σ dW_t
```
 
| Symbole | Signification |
|---|---|
| `θ > 0` | vitesse de retour vers la moyenne |
| `μ` | moyenne de long terme |
| `σ > 0` | volatilité (intensité du bruit) |
| `W_t` | mouvement brownien |
 
**Solution exacte** (facteur intégrant `e^{θt}` et formule du produit d'Itô)
 
```
X_T = X_0 e^{−θT} + μ (1 − e^{−θT}) + σ ∫₀ᵀ e^{−θ(T−s)} dW_s
```
 
**Moments**
 
```
E[X_T]   = μ + (X_0 − μ) e^{−θT}          →  μ  quand T → ∞
Var[X_T] = σ² / (2θ) · (1 − e^{−2θT})     →  σ² / (2θ)
```
 
**Densité conditionnelle** : `X_{t+Δt} | X_t ~ N(m_t, v_t)` avec
 
```
m_t = X_t e^{−θΔt} + μ (1 − e^{−θΔt})
v_t = σ² / (2θ) · (1 − e^{−2θΔt})
```
 
**Discrétisation d'Euler–Maruyama** (utilisée pour la simulation)
 
```
X_{t+Δt} = X_t + θ (μ − X_t) Δt + σ √Δt · ε_t ,   ε_t ~ N(0, 1)
```
 
**Lien avec AR(1).** La discrétisation exacte s'écrit `X_{t+1} = a + b X_t + ε` avec `b = e^{−θΔt}` et `a = μ(1 − b)`, d'où `θ = −ln(b)/Δt`. Cela fournit une vérification indépendante de l'EMV.
 
## 4. Données
 
- **Source :** jeu de données Kaggle *Historical Data* (`Historical Data.csv`), 22 colonnes de taux de change journaliers cotés contre l'USD.
- **Série utilisée :** uniquement la colonne `USD/EUR`, inversée pour obtenir `EUR/USD = 1 / (USD/EUR)`.
- **Variable modélisée :** variation journalière en pourcentage
  `r_t = 100 × (EURUSD_t / EURUSD_{t−1} − 1)`
- **Échantillon :** 6 543 observations journalières, du 17/05/2006 au 12/12/2025.
- **Pas de temps :** `Δt = 1/252` année (252 jours de marché par an).
 
| Statistique (variation journalière, %) | Valeur |
|---|---|
| Moyenne | −0,000088 |
| Écart-type | 0,5066 |
| Minimum / Maximum | −2,7719 / 3,3693 |
| Asymétrie (skewness) | 0,175 |
| Kurtosis (Pearson) | 6,829 |
 
> Le jeu de données brut n'est pas redistribué ici. Téléchargez `Historical Data.csv` depuis Kaggle et placez-le dans `data/`.
 
## 5. Méthodologie
 
1. **Théorie :** solution, espérance, variance et densité de transition du processus OU.
2. **Simulation :** fonction `simulate_ou_process` (Euler–Maruyama) et visualisation des trajectoires.
3. **Préparation des données :** construction de EUR/USD, variations journalières, statistiques descriptives.
4. **Estimation (EMV) :** maximisation de la log-vraisemblance exacte
   `ℓ(θ, μ, σ) = Σ log f(X_{t+1} | X_t ; θ, μ, σ)` en minimisant `−ℓ` avec `scipy.optimize.minimize` (L-BFGS-B, bornes `θ ∈ [1e-6, 100]`, `σ ∈ [1e-6, 10]`).
5. **Diagnostics :** autocorrélation empirique (20 retards), régression AR(1), comparaison données réelles / trajectoire OU simulée.
6. **Scénarios à 2 mois :** Monte Carlo (500 trajectoires, 42 jours de marché) qui donne une *distribution de scénarios*, pas une prévision ponctuelle.
 
## 6. Résultats
 
**EMV sur les variations journalières**
 
| Paramètre | Estimation | Commentaire |
|---|---|---|
| `θ` | 100,000 | borne supérieure atteinte |
| `μ` | 0,000365 | ≈ 0 |
| `σ` | 10,000 | borne supérieure atteinte |
| Log-vraisemblance | −6321,73 | |
 
**Vérification par AR(1)**
 
| Grandeur | Valeur |
|---|---|
| `b` | −0,023378 |
| `a` | 0,000046 |
| `θ = −ln(b)/Δt` | non défini (`b < 0`) |
| `μ = a / (1 − b)` | 0,000045 |
 
**Monte Carlo à ~2 mois (42 jours, 500 trajectoires, départ à la dernière observation)**
 
| Statistique | Valeur (%) |
|---|---|
| Moyenne des valeurs finales | 0,0357 |
| Écart-type des valeurs finales | 0,7621 |
| Quantile 5 % | −1,2189 |
| Quantile 95 % | 1,3136 |
 
Ces scénarios sont conditionnels aux hypothèses du modèle et ne constituent **pas** une prévision du futur taux EUR/USD.
 
## 7. Figures et légendes
 
Exportez les figures du notebook dans `docs/figures/` avec les noms ci-dessous pour que les légendes correspondent.
 
| N° | Fichier | Légende |
|---|---|---|
| 1 | `fig01_ou_simulation_demo.png` | **Trajectoire OU simulée (Euler–Maruyama).** Exemple avec θ = 1,5, μ = 0, σ = 0,25, X₀ = 0,8, T = 10 ans, Δt = 1/252. La trajectoire est rappelée vers μ puis fluctue autour. |
| 2 | `fig02_eurusd_rate.png` | **Taux de change EUR/USD, 2006–2025.** Taux journalier reconstruit par 1/(USD/EUR). Le niveau montre de longues tendances et des changements de régime. |
| 3 | `fig03_normal_standard.png` | **Densité de la loi normale N(0, 1).** Loi de référence du bruit gaussien des accroissements browniens. |
| 4 | `fig04_normal_estimated.png` | **Densité normale à paramètres empiriques.** N(μ̂, σ̂²) avec μ̂ ≈ 0 et σ̂ ≈ 0,507 % estimés sur les variations journalières EUR/USD. |
| 5 | `fig05_conditional_density_example.png` | **Densité conditionnelle OU (paramètres illustratifs).** Loi de X_{t+Δt} sachant X_t = 0,5 ; trait pointillé = espérance conditionnelle. |
| 6 | `fig06_conditional_density_fitted.png` | **Densité conditionnelle OU avec paramètres estimés.** Tirets = espérance conditionnelle, pointillés = valeur actuelle. |
| 7 | `fig07_real_vs_ou.png` | **Variations réelles EUR/USD, ajustement OU et une trajectoire simulée.** Zones grisées : crise de 2008, choc COVID-19 de 2020 et année 2021. Les variations réelles présentent des grappes de volatilité que le OU à σ constant ne reproduit pas. |
| 8 | `fig08_acf.png` | **Autocorrélation des variations journalières (retards 1 à 20).** Tous les coefficients sont proches de zéro : pas de mémoire exploitable. |
| 9 | `fig09_mc_2months.png` | **Scénarios Monte Carlo sur ~2 mois.** 20 trajectoires sur 500, moyenne des scénarios et bande 5 %–95 %. La bande montre l'incertitude du modèle, pas une garantie. |
| 10 | `fig10_final_distribution.png` | **Distribution des valeurs finales après ~2 mois.** Histogramme des 500 points d'arrivée avec densité normale ajustée. |
| 11 | `fig11_ar1_scatter.png` | **Régression AR(1), X(t+1) en fonction de X(t).** La droite est quasi horizontale (b = −0,023) : pas de dépendance de type retour à la moyenne. |
 
## 8. Limites
 
- **Stationnarité.** Les paramètres estimés sur 2006–2025 peuvent ne pas être valables dans d'autres régimes.
- **Bruit gaussien.** Le kurtosis observé (6,83) révèle des queues épaisses ; les sauts ne sont pas modélisés.
- **Paramètres constants.** `θ`, `μ`, `σ` sont fixes alors que la volatilité varie nettement (2008, 2020).
- **Sensibilité à la période.** Une autre fenêtre donnerait d'autres estimations.
- **Absence de facteurs économiques.** Banques centrales, taux d'intérêt, inflation et géopolitique ne sont pas pris en compte.
- **Précision des données.** Les cotations `USD/EUR` semblent arrondies à trois décimales, ce qui crée des paliers discrets et de nombreuses variations exactement nulles (médiane = 0).
- **Optimisation.** L'algorithme L-BFGS-B borné s'arrête aux bornes sur cette série (voir la remarque des résultats principaux).
- **Portée.** Projet éducatif : aucune stratégie de trading ni conseil en investissement.
 
## 9. Perspectives
 
- Appliquer le modèle OU au **niveau ou au log-niveau** de EUR/USD (et non aux variations) et tester la stationnarité (ADF / KPSS).
- Relancer l'EMV avec un optimiseur **reparamétré ou non borné** et fournir erreurs standard / intervalles de confiance.
- Remplacer le bruit gaussien par une loi **de Student** et ajouter une volatilité de type **GARCH**.
- Estimation **sur fenêtre glissante** et modèles à changement de régime pour suivre l'évolution de `θ`.
- Extension à l'**arbitrage statistique** sur des spreads entre actifs liés.
 
## 10. Structure du dépôt
 
```
.
├── README.md
├── README.fr.md
├── LICENSE
├── requirements.txt
├── data/
│   └── README.md                # où télécharger Historical Data.csv
├── notebooks/
│   └── OU_EURUSD_Kaggle_Historical_Data.ipynb
├── presentation/
│   └── Ornstein_Uhlenbeck_EURUSD.pptx
└── docs/
    └── figures/                 # figures exportées (voir section 7)
```
 
## 11. Installation et exécution
 
```bash
git clone https://github.com/<votre-pseudo>/<votre-depot>.git
cd <votre-depot>
python -m venv .venv && source .venv/bin/activate    # Windows : .venv\Scripts\activate
pip install -r requirements.txt
```
 
1. Téléchargez `Historical Data.csv` depuis le jeu de données Kaggle et placez-le dans `data/`.
2. Dans le notebook, définissez `file_path = "data/Historical Data.csv"`.
3. Lancez `jupyter notebook` et exécutez le notebook de haut en bas.
 
**`requirements.txt`**
 
```
numpy
pandas
matplotlib
scipy
jupyter
```
 
## 12. Références
 
- Uhlenbeck, G. E. & Ornstein, L. S. (1930). *On the Theory of the Brownian Motion*. Physical Review, 36(5), 823–841.
- Øksendal, B. *Stochastic Differential Equations: An Introduction with Applications*. Springer.
- Jeu de données Kaggle *Historical Data* (taux de change journaliers contre l'USD).
 
## 13. Auteur
 
**Ouederni Esra**, Master 1 Data Science, Faculté des Sciences de Monastir.
Contact : <email> · [LinkedIn](https://www.linkedin.com/in/wederni-isra-160935332/)
 
## Licence
 
Publié sous licence MIT. Voir `LICENSE`.
 
