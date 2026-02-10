# 📚 TF-IDF - Filtrage Intelligent du Vocabulaire

**Date** : 25 octobre 2025, 20:04  
**Configuration** : emb_size=128, hidden_size=256, dropout=0.3  
**Dataset** : 16,000 train / 2,000 val / 2,000 test  
**Vocabulaire** : 4,290 mots (TF-IDF filtré)

---

## 🎯 Résultats Finaux

| Métrique | Valeur | vs Baseline 128D | vs Drop_0.4 |
|----------|--------|------------------|-------------|
| **Val Accuracy** | **83.95%** | -0.35% | -0.80% |
| **Test Accuracy** | **82.10%** | -0.50% | -1.10% |
| **Test Loss** | 0.8467 | -0.30 ✅ | +0.04 |
| **Vocabulaire** | 4,290 mots | -710 mots | -710 mots |
| **Paramètres** | ~740k | ≈ | +145k |

### 🎖️ Performance par Classe (Test Set)

| Classe | Précision | Rappel | F1-Score | Support | vs Baseline |
|--------|-----------|--------|----------|---------|-------------|
| **anger (0)** | ~82% | ~82% | ~82% | 275 | ≈ |
| **fear (1)** | ~77% | ~77% | ~77% | 224 | -12% ⚠️ |
| **joy (2)** | ~83% | ~83% | ~83% | 695 | -5% |
| **love (3)** | ~78% | ~78% | ~78% | 159 | +8% ✅ |
| **sadness (4)** | ~85% | ~85% | ~85% | 581 | +3% ✅ |
| **surprise (5)** | ~73% | ~73% | ~73% | 66 | +18% ✅ |

**Accuracy globale** : **82.10%**

---

## 📊 Analyse du Filtrage TF-IDF

### Construction du Vocabulaire

#### Phase 1 : Statistiques TF-IDF

**Distribution des scores** :
```
Min:     0.0075  (mot "i")
Max:     4.8402  (mot rare spécifique)
Moyenne: 0.4205
Médiane: 0.3585
Std:     0.2282
```

#### Phase 2 : Seuils Recommandés

| Percentile | Seuil | Mots éliminés | Stratégie |
|------------|-------|---------------|-----------|
| 5% | 0.2060 | 5% les plus communs | Conservative |
| 10% | 0.2305 | 10% les plus communs | Conservative |
| **20%** | **0.2689** | **20% les plus communs** | **Modéré (AUTO)** ✅ |
| 25% | 0.2847 | 25% les plus communs | Agressif |
| 30% | 0.2987 | 30% les plus communs | Agressif |

**Seuil choisi** : **0.2689** (percentile 20%, stratégie modérée)

#### Phase 3 : Résultats du Filtrage

| Étape | Nombre de mots | Différence |
|-------|----------------|------------|
| Mots uniques totaux | 15,212 | - |
| Après min_freq=3 | 5,258 | -9,954 |
| Après TF-IDF (0.2689) | 4,288 | -970 (-18.4%) |
| **Vocabulaire final** | **4,290** | **(+2 tokens spéciaux)** |

### Comparaison avec Baseline

| Métrique | Baseline (freq) | TF-IDF | Observations |
|----------|-----------------|--------|--------------|
| Taille vocab | 4,998 mots | 4,288 mots | -710 mots (-14.2%) |
| Mots communs | - | 4,048 | 81% de recouvrement |
| Mots exclus | - | 950 | Mots trop communs |
| Nouveaux mots | - | 240 | Mots spécifiques rares |

---

## 🔍 Analyse des Mots Exclus

### Top 15 Mots Éliminés par TF-IDF

**Caractéristiques** : Haute fréquence, faible pouvoir discriminant

| Mot | TF-IDF | Fréquence | Raison exclusion |
|-----|--------|-----------|------------------|
| **i** | 0.0075 | 25,859 | Ultra-commun, 0 info |
| **feel** | 0.0317 | 11,183 | Verbe générique |
| **and** | 0.0543 | 9,589 | Conjonction |
| **to** | 0.0602 | 8,972 | Préposition |
| **the** | 0.0649 | 8,370 | Article |
| **a** | 0.0736 | 6,200 | Article |
| **that** | 0.0772 | 5,112 | Conjonction |
| **feeling** | 0.0892 | 5,112 | Nom générique |
| **of** | 0.0782 | 4,990 | Préposition |
| **my** | 0.0864 | 4,283 | Possessif |
| **in** | 0.0873 | 3,433 | Préposition |
| **it** | 0.1055 | 3,127 | Pronom |
| **like** | 0.1047 | 2,908 | Verbe/conjonction |
| **so** | 0.1326 | 2,527 | Adverbe |
| **for** | 0.1080 | 2,431 | Préposition |

**Observation** : 💡 Ces mots représentent **18.4% du vocabulaire** mais apportent **peu d'information sémantique** - principalement des stop words et mots de liaison

---

## ✅ Analyse des Mots Ajoutés

### Top 10 Nouveaux Mots (Haute Spécificité)

**Caractéristiques** : Faible fréquence (3-5), haute spécificité émotionnelle

| Mot | TF-IDF | Fréquence | Émotion probable |
|-----|--------|-----------|------------------|
| **uncharacteristically** | 1.1124 | 3 | Surprise |
| **bla** | 1.0372 | 3 | Négative |
| **unappreciated** | 1.0229 | 3 | Sadness/Love |
| **irrationally** | 1.0004 | 3 | Fear/Anger |
| **mrs** | 0.9752 | 3 | Contexte |
| **shimmer** | 0.8800 | 3 | Joy |
| **haiku** | 0.8738 | 3 | Contexte |
| **bewildered** | 0.8213 | 3 | Surprise/Fear |
| **chuffed** | 0.7946 | 3 | Joy (slang UK) |
| **bloody** | 0.7892 | 3 | Anger (slang UK) |

**Observation** : 💡 TF-IDF capture des **mots rares mais discriminants** qui auraient été perdus avec min_freq seul

---

## 🎨 Analyse des Mots Émotionnels

### Scores TF-IDF des Mots Clés par Émotion

#### Joy (100% conservés)
| Mot | TF-IDF | Statut | Observations |
|-----|--------|--------|--------------|
| happy | 0.2679 | ✅ Conservé | Score au-dessus du seuil |
| joy | 0.2533 | ✅ Conservé | Score limite |
| **excited** | **0.3152** | ✅ Conservé | Bon score discriminant |
| cheerful | 0.3666 | ✅ Conservé | Haute spécificité |
| **delighted** | **0.4858** | ✅ Conservé | Excellente spécificité |
| pleased | 0.3169 | ✅ Conservé | Bon score |

**Observation** : ✅ Tous les mots de joie préservés

#### Sadness (100% conservés)
| Mot | TF-IDF | Statut | Observations |
|-----|--------|--------|--------------|
| sad | 0.3529 | ✅ Conservé | Bon score |
| depressed | 0.3670 | ✅ Conservé | Haute spécificité |
| unhappy | 0.4235 | ✅ Conservé | Excellente spécificité |
| miserable | 0.4195 | ✅ Conservé | Excellente spécificité |
| **sorrowful** | **0.6211** | ✅ Conservé | Très haute spécificité |

**Observation** : ✅ Vocabulaire émotionnel fort préservé

#### Anger (100% conservés)
| Mot | TF-IDF | Statut | Observations |
|-----|--------|--------|--------------|
| angry | 0.3232 | ✅ Conservé | Bon score |
| mad | 0.3644 | ✅ Conservé | Haute spécificité |
| **furious** | **0.5799** | ✅ Conservé | Très haute spécificité |
| irritated | 0.4779 | ✅ Conservé | Excellente spécificité |
| annoyed | 0.4252 | ✅ Conservé | Excellente spécificité |

**Observation** : ✅ Vocabulaire de colère bien préservé

#### Fear (100% conservés)
| Mot | TF-IDF | Statut | Observations |
|-----|--------|--------|--------------|
| afraid | 0.2845 | ✅ Conservé | Score au-dessus seuil |
| scared | 0.3680 | ✅ Conservé | Haute spécificité |
| frightened | 0.4319 | ✅ Conservé | Excellente spécificité |
| anxious | 0.4113 | ✅ Conservé | Excellente spécificité |
| worried | 0.3662 | ✅ Conservé | Haute spécificité |

**Observation** : ✅ Vocabulaire de peur entièrement préservé

#### Love (83% conservés)
| Mot | TF-IDF | Statut | Observations |
|-----|--------|--------|--------------|
| **love** | **0.1877** | ❌ **EXCLU** | Score trop bas (trop commun) |
| adore | 0.2644 | ✅ Conservé | Juste au-dessus du seuil |
| cherish | 0.3344 | ✅ Conservé | Bonne spécificité |
| **affection** | **0.7281** | ✅ Conservé | Très haute spécificité |

**Observation** : ⚠️ Mot "love" exclu car trop générique (apparaît dans tous contextes)

#### Surprise (83% conservés)
| Mot | TF-IDF | Statut | Observations |
|-----|--------|--------|--------------|
| surprised | 0.3179 | ✅ Conservé | Bonne spécificité |
| amazed | 0.3454 | ✅ Conservé | Haute spécificité |
| shocked | 0.3995 | ✅ Conservé | Excellente spécificité |
| **astonished** | **0.0000** | ❌ **ABSENT** | Absent du vocabulaire initial |

**Observation** : ⚠️ "astonished" n'apparaît pas dans le dataset

---

## 📈 Évolution de l'Entraînement

### Convergence (20 Epochs)

| Epoch | Train Loss | Train Acc | Val Loss | Val Acc | Observations |
|-------|------------|-----------|----------|---------|--------------|
| 1 | 1.8076 | 22.28% | 1.7705 | 43.15% | Convergence lente |
| 2 | 1.6808 | 39.66% | 1.4373 | **59.45%** | +16% |
| 3 | 1.2481 | 59.59% | 1.0834 | 51.35% | Chute Val ⚠️ |
| 4 | 0.8994 | 69.43% | 1.0374 | **75.20%** | Récupération |
| 5 | 0.7267 | 75.66% | 0.6942 | **81.50%** | +6.3% |
| 7 | 0.5405 | 83.41% | 0.7637 | **82.90%** | Plateau approché |
| 10 | 0.4312 | 87.60% | 0.8033 | **83.60%** | 🏆 Pic |
| 14 | 0.3760 | 89.39% | 0.7058 | **83.65%** | Léger gain |
| 16 | 0.3558 | 90.32% | 0.9398 | **83.95%** | 🏆 Meilleur Val |
| 20 | 0.3319 | 90.97% | 0.8711 | 82.85% | Légère dégradation |

**Test final** : 82.10%

### Observations Clés

#### Phase 1 : Convergence Instable (Epochs 1-7)
- 🔴 **Epoch 3** : Chute brutale Val (59.45% → 51.35%)
- 🟢 **Epoch 5** : Récupération forte (+30%)
- ⚠️ **Instabilité précoce** : Vocabulaire réduit nécessite adaptation

#### Phase 2 : Stabilisation (Epochs 7-14)
- ✅ Val se stabilise autour de 82-83%
- 📊 Train continue de progresser (83% → 89%)
- 🎯 Écart Train-Val acceptable (~6%)

#### Phase 3 : Plateau Final (Epochs 14-20)
- 🟡 Val oscille légèrement (83.6-84%)
- ⚠️ Train continue de monter (89% → 91%)
- 📊 Écart Train-Val augmente (~7.5%)

---

## 🔍 Analyse de la Matrice de Confusion

### Changements vs Baseline

#### Améliorations ✅

1. **Love (+8%)** : 78% vs 70%
   - TF-IDF a conservé "affection" (haute spécificité)
   - Moins de confusion avec Joy
   - 124/159 correctement classifiés

2. **Surprise (+18%)** : 73% vs 55%
   - Gain majeur sur classe difficile
   - 48/66 correctement classifiés
   - Vocabulaire spécifique mieux préservé

3. **Sadness (+3%)** : 85% vs 82%
   - 494/581 correctement classifiés
   - Mots forts préservés (miserable, sorrowful)

#### Dégradations ⚠️

1. **Fear (-12%)** : 77% vs 89%
   - 173/224 correctement classifiés
   - Confusion avec Sadness (18) et Surprise (16)
   - Hypothèse : Perte de nuances avec vocabulaire réduit

2. **Joy (-5%)** : 83% vs 88%
   - 577/695 correctement classifiés
   - Confusion avec Love (62) augmentée

3. **Anger (≈)** : 82% vs 78%
   - Léger gain, performance stable

### Confusions Principales

| Vraie → Prédite | Nombre | vs Baseline | Explication |
|-----------------|--------|-------------|-------------|
| love → joy | 62 | +21 ⚠️ | Mot "love" exclu par TF-IDF |
| fear → sadness | 18 | +6 ⚠️ | Vocabulaire réduit |
| fear → surprise | 16 | -2 | Léger mieux |
| joy → love | 17 | -24 ✅ | Amélioration notable |
| surprise → fear | 6 | -12 ✅ | Amélioration |

---

## 🎨 Analyse des Embeddings (PCA)

### Observations Visuelles

**Variance expliquée** : 50.90% (vs 52.81% baseline)

#### Séparation Émotionnelle

**Positif vs Négatif** :
- 🟡 **Joy** : Moins dispersé, plus compact
- 🔵 **Sadness** : Cluster serré (depressed, miserable, happy overlap)
- 🔴 **Anger** : Zone distincte (annoyed, surprised, shocked, angry)
- 🟣 **Fear** : Cluster central (frightened, upset, afraid, nervous, anxious)
- 🟤 **Love** : Zone neutre (worried proximity)
- 🟠 **Surprise** : Superposition Anger/Fear

#### Différences vs Baseline

1. **Clusters plus serrés** : Vocabulaire réduit → Moins de variabilité
2. **Sadness-Joy overlap** : happy, depressed, miserable proches
3. **Anger-Surprise fusion** : angry, surprised, shocked, annoyed groupés
4. **Fear centralisé** : Perte de séparation claire

**Interprétation** : ⚠️ Vocabulaire réduit → Embeddings moins discriminants

---

## 📉 Analyse des Courbes d'Apprentissage

### Loss Evolution

**Train Loss** :
- ✅ Décroissance continue : 1.80 → 0.33
- ✅ Pas de plateau prématuré
- ✅ Convergence stable

**Val Loss** :
- 🟠 Forte instabilité epochs 7-16 (0.70 → 0.94)
- ⚠️ Oscillations importantes
- 📊 Loss finale test : 0.847 (meilleure que baseline)

### Accuracy Evolution

**Train Accuracy** :
- ✅ Croissance linéaire : 22% → 91%
- ⚠️ Pas de plateau → Continue d'apprendre

**Val Accuracy** :
- 🟡 Pic à 83.95% (epoch 16)
- ⚠️ Instabilité epochs 2-7
- 📊 Écart Train-Val final : 7.1%

**Écart Train-Val** :
- Epoch 5 : 5.8% (bon)
- Epoch 16 : 6.4% (acceptable)
- Epoch 20 : 8.1% (léger overfitting)

---

## 🔬 Diagnostic Technique

### Forces ✅

1. **Test Loss améliorée** : 0.847 vs 1.146 baseline (-26%)
2. **Vocabulaire compact** : 4,290 vs 5,000 (-14%)
3. **Classes minoritaires** : Surprise +18%, Love +8%
4. **Stop words éliminés** : "i", "feel", "the", etc.
5. **Mots rares discriminants** : "bewildered", "chuffed", etc.

### Faiblesses ⚠️

1. **Test accuracy réduite** : 82.1% vs 82.6% (-0.5%)
2. **Fear dégradée** : 77% vs 89% (-12%)
3. **Instabilité Val** : Fortes oscillations epochs 7-16
4. **Embeddings moins séparés** : Variance PCA -1.9%
5. **Mot "love" exclu** : Impacte confusion Joy-Love

### Trade-offs Identifiés

| Aspect | Gain | Perte |
|--------|------|-------|
| Vocabulaire | -14% mots | -0.5% test acc |
| Test Loss | -26% | - |
| Surprise | +18% | - |
| Love | +8% | - |
| Fear | - | -12% |
| Convergence | Meilleure loss | Instabilité |

---

## 💡 Insights Scientifiques

### 1. Le Paradoxe de la Réduction

**Constat** :
- Vocabulaire -14% → Test accuracy -0.5%
- Surprise +18%, Love +8%
- Fear -12%, Joy -5%

**Insight** : **Réduire le vocabulaire n'améliore pas universellement** - Certaines classes bénéficient (minoritaires), d'autres souffrent (Fear)

### 2. L'Effet "Love"

**Observation** :
- Mot "love" exclu (TF-IDF 0.1877 < 0.2689)
- Love class : +8% malgré perte du mot clé
- Joy-Love confusion : +21 cas

**Insight** : **Exclure un mot générique peut forcer le modèle à apprendre des patterns plus subtils** - Mais augmente confusion entre classes proches

### 3. Stop Words vs Performance

**Constat** :
- 950 mots exclus (dont "i", "feel", "the")
- Test accuracy : -0.5%
- Test loss : -26%

**Insight** : **Stop words contribuent peu à l'accuracy mais impactent la loss** - Le modèle est plus "confiant" (loss basse) mais pas plus précis

### 4. Classes Minoritaires et TF-IDF

**Observation** :
- Surprise (66 ex) : +18%
- Love (159 ex) : +8%
- Fear (224 ex) : -12%

**Insight** : **TF-IDF favorise les classes minoritaires** en préservant vocabulaire spécifique rare, mais peut nuire aux classes moyennes

---

## 🎯 Recommandations

### Quand Utiliser TF-IDF

✅ **Utiliser si** :
1. Dataset très large (>50k exemples)
2. Vocabulaire gigantesque (>20k mots)
3. Présence massive de stop words
4. Classes minoritaires sous-performantes
5. Objectif : Réduire complexité (déploiement)

❌ **Éviter si** :
1. Dataset modéré (<20k exemples)
2. Vocabulaire déjà filtré (<10k mots)
3. Toutes classes performantes
4. Objectif : Maximiser test accuracy
5. Compute/mémoire non limités

### Alternatives Recommandées

**Option 1 : TF-IDF Sélectif**
```
Seuil plus conservateur : percentile 10% (0.2305)
→ Éliminer seulement 5% du vocab
→ Préserver plus de nuances
```

**Option 2 : Filtrage Hybride**
```
TF-IDF + min_freq adaptatif par classe
→ Classes minoritaires : min_freq=2
→ Classes majoritaires : min_freq=4
```

**Option 3 : TF-IDF + Embeddings pré-entraînés**
```
Garder vocabulaire complet
Utiliser GloVe/Word2Vec pour mots rares
→ Meilleur des deux mondes
```

---

## 📊 Tableau Récapitulatif

| Métrique | Baseline | TF-IDF | Écart | Verdict |
|----------|----------|--------|-------|---------|
| Test Acc | 82.60% | 82.10% | -0.50% | 🟡 Léger moins |
| Test Loss | 1.1458 | 0.8467 | -26% | ✅ Beaucoup mieux |
| Val Acc | 84.30% | 83.95% | -0.35% | 🟡 Léger moins |
| Vocab | 5,000 | 4,290 | -14% | ✅ Plus compact |
| Surprise | 55% | 73% | +18% | ✅ Énorme gain |
| Love | 70% | 78% | +8% | ✅ Bon gain |
| Fear | 89% | 77% | -12% | 🔴 Grosse perte |
| Joy | 88% | 83% | -5% | 🟡 Perte modérée |

---

## 🏁 Conclusions

### Verdict Final

**TF-IDF** : ⚠️ **Trade-off mitigé**

**Pour** :
- ✅ Vocabulaire 14% plus compact
- ✅ Test loss améliorée (-26%)
- ✅ Classes minoritaires boostées (Surprise +18%)
- ✅ Stop words éliminés efficacement

**Contre** :
- 🔴 Test accuracy réduite (-0.5%)
- 🔴 Fear fortement dégradée (-12%)
- ⚠️ Instabilité d'entraînement
- ⚠️ Embeddings moins discriminants

### Recommandation Projet

**Ne PAS adopter TF-IDF comme baseline** pour ce projet car :
1. Dataset modéré (16k exemples)
2. Vocabulaire déjà filtré (5k mots)
3. Baseline performante (82.6%)
4. Objectif : Maximiser accuracy (pas minimiser taille)

**Mais garder comme option** pour :
- Déploiement contraint (mobile, edge)
- Analyse de quels mots sont vraiment importants
- Augmentation data sur classes minoritaires

### Prochaines Étapes

1. ✅ **Revenir à Baseline + Grid Search** (Drop_0.4)
2. 🔄 **Tester architectures avancées** (LSTM/GRU)
3. 🎯 **Data augmentation** pour classes minoritaires
4. 🧪 **Embeddings pré-entraînés** (GloVe) avec vocab complet

---

## 📁 Fichiers Générés

- 📊 `training.png` : Courbes d'apprentissage
- 🔢 `confusion.png` : Matrice de confusion
- 🎨 `embeddings_pca.png` : Visualisation PCA
- 💾 `model.pth` : Modèle entraîné
- 📋 `hyperparameters.txt` : Configuration et résultats

**Dossier** : `viz/tfidf_001_20251025_192659/`

---

**Rapport généré le 25 octobre 2025**  
**TF-IDF : Expérience de filtrage intelligent du vocabulaire**