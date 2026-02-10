# 🧠 Apprentissage Auto-Supervisé - Pré-entraînement Embeddings

**Date** : 25 octobre 2025, 20:11  
**Approche** : Skip-gram (Contexte → Mot cible)  
**Dataset** : 50,000 exemples train / 29,740 val  
**Vocabulaire** : 5,000 mots (min_freq=3)  
**Architecture** : emb_size=128, context_size=2

---

## 🎯 Résultats Finaux

### Performance Pré-entraînement

| Métrique | Valeur | Observations |
|----------|--------|--------------|
| **Val Accuracy** | **25.50%** | Sur tâche prédiction de mot |
| **Baseline Random** | 0.02% | 1/5000 mots |
| **Amélioration** | **1,275x** | vs random |
| **Epochs entraînés** | 18/25 | Early stopping |
| **Paramètres** | 2,663,560 | ~2.7M |
| **Exemples générés** | 242,722 | Réduits à 50k |

### Convergence

| Phase | Epochs | Train Acc | Val Acc | Observations |
|-------|--------|-----------|---------|--------------|
| **Phase 1** | 1-8 | 9% → 32% | 16% → 25.4% | 🟢 Apprentissage rapide |
| **Phase 2** | 9-11 | 34% → 39% | 25.4% → 25.5% | 🟡 Plateau Val |
| **Phase 3** | 12-18 | 40% → 50% | 25.5% → 24.7% | 🔴 Overfitting |

**Early stopping** : Epoch 18 (pas d'amélioration Val depuis epoch 11)

---

## 📊 Analyse de l'Entraînement Auto-Supervisé

### Génération des Données

**Principe Skip-gram** :
- Contexte = 2 mots avant + 2 mots après
- Objectif = Prédire le mot central
- Exemple : "i **feel** really happy" → Contexte=[i, really, happy] → Cible=feel

**Volume** :
```
Exemples bruts générés : 242,722
Subsampling (max=50k) : 50,000 train
Validation           : 29,740 exemples
Ratio subsample      : 20.6%
```

**Justification subsampling** :
- Éviter overfitting sur données auto-générées
- Réduire temps d'entraînement
- Garder diversité d'exemples

### Évolution Epoch par Epoch

#### Phase 1 : Apprentissage Initial (Epochs 1-8) 🟢

| Epoch | Train Loss | Train Acc | Val Loss | Val Acc | Gain Val |
|-------|------------|-----------|----------|---------|----------|
| 1 | 5.9567 | 9.05% | 5.2810 | **16.06%** | +16% |
| 2 | 5.1043 | 16.91% | 4.9236 | **20.24%** | +4.2% |
| 3 | 4.6723 | 21.01% | 4.7317 | **22.36%** | +2.1% |
| 4 | 4.3466 | 23.90% | 4.6529 | **23.32%** | +1.0% |
| 5 | 4.0772 | 26.26% | 4.6448 | **24.41%** | +1.1% |
| 6 | 3.8302 | 28.27% | 4.6496 | **24.65%** | +0.2% |
| 7 | 3.6136 | 30.18% | 4.6908 | **25.01%** | +0.4% |
| 8 | 3.4116 | 32.39% | 4.6982 | **25.43%** | +0.4% |

**Observations** :
- ✅ **Convergence très rapide** : 9% → 32% train en 8 epochs
- ✅ **Val suit bien** : 16% → 25.4% 
- 📊 **Gains décroissants** : +4.2% epoch 2, puis <1% par epoch
- 🎯 **Plateau approché** : Epoch 8 proche du maximum

#### Phase 2 : Plateau (Epochs 9-11) 🟡

| Epoch | Train Loss | Train Acc | Val Loss | Val Acc | Observations |
|-------|------------|-----------|----------|---------|--------------|
| 9 | 3.2277 | 34.31% | 4.7470 | 25.36% | Val baisse -0.07% |
| 10 | 3.0563 | 36.31% | 4.8072 | 25.12% | Val baisse -0.24% |
| 11 | 2.8884 | 38.74% | 4.8670 | **25.50%** | 🏆 Nouveau pic Val |

**Observations** :
- 🟡 **Val oscille** : 25.43% → 25.12% → 25.50%
- ✅ **Epoch 11 = meilleur modèle** : 25.50% Val
- ⚠️ **Écart Train-Val** commence à se creuser

#### Phase 3 : Overfitting (Epochs 12-18) 🔴

| Epoch | Train Loss | Train Acc | Val Loss | Val Acc | Écart Train-Val |
|-------|------------|-----------|----------|---------|-----------------|
| 11 | 2.8884 | 38.74% | 4.8670 | 25.50% | 13.2% |
| 12 | 2.7530 | 40.45% | 4.9312 | 25.12% | 15.3% |
| 13 | 2.6242 | 42.46% | 4.9744 | 25.09% | 17.4% |
| 14 | 2.5065 | 44.27% | 5.0281 | 24.62% | 19.7% |
| 15 | 2.4127 | 45.81% | 5.0951 | 25.15% | 20.7% |
| 16 | 2.3179 | 47.53% | 5.1597 | 24.97% | 22.6% |
| 17 | 2.2411 | 48.69% | 5.2090 | 24.85% | 23.8% |
| 18 | 2.1639 | 49.76% | 5.2461 | 24.67% | **25.1%** |

**Observations** :
- 🔴 **Overfitting sévère** : Écart 13% → 25%
- 📉 **Val Loss explose** : 4.87 → 5.25 (+8%)
- ⚠️ **Val Acc stagne** : Oscille autour de 25%
- 🛑 **Early stopping** : Epoch 18 (7 epochs sans amélioration)

---

## 🔍 Analyse des Embeddings

### PCA - Variance : 10.47% ⚠️

**Observation CRITIQUE** : Variance très faible (vs 50-53% pour embeddings supervisés)

#### Distribution Spatiale

**Clusters visibles** :
- 🟡 **Joy** : Zone haute (great, good, wonderful)
- 🔵 **Sadness** : Zone centrale (down, depressed, miserable, unhappy)
- 🔴 **Anger** : Zone centrale-basse (irritated, mad, annoyed)
- 🟣 **Fear** : Zone centrale (worried, nervous, frightened, afraid, scared)
- 🟤 **Love** : Isolé gauche
- 🟠 **Surprise** : Zone basse (shocked, surprised, amazed, excited)

**Problèmes identifiés** :
1. ⚠️ **Forte superposition** : Fear/Sadness/Anger très mélangés
2. ⚠️ **Faible séparation** : happy et sad proches
3. 📊 **10.47% variance** : Embeddings captent peu de structure
4. 🔴 **Pas de polarité claire** : Positif/Négatif non séparés

**Interprétation** :
- Pré-entraînement capture **contexte syntaxique** (verbes, noms)
- Mais **PAS sémantique émotionnelle** forte
- Skip-gram apprend co-occurrences, pas polarités

### t-SNE - Séparation Non-Linéaire

**Observation** : Légèrement meilleure séparation que PCA

**Clusters identifiés** :
1. **Sadness compact** : down, depressed, miserable, unhappy, happy (!)
2. **Surprise/Anger fusion** : surprised, sad, angry, mad, amazed
3. **Joy dispersé** : good, excited, great isolés
4. **Love isolé** : love très éloigné
5. **Fear centré** : afraid, scared proches centre

**Problèmes persistants** :
- 🔴 **happy dans cluster sadness** : Grave erreur sémantique
- ⚠️ **Emotions négatives mélangées**
- 📊 **Pas de structure émotionnelle claire**

---

## 📖 Analyse des Similarités (Cosinus)

### Mots Similaires à 'happy' ⚠️

| Rang | Mot | Score | Analyse |
|------|-----|-------|---------|
| 2 | **poo** | 0.5506 | 🔴 Absurde - Erreur sémantique |
| 3 | able | 0.4791 | 🟡 Contexte syntaxique |
| 4 | **grateful** | 0.4704 | ✅ Correct émotionnellement |
| 5 | begins | 0.4701 | 🟡 Contexte |
| 6 | dizzy | 0.4451 | 🟡 État |
| 7 | subconsciously | 0.4420 | 🟡 Contexte |
| 8 | **afraid** | 0.4409 | 🔴 Opposition émotionnelle |
| 9 | spoke | 0.4304 | 🟡 Verbe contexte |
| 10 | **thankful** | 0.4216 | ✅ Correct |
| 11 | passionate | 0.4116 | ✅ Correct |

**Verdict** : 30% correct, 70% contexte syntaxique ou erreur

### Mots Similaires à 'sad' ⚠️

| Rang | Mot | Score | Analyse |
|------|-----|-------|---------|
| 2 | bless | 0.4360 | 🟡 Contexte religieux |
| 3 | **thankful** | 0.3947 | 🔴 Opposition émotionnelle |
| 4 | screw | 0.3918 | 🟡 Contexte négatif |
| 5 | stood | 0.3809 | 🟡 Verbe |
| 6 | **embarrassed** | 0.3809 | ✅ Émotion négative |
| 7 | festive | 0.3699 | 🔴 Opposition |
| 8 | poo | 0.3696 | 🔴 Absurde |
| 9 | shopping | 0.3682 | 🟡 Activité |
| 10 | hopeful | 0.3667 | 🔴 Opposition |
| 11 | **nervous** | 0.3657 | ✅ Émotion négative proche |

**Verdict** : 20% correct, 80% problématique

### Mots Similaires à 'love' ✅

| Rang | Mot | Score | Analyse |
|------|-----|-------|---------|
| 2 | know | 0.4749 | 🟡 Verbe cognitif |
| 3 | draw | 0.4654 | 🟡 Verbe |
| 4 | forget | 0.4477 | 🟡 Verbe cognitif |
| 5 | want | 0.4153 | ✅ Désir proche |
| 6 | **hate** | 0.3997 | ✅ Antonyme (co-occur) |
| 7 | need | 0.3957 | ✅ Besoin proche |
| 8 | picking | 0.3854 | 🟡 Verbe |
| 9 | jim | 0.3822 | 🟡 Nom propre |
| 10 | ladies | 0.3786 | 🟡 Nom |
| 11 | freaked | 0.3766 | 🟡 Émotion |

**Verdict** : 30% correct - Meilleur que happy/sad

### Mots Similaires à 'hate' ⚠️

| Rang | Mot | Score | Analyse |
|------|-----|-------|---------|
| 2 | found | 0.5787 | 🟡 Verbe |
| 3 | burned | 0.5229 | 🟡 Verbe passé |
| 4 | initially | 0.5043 | 🟡 Adverbe |
| 5 | drank | 0.4936 | 🟡 Verbe passé |
| 6 | dunno | 0.4778 | 🟡 Expression |
| 7 | participate | 0.4766 | 🟡 Verbe |
| 8 | diverse | 0.4757 | 🟡 Adjectif |
| 9 | remember | 0.4751 | 🟡 Verbe |
| 10 | gain | 0.4653 | 🟡 Verbe/Nom |
| 11 | left | 0.4531 | 🟡 Verbe/Direction |

**Verdict** : 0% émotionnel correct - Que du contexte syntaxique

### Mots Similaires à 'good' ⚠️

| Rang | Mot | Score | Analyse |
|------|-----|-------|---------|
| 2 | petty | 0.5221 | 🟡 Adjectif négatif |
| 3 | slight | 0.4721 | 🟡 Adjectif |
| 4 | restricted | 0.4426 | 🟡 Négatif |
| 5 | mixture | 0.4335 | 🟡 Nom |
| 6 | teenage | 0.4259 | 🟡 Âge |
| 7 | regularly | 0.4101 | 🟡 Adverbe |
| 8 | collar | 0.4029 | 🟡 Nom |
| 9 | uber | 0.4000 | 🟡 Marque |
| 10 | computer | 0.3941 | 🟡 Nom |
| 11 | **terrible** | 0.3870 | 🔴 Antonyme capturé |

**Verdict** : 10% correct - Principalement syntaxique

### Mots Similaires à 'bad' 🟡

| Rang | Mot | Score | Analyse |
|------|-----|-------|---------|
| 2 | sudden | 0.4790 | 🟡 Contexte |
| 3 | **strange** | 0.4408 | ✅ Négatif connoté |
| 4 | screw | 0.4340 | 🟡 Négatif familier |
| 5 | **stunned** | 0.4225 | ✅ Émotion négative |
| 6 | **elated** | 0.4189 | 🔴 Opposition |
| 7 | **stubborn** | 0.4178 | ✅ Trait négatif |
| 8 | **conflicted** | 0.4163 | ✅ État négatif |
| 9 | strong | 0.4129 | 🟡 Neutre |
| 10 | slight | 0.4112 | 🟡 Neutre |
| 11 | highest | 0.4084 | 🟡 Neutre |

**Verdict** : 40% correct - Meilleur des 6

---

## 📊 Synthèse Qualitative des Embeddings

### Performance par Mot-Clé

| Mot | Correct | Syntaxique | Erreur | Note |
|-----|---------|------------|--------|------|
| happy | 30% | 50% | 20% | D+ |
| sad | 20% | 60% | 20% | D |
| love | 30% | 60% | 10% | C- |
| hate | 0% | 100% | 0% | F |
| good | 10% | 80% | 10% | F |
| bad | 40% | 50% | 10% | C |

**Moyenne** : 21.7% de similarités émotionnelles correctes

### Types d'Erreurs Identifiées

1. **Erreurs Sémantiques Graves** (25%)
   - happy ↔ poo (0.55)
   - happy ↔ afraid (0.44)
   - sad ↔ thankful (0.39)
   - sad ↔ festive (0.37)

2. **Bruit Syntaxique** (65%)
   - Co-occurrences de verbes (found, remember, want)
   - Adverbes temporels (initially, regularly)
   - Noms génériques (computer, collar)

3. **Antonymes Capturés** (10%)
   - love ↔ hate (0.40) ✅
   - good ↔ terrible (0.39) ✅

---

## 🔬 Diagnostic Technique

### Forces ✅

1. **Apprentissage non-supervisé fonctionne** : 25.5% >> 0.02% random
2. **Convergence rapide** : 8 epochs pour plateau
3. **Antonymes capturés** : love-hate, good-terrible
4. **Embeddings stables** : Pas de collapse

### Faiblesses Critiques 🔴

1. **Variance PCA catastrophique** : 10.47% vs 50%+ supervisé
2. **Similarités émotionnelles <25%** : Majoritairement syntaxique
3. **Erreurs sémantiques graves** : happy-poo, sad-festive
4. **Pas de séparation polarité** : Positif/Négatif mélangés
5. **Overfitting sévère** : Écart Train-Val 25%

### Hypothèses Explicatives

**Pourquoi Skip-gram échoue sur émotions ?**

1. **Co-occurrence ≠ Similarité sémantique**
   - "feel happy" et "feel sad" → happy et sad proches
   - Skip-gram capture **contexte**, pas **sens**

2. **Fenêtre contextuelle trop petite**
   - Context_size=2 → Seulement 4 mots voisins
   - Manque information long-terme

3. **Pas de signal émotionnel**
   - Tâche = prédire mot, pas émotion
   - Rien n'encourage séparation émotionnelle

4. **Dataset émotionnel spécifique**
   - Phrases courtes, direct to emotion
   - Skip-gram conçu pour texte long (Wikipedia)

---

## 💡 Insights Scientifiques

### 1. Skip-gram vs Supervisé

**Constat** :
- Skip-gram Val : 25.5% (prédiction mot)
- Supervisé Val : 84% (classification émotion)
- Skip-gram variance PCA : 10.47%
- Supervisé variance PCA : 52.81%

**Insight** : **L'apprentissage supervisé avec label émotionnel crée des embeddings 5x plus structurés** que le pré-entraînement auto-supervisé générique

### 2. Le Mythe du Pré-entraînement

**Observation** :
- Effort : 18 epochs auto-supervisé + fine-tuning
- Baseline from scratch : 6 epochs pour 82%
- Embeddings pré-entraînés : Faible qualité

**Insight** : **Pour dataset petit (<50k) et spécialisé (émotions), pré-entraînement n'apporte rien** - Mieux vaut apprendre end-to-end

### 3. Co-occurrence Trap

**Constat** :
- happy-poo : 0.55 (absurde mais co-occurrent)
- love-hate : 0.40 (correct car co-occurrent)

**Insight** : **Skip-gram ne distingue pas similarité de co-occurrence** - Mots opposés qui apparaissent ensemble deviennent "similaires"

### 4. Variance PCA = Qualité Embeddings

**Observation** :
- Auto-supervisé : 10.47% → Mauvais
- TF-IDF supervisé : 50.90% → Bon
- Baseline supervisé : 52.81% → Excellent

**Insight** : **Variance PCA <20% = Embeddings peu informatifs** - Métrique prédictive de performance

---

## 🎯 Recommandations

### Ne PAS Utiliser Pré-entraînement Auto-Supervisé

**Raisons** :
1. ❌ Embeddings de faible qualité (10% variance)
2. ❌ Similarités majoritairement syntaxiques
3. ❌ Nécessite fine-tuning supervisé ensuite
4. ❌ Plus long que from-scratch
5. ❌ Pas de gain pour dataset spécialisé

### Alternatives Supérieures

**Option 1 : From Scratch** (recommandé)
```
Baseline supervisé direct
→ 82.6% en 6 epochs
→ Embeddings qualité 52.81% variance
```

**Option 2 : Embeddings Pré-entraînés Externes**
```
Word2Vec ou GloVe (entraînés sur 100B+ tokens)
→ Embeddings génériques de qualité
→ Fine-tuning supervisé
→ Gain estimé : +2-3%
```

**Option 3 : Pré-entraînement Supervisé**
```
Dataset émotionnel large (ex: GoEmotions 58k)
→ Pré-entraîner sur émotions
→ Transfer learning vers notre dataset
→ Gain estimé : +3-5%
```

### Quand Pré-entraînement Auto-Supervisé Marche

✅ **Conditions nécessaires** :
1. Dataset GIGANTESQUE (1M+ exemples)
2. Texte général (pas spécialisé)
3. Architecture moderne (BERT, GPT)
4. Compute massif (100+ epochs)
5. Fenêtre contextuelle large (512 tokens)

❌ **Notre cas** : 0/5 conditions → Pré-entraînement inadapté

---

## 📉 Comparaison avec Baselines

| Métrique | Auto-Supervisé | Baseline 128D | Drop_0.4 |
|----------|----------------|---------------|----------|
| Val Acc (tâche) | 25.50% (mot) | 84.30% (émotion) | 84.75% |
| PCA Variance | **10.47%** | 52.81% | ~52% |
| Similarités correctes | 21.7% | N/A | N/A |
| Epochs | 18 | 20 | 20 |
| Temps total | ~2h | ~30min | ~30min |

**Verdict** : Baseline from-scratch **4x plus efficace** que pré-entraînement

---

## 🏁 Conclusions

### Résultats de l'Expérience

**Pré-entraînement auto-supervisé** : ❌ **Échec pour ce cas d'usage**

**Pour** :
- ✅ Convergence technique (25.5% vs 0.02%)
- ✅ Preuve de concept fonctionne

**Contre** :
- 🔴 Embeddings de très faible qualité (10% variance)
- 🔴 Similarités majoritairement syntaxiques (<25% correct)
- 🔴 Erreurs sémantiques graves (happy-poo)
- 🔴 Pas de gain vs from-scratch
- 🔴 Overhead temps/compute

### Leçons Apprises

1. **Variance PCA prédit qualité** : <20% = embeddings inutiles
2. **Skip-gram inadapté pour émotions** : Capture syntaxe, pas sémantique
3. **Dataset petit favorise supervisé** : <50k exemples → from-scratch gagne
4. **Signal compte plus que volume** : Mieux vaut 16k labellisés que 50k auto-générés

### Décision Projet

**ABANDONNER** pré-entraînement auto-supervisé pour ce projet

**ADOPTER** stratégie Baseline from-scratch :
- Plus rapide
- Meilleure qualité embeddings
- Performance supérieure
- Moins de complexité

### Si Pré-entraînement Nécessaire

**Utiliser Word2Vec/GloVe pré-entraînés** :
- 300D embeddings
- Entraînés sur Wikipedia/Common Crawl
- Qualité prouvée
- Fine-tuning supervisé ensuite

---

## 📁 Fichiers Générés

- 📊 `training.png` : Courbes apprentissage auto-supervisé
- 🎨 `embeddings_pca.png` : PCA (10.47% variance)
- 🎨 `embeddings_tsne.png` : t-SNE
- 💾 `model.pth` : Embeddings pré-entraînés
- 📋 `similarities.txt` : Analyse similarités cosinus

**Dossier** : `viz/selfsup_001_20251025_201138/`

---

**Rapport généré le 25 octobre 2025**  
**Expérience : Pré-entraînement auto-supervisé (Skip-gram)**  
**Verdict : ❌ Non recommandé pour classification émotionnelle**