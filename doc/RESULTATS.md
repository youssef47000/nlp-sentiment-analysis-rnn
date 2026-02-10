# Classification de Sentiments - RNN Manuel

## Hyperparamètres testés

| Hyperparamètre | Config 1 | Config 2 |
|----------------|----------|----------|
| batch_size | 32 | 16 |
| emb_size | 64 | 64 |
| hidden_size | 256 | 128 |
| dropout | 0.2 | 0.4 |
| lr | 0.001 | 0.0005 |
| epochs | 10 | 10 |
| patience | 10 | 5 |

## Résultats

| Métrique | Config 1 | Config 2 |
|----------|----------|----------|
| Paramètres | 404,102 | 345,862 |
| Train Acc | 86.92% | 85.16% |
| Val Acc | 81.65% | 85.10% |
| Test Acc | N/A | 83.55% |
| Test Loss | N/A | 0.7200 |
| Overfitting (Δ Train-Val) | 5.27% | 1.55% |
| Époques entraînées | 9 | 9 |

## Métriques par classe (Config 2 - Test Set)

| Classe | Precision | Recall | F1-Score | Support |
|--------|-----------|--------|----------|---------|
| anger | 0.823 | 0.829 | 0.826 | 275 |
| fear | 0.726 | 0.862 | 0.788 | 224 |
| joy | 0.898 | 0.836 | 0.866 | 695 |
| love | 0.678 | 0.730 | 0.703 | 159 |
| sadness | 0.883 | 0.883 | 0.883 | 581 |
| surprise | 0.690 | 0.606 | 0.645 | 66 |
| **Weighted avg** | **0.840** | **0.836** | **0.836** | **2000** |

## Conclusion

**Config 2 est meilleure** : Val Acc +3.45%, moins d'overfitting, modèle plus léger.
















python3 src/main.py baseline

======================================================================
BASELINE OPTIMISÉ (128D)
======================================================================
Vocabulaire: 5000 mots (min_freq=3)
Paramètres: 740,870

Entraînement...
  Premier batch - Loss: 1.7799, Acc: 0.2500
  Longueurs reelles: min=4, max=25, mean=18.3
Epoch   1/20 | Train: Loss=1.8078 Acc=0.2209 | Val: Loss=1.7603 Acc=0.3440
  -> Meilleur: 0.3440
  Premier batch - Loss: 1.8530, Acc: 0.1250
  Longueurs reelles: min=5, max=25, mean=15.2
Epoch   2/20 | Train: Loss=1.6712 Acc=0.3859 | Val: Loss=1.4190 Acc=0.4970
  -> Meilleur: 0.4970
  Premier batch - Loss: 1.3037, Acc: 0.5625
  Longueurs reelles: min=4, max=25, mean=14.7
Epoch   3/20 | Train: Loss=1.2220 Acc=0.5795 | Val: Loss=1.0102 Acc=0.6630
  -> Meilleur: 0.6630
  Premier batch - Loss: 1.2291, Acc: 0.5625
  Longueurs reelles: min=9, max=25, mean=18.4
Epoch   4/20 | Train: Loss=0.7883 Acc=0.7337 | Val: Loss=0.7515 Acc=0.7295
  -> Meilleur: 0.7295
  Premier batch - Loss: 0.3875, Acc: 0.8750
  Longueurs reelles: min=4, max=25, mean=15.8
Epoch   5/20 | Train: Loss=0.6019 Acc=0.8007 | Val: Loss=0.8741 Acc=0.7425
  -> Meilleur: 0.7425
  Premier batch - Loss: 0.4506, Acc: 0.8125
  Longueurs reelles: min=4, max=25, mean=16.6
Epoch   6/20 | Train: Loss=0.4983 Acc=0.8355 | Val: Loss=0.6038 Acc=0.8395
  -> Meilleur: 0.8395
  Premier batch - Loss: 0.4280, Acc: 0.8750
  Longueurs reelles: min=7, max=25, mean=17.0
Epoch   7/20 | Train: Loss=0.4757 Acc=0.8508 | Val: Loss=0.8284 Acc=0.8055
  Premier batch - Loss: 0.3941, Acc: 0.8750
  Longueurs reelles: min=4, max=25, mean=16.7
Epoch   8/20 | Train: Loss=0.4013 Acc=0.8710 | Val: Loss=0.8152 Acc=0.8135
  Premier batch - Loss: 0.1791, Acc: 0.8125
  Longueurs reelles: min=8, max=25, mean=19.3
Epoch   9/20 | Train: Loss=0.3807 Acc=0.8821 | Val: Loss=0.8849 Acc=0.8120
  Premier batch - Loss: 0.2150, Acc: 0.8750
  Longueurs reelles: min=4, max=25, mean=14.8
Epoch  10/20 | Train: Loss=0.3500 Acc=0.8860 | Val: Loss=0.9841 Acc=0.7800
  Premier batch - Loss: 0.2901, Acc: 0.8750
  Longueurs reelles: min=10, max=25, mean=19.4
Epoch  11/20 | Train: Loss=0.3301 Acc=0.8948 | Val: Loss=0.7685 Acc=0.8310
  Premier batch - Loss: 0.1815, Acc: 0.9375
  Longueurs reelles: min=4, max=25, mean=14.2
Epoch  12/20 | Train: Loss=0.2978 Acc=0.9032 | Val: Loss=0.7944 Acc=0.8225
  Premier batch - Loss: 0.1777, Acc: 0.9375
  Longueurs reelles: min=4, max=25, mean=14.6
Epoch  13/20 | Train: Loss=0.2942 Acc=0.9075 | Val: Loss=0.9984 Acc=0.8115

Early stopping à l'époque 13

✅ BASELINE:
  Val:  0.8395 (83.95%)
  Test: 0.8025 (80.25%)
Courbes: viz/baseline_001_20251024_200432/training.png
Matrice: viz/baseline_001_20251024_200432/confusion.png
Embeddings: viz/baseline_001_20251024_200432/embeddings_pca.png
Embeddings: viz/baseline_001_20251024_200432/embeddings_tsne.png

Dossier: viz/baseline_001_20251024_200432/