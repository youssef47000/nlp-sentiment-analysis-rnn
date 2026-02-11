
# Projet RNN - Classification de Sentiments

**Auteurs :** Youssef Bouamama, Amine Itji, Amir Benziane

Ce projet implémente un **Réseau de Neurones Récurrent (RNN)** "from scratch" avec PyTorch pour classifier des phrases selon **6 émotions distinctes**.

Il a été réalisé dans le cadre de l'UE *"Bio-Inspired Machine Learning"* et atteint une précision de **83.20%** sur le jeu de test, surpassant largement l'objectif initial.

## Objectifs et Tâches

Contrairement à une analyse de sentiment binaire, ce modèle distingue des nuances émotionnelles fines :
* 😃 **Joy** (Joie) - *Classe majoritaire*
* 😢 **Sadness** (Tristesse)
* 😠 **Anger** (Colère)
* 😨 **Fear** (Peur)
* ❤️ **Love** (Amour)
* 😲 **Surprise** (Surprise) - *Classe minoritaire*

Le défi technique principal réside dans la gestion du **fort déséquilibre des classes** (la classe 'Joy' est 10x plus fréquente que 'Surprise') et l'implémentation manuelle de la récurrence.

## Architecture et Approches

Le projet explore trois axes d'expérimentation :

1.  **RNN Custom "From Scratch" (Baseline Optimisée)** 
    * Implémentation manuelle de la cellule récurrente sous PyTorch (sans `nn.RNN`).
    * Apprentissage conjoint des **embeddings** et de la classification.
    * Utilisation d'une **Loss Pondérée** pour gérer le déséquilibre des classes.

2.  **Filtrage TF-IDF** 
    * Sélection intelligente du vocabulaire basée sur le score TF-IDF pour ne garder que les mots les plus discriminants par rapport aux émotions.

3.  **Apprentissage Auto-supervisé (Self-Supervised)** 
    * Tentative de pré-entraînement des embeddings sur une tâche contextuelle (contexte → mot cible) pour capturer la sémantique avant la classification.

## Performance

| Modèle | Accuracy Test | Observations |
| :--- | :---: | :--- |
| **Objectif initial** | > 50% | Seuil de validation du projet |
| **RNN Final** | **83.20%** | Excellente généralisation |

## 1. Structure du projet

```

.
├── dataset/
│   ├── train.txt
│   ├── val.txt
│   └── test.txt
├── src/
│   ├── main.py
│   ├── data.py
│   ├── rnn.py
│   ├── tfidf.py
│   └── selfsup.py
├── Makefile
└── README.md

````

## 2. Installation

1.  **Environnement (Recommandé)**
    Il est conseillé de créer et d'activer un environnement virtuel Python :
    ```bash
    python3 -m venv venv
    source venv/bin/activate
    ```

2.  **Dépendances**
    Installez les librairies nécessaires à l'aide du `Makefile` :
    ```bash
    make install
    ```
    (Cela installe `torch`, `numpy`, `matplotlib`, `seaborn` et `scikit-learn`).

## 3. Lancement

Le `Makefile` fournit des cibles pour chaque mode défini dans `src/main.py`. Les résultats, graphiques et modèles sont sauvegardés dans le dossier `viz/`.

---

### Modes disponibles

* **Baseline (Défaut)**
    Entraîne le modèle RNN optimisé (Embeddings 128D).
    ```bash
    make baseline
    ```

* **TF-IDF**
    Entraîne le modèle en utilisant un vocabulaire filtré par TF-IDF.
    ```bash
    make tfidf
    ```

* **Auto-Supervisé (Self-Supervised)**
    Pré-entraîne les embeddings sur une tâche contexte → mot.
    ```bash
    make selfsup
    ```

* **Comparaison**
    Compare visuellement les embeddings des modèles Supervisé et Auto-Supervisé.
    ```bash
    make compare
    ```

* **Grid Search**
    Lance une recherche d'hyperparamètres.
    ```bash
    make grid
    ```

### Nettoyage

Pour supprimer tous les résultats (`viz/`) et les fichiers cache Python :
```bash
make clean
