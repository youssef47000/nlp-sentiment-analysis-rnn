
# Projet RNN - Classification de Sentiments (Youssef Bouamama, Amine Itji, Amir Benziane)

Ce README explique comment installer les dépendances et lancer les différentes expérimentations du projet.

## 1. Structure attendue

Assurez-vous que votre projet respecte la structure suivante :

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
