# Makefile pour le projet RNN
# Les cibles principales correspondent aux modes de src/main.py

# --- Variables ---
PYTHON = python3
SRC_DIR = src
MAIN_SCRIPT = $(SRC_DIR)/main.py
VIZ_DIR = viz

# --- Cibles PHONY (cibles qui ne sont pas des fichiers) ---
.PHONY: all install baseline tfidf selfsup compare grid clean

# Cible par défaut (lancée par 'make')
all: baseline

# --- Installation ---
install:
	@echo "Installation des dépendances (torch, numpy, matplotlib, seaborn, scikit-learn)..."
	pip install torch numpy matplotlib seaborn scikit-learn
	@echo "✅ Dépendances installées."
	@echo "💡 N'oubliez pas de placer vos données dans le dossier 'dataset/'"

# --- Modes d'exécution ---
baseline:
	@echo "🚀 Lancement du mode Baseline Optimisé..."
	$(PYTHON) $(MAIN_SCRIPT) baseline

tfidf:
	@echo "🚀 Lancement du mode TF-IDF..."
	$(PYTHON) $(MAIN_SCRIPT) tfidf

selfsup:
	@echo "🚀 Lancement du mode Auto-Supervisé..."
	$(PYTHON) $(MAIN_SCRIPT) selfsup

compare:
	@echo "🚀 Lancement de la comparaison (Supervisé vs Auto-Supervisé)..."
	$(PYTHON) $(MAIN_SCRIPT) compare

grid:
	@echo "🚀 Lancement du Grid Search (peut être long)..."
	$(PYTHON) $(MAIN_SCRIPT) grid

# --- Nettoyage ---
clean:
	@echo "Nettoyage des dossiers $(VIZ_DIR)/ et __pycache__..."
	rm -rf $(VIZ_DIR)
	find . -type d -name "__pycache__" -exec rm -rf {} +
	find . -type f -name "*.pyc" -delete
	@echo "✅ Nettoyage terminé."