"""
Main complet : Grid Search + Parties 4 et 5
Modes:
    python main.py                  # Entraînement simple
    python main.py baseline         # Baseline optimisé (128D)
    python main.py tfidf            # TF-IDF optimisé
    python main.py selfsup          # Auto-supervisé
    python main.py compare          # Comparaison supervisé vs auto-supervisé
    python main.py grid             # Grid search hyperparamètres
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
import os
import sys
from datetime import datetime
from collections import Counter

from data import (load_file, build_vocabulary, build_label_mapping,
                  SentimentDataset, get_class_weights, tokenizer)
from rnn import (ManualRNN, train_epoch, evaluate,
                plot_training_curves, plot_confusion_matrix,
                visualize_embeddings, plot_grid_search_results,
                plot_grid_search_evolution)
from tfidf import (build_vocabulary_tfidf, compare_vocabularies,
                   get_emotion_words_scores)
from selfsup import (ContextDataset, ContextRNN, train_selfsupervised,
                     visualize_embeddings_detailed, compare_embeddings,
                     analyze_similarities, plot_training_curves_selfsup)


def create_experiment_dir(prefix='exp'):
    """Crée dossier avec timestamp et numéro"""
    # Créer dossier viz/ si n'existe pas
    os.makedirs('viz', exist_ok=True)
    
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    counter = 1
    while True:
        exp_dir = f"viz/{prefix}_{counter:03d}_{timestamp}"
        if not os.path.exists(exp_dir):
            break
        counter += 1
    os.makedirs(exp_dir, exist_ok=True)
    return exp_dir


def save_config(config, exp_dir, results=None):
    """Sauvegarde config et résultats"""
    config_path = os.path.join(exp_dir, 'hyperparameters.txt')
    
    with open(config_path, 'w') as f:
        f.write("="*70 + "\n")
        f.write("HYPERPARAMETRES\n")
        f.write("="*70 + "\n")
        f.write(f"Date: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n\n")
        
        f.write("Configuration:\n")
        f.write("-"*70 + "\n")
        for key, val in config.items():
            f.write(f"  {key:20s}: {val}\n")
        
        if results:
            f.write("\n" + "="*70 + "\n")
            f.write("RESULTATS\n")
            f.write("="*70 + "\n")
            f.write(f"  Val Accuracy:  {results.get('best_val_acc', 0):.4f}\n")
            f.write(f"  Test Accuracy: {results.get('test_acc', 0):.4f}\n")
            f.write(f"  Test Loss:     {results.get('test_loss', 0):.4f}\n")


def train_model(model, train_loader, val_loader, criterion, optimizer,
                config, device, vocab_pad_idx):
    """Entraîne avec early stopping"""
    best_val_acc = 0
    patience_counter = 0
    train_accs, val_accs = [], []
    train_losses, val_losses = [], []
    best_state = None
    
    epochs = config.get('epochs', 20)
    patience = config.get('patience', 7)
    
    for epoch in range(epochs):
        train_loss, train_acc = train_epoch(
            model, train_loader, criterion, optimizer, device, vocab_pad_idx
        )
        val_loss, val_acc, _, _ = evaluate(
            model, val_loader, criterion, device, vocab_pad_idx
        )
        
        train_accs.append(train_acc)
        val_accs.append(val_acc)
        train_losses.append(train_loss)
        val_losses.append(val_loss)
        
        print(f"Epoch {epoch+1:3d}/{epochs} | "
              f"Train: Loss={train_loss:.4f} Acc={train_acc:.4f} | "
              f"Val: Loss={val_loss:.4f} Acc={val_acc:.4f}")
        
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            patience_counter = 0
            best_state = model.state_dict().copy()
            print(f"  -> Meilleur: {best_val_acc:.4f}")
        else:
            patience_counter += 1
            if patience_counter >= patience:
                print(f"\nEarly stopping à l'époque {epoch+1}")
                break
    
    if best_state:
        model.load_state_dict(best_state)
    
    return {
        'best_val_acc': best_val_acc,
        'train_accs': train_accs,
        'val_accs': val_accs,
        'train_losses': train_losses,
        'val_losses': val_losses,
        'model_state': best_state
    }


# ============================================================================
# MODE 1 : BASELINE OPTIMISÉ
# ============================================================================

def run_baseline():
    """Baseline avec embeddings 128D"""
    exp_dir = create_experiment_dir('baseline')
    print("\n" + "="*70)
    print("BASELINE OPTIMISÉ (128D)")
    print("="*70)
    
    # Charger
    train_texts, train_labels = load_file('dataset/train.txt')
    val_texts, val_labels = load_file('dataset/val.txt')
    test_texts, test_labels = load_file('dataset/test.txt')
    
    # Vocab
    vocab, _ = build_vocabulary(train_texts, min_freq=3, max_vocab=5000)
    label2idx, idx2label = build_label_mapping(train_labels)
    
    # Datasets
    train_dataset = SentimentDataset(train_texts, train_labels, vocab, label2idx, 25)
    val_dataset = SentimentDataset(val_texts, val_labels, vocab, label2idx, 25)
    test_dataset = SentimentDataset(test_texts, test_labels, vocab, label2idx, 25)
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    train_loader = DataLoader(train_dataset, batch_size=16, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=16)
    test_loader = DataLoader(test_dataset, batch_size=16)
    
    # Config OPTIMISÉE
    config = {
        'emb_size': 128,
        'hidden_size': 256,
        'dropout': 0.3,
        'lr': 0.0005,
        'epochs': 20,
        'patience': 7,
        'batch_size': 16
    }
    
    model = ManualRNN(
        vocab_size=len(vocab),
        emb_size=config['emb_size'],
        hidden_size=config['hidden_size'],
        output_size=len(label2idx),
        dropout=config['dropout']
    ).to(device)
    
    print(f"Paramètres: {sum(p.numel() for p in model.parameters()):,}")
    
    class_weights = get_class_weights(train_labels, label2idx, device)
    criterion = nn.NLLLoss(weight=class_weights)
    optimizer = optim.Adam(model.parameters(), lr=config['lr'])
    
    # Entraîner
    print("\nEntraînement...")
    results = train_model(model, train_loader, val_loader, criterion, optimizer,
                         config, device, vocab.pad_idx)
    
    # Test
    test_loss, test_acc, test_preds, test_labels_list = evaluate(
        model, test_loader, criterion, device, vocab.pad_idx
    )
    results['test_acc'] = test_acc
    results['test_loss'] = test_loss
    
    print(f"\n✅ BASELINE:")
    print(f"  Val:  {results['best_val_acc']:.4f} ({results['best_val_acc']*100:.2f}%)")
    print(f"  Test: {test_acc:.4f} ({test_acc*100:.2f}%)")
    
    # Visualisations
    plot_training_curves(results, os.path.join(exp_dir, 'training.png'))
    plot_confusion_matrix(test_labels_list, test_preds, idx2label,
                         os.path.join(exp_dir, 'confusion.png'))
    visualize_embeddings_detailed(model, vocab,
                                 os.path.join(exp_dir, 'embeddings_pca.png'), method='pca')
    visualize_embeddings_detailed(model, vocab,
                                 os.path.join(exp_dir, 'embeddings_tsne.png'), method='tsne')
    
    # Sauvegarder
    save_config(config, exp_dir, results)
    torch.save({
        'model_state_dict': results['model_state'],
        'vocab': vocab,
        'label2idx': label2idx,
        'idx2label': idx2label,
        'config': config
    }, os.path.join(exp_dir, 'model.pth'))
    
    print(f"\nDossier: {exp_dir}/")


# ============================================================================
# MODE 2 : TF-IDF
# ============================================================================

def run_tfidf():
    """TF-IDF avec seuil auto"""
    exp_dir = create_experiment_dir('tfidf')
    print("\n" + "="*70)
    print("TF-IDF OPTIMISÉ")
    print("="*70)
    
    # Charger
    train_texts, train_labels = load_file('dataset/train.txt')
    val_texts, val_labels = load_file('dataset/val.txt')
    test_texts, test_labels = load_file('dataset/test.txt')
    
    # Compter pour comparaison
    word_counts = Counter()
    for text in train_texts:
        word_counts.update(tokenizer(text))
    
    # Vocab baseline
    vocab_baseline, _ = build_vocabulary(train_texts, min_freq=3, max_vocab=5000)
    
    # Vocab TF-IDF
    vocab_tfidf, tfidf_scores = build_vocabulary_tfidf(
        train_texts, min_freq=3, min_tfidf=None, max_vocab=5000, auto_threshold=True
    )
    
    # Comparer
    compare_vocabularies(vocab_baseline, vocab_tfidf, tfidf_scores, word_counts)
    get_emotion_words_scores(tfidf_scores)
    
    label2idx, idx2label = build_label_mapping(train_labels)
    
    # Datasets
    train_dataset = SentimentDataset(train_texts, train_labels, vocab_tfidf, label2idx, 25)
    val_dataset = SentimentDataset(val_texts, val_labels, vocab_tfidf, label2idx, 25)
    test_dataset = SentimentDataset(test_texts, test_labels, vocab_tfidf, label2idx, 25)
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    train_loader = DataLoader(train_dataset, batch_size=16, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=16)
    test_loader = DataLoader(test_dataset, batch_size=16)
    
    # Config
    config = {
        'emb_size': 128,
        'hidden_size': 256,
        'dropout': 0.3,
        'lr': 0.0005,
        'epochs': 20,
        'patience': 7,
        'batch_size': 16,
        'tfidf': True
    }
    
    model = ManualRNN(
        vocab_size=len(vocab_tfidf),
        emb_size=config['emb_size'],
        hidden_size=config['hidden_size'],
        output_size=len(label2idx),
        dropout=config['dropout']
    ).to(device)
    
    class_weights = get_class_weights(train_labels, label2idx, device)
    criterion = nn.NLLLoss(weight=class_weights)
    optimizer = optim.Adam(model.parameters(), lr=config['lr'])
    
    # Entraîner
    print("\nEntraînement avec vocab TF-IDF...")
    results = train_model(model, train_loader, val_loader, criterion, optimizer,
                         config, device, vocab_tfidf.pad_idx)
    
    # Test
    test_loss, test_acc, test_preds, test_labels_list = evaluate(
        model, test_loader, criterion, device, vocab_tfidf.pad_idx
    )
    results['test_acc'] = test_acc
    results['test_loss'] = test_loss
    
    print(f"\n✅ TF-IDF:")
    print(f"  Val:  {results['best_val_acc']:.4f} ({results['best_val_acc']*100:.2f}%)")
    print(f"  Test: {test_acc:.4f} ({test_acc*100:.2f}%)")
    
    # Visualisations
    plot_training_curves(results, os.path.join(exp_dir, 'training.png'))
    plot_confusion_matrix(test_labels_list, test_preds, idx2label,
                         os.path.join(exp_dir, 'confusion.png'))
    visualize_embeddings_detailed(model, vocab_tfidf,
                                 os.path.join(exp_dir, 'embeddings_pca.png'), method='pca')
    
    save_config(config, exp_dir, results)
    print(f"\nDossier: {exp_dir}/")


# ============================================================================
# MODE 3 : AUTO-SUPERVISÉ
# ============================================================================

def run_selfsup():
    """Auto-supervisé 128D"""
    exp_dir = create_experiment_dir('selfsup')
    print("\n" + "="*70)
    print("AUTO-SUPERVISÉ (128D)")
    print("="*70)
    
    # Charger
    train_texts, _ = load_file('dataset/train.txt')
    val_texts, _ = load_file('dataset/val.txt')
    
    # Vocab
    vocab, _ = build_vocabulary(train_texts, min_freq=3, max_vocab=5000)
    
    # Datasets
    print("\nCréation datasets contexte→mot...")
    train_dataset = ContextDataset(train_texts, vocab, context_size=2)
    val_dataset = ContextDataset(val_texts, vocab, context_size=2)
    print(f"  Train: {len(train_dataset)} exemples")
    print(f"  Val: {len(val_dataset)} exemples")
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    train_loader = DataLoader(train_dataset, batch_size=64, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=64)
    
    # Modèle
    model = ContextRNN(
        vocab_size=len(vocab), emb_size=128, hidden_size=256, dropout=0.3
    ).to(device)
    
    print(f"Paramètres: {sum(p.numel() for p in model.parameters()):,}")
    
    criterion = nn.NLLLoss()
    optimizer = optim.Adam(model.parameters(), lr=0.001)
    
    # Entraîner
    results = train_selfsupervised(
        model, train_loader, val_loader, criterion, optimizer,
        epochs=25, patience=7, device=device
    )
    
    print(f"\n✅ AUTO-SUPERVISÉ:")
    print(f"  Val: {results['best_val_acc']:.4f} ({results['best_val_acc']*100:.2f}%)")
    print(f"  Baseline: {1/len(vocab):.4f} ({100/len(vocab):.2f}%)")
    
    # Visualisations
    plot_training_curves_selfsup(results, os.path.join(exp_dir, 'training.png'))
    visualize_embeddings_detailed(model, vocab,
                                 os.path.join(exp_dir, 'embeddings_pca.png'), method='pca')
    visualize_embeddings_detailed(model, vocab,
                                 os.path.join(exp_dir, 'embeddings_tsne.png'), method='tsne')
    
    # Similarités
    analyze_similarities(model, vocab,
                        ['happy', 'sad', 'love', 'hate', 'good', 'bad'])
    
    print(f"\nDossier: {exp_dir}/")


# ============================================================================
# MODE 4 : COMPARAISON
# ============================================================================

def run_compare():
    """Compare supervisé vs auto-supervisé"""
    exp_dir = create_experiment_dir('compare')
    print("\n" + "="*70)
    print("COMPARAISON SUPERVISÉ vs AUTO-SUPERVISÉ")
    print("="*70)
    
    # Charger
    train_texts, train_labels = load_file('dataset/train.txt')
    val_texts, val_labels = load_file('dataset/val.txt')
    test_texts, test_labels = load_file('dataset/test.txt')
    
    vocab, _ = build_vocabulary(train_texts, min_freq=3, max_vocab=5000)
    label2idx, idx2label = build_label_mapping(train_labels)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    # === SUPERVISÉ ===
    print("\n1. SUPERVISÉ")
    print("-"*70)
    
    train_dataset_sup = SentimentDataset(train_texts, train_labels, vocab, label2idx, 25)
    val_dataset_sup = SentimentDataset(val_texts, val_labels, vocab, label2idx, 25)
    test_dataset_sup = SentimentDataset(test_texts, test_labels, vocab, label2idx, 25)
    
    train_loader_sup = DataLoader(train_dataset_sup, batch_size=16, shuffle=True)
    val_loader_sup = DataLoader(val_dataset_sup, batch_size=16)
    test_loader_sup = DataLoader(test_dataset_sup, batch_size=16)
    
    model_sup = ManualRNN(vocab_size=len(vocab), emb_size=128, hidden_size=256,
                         output_size=len(label2idx), dropout=0.3).to(device)
    
    class_weights = get_class_weights(train_labels, label2idx, device)
    criterion_sup = nn.NLLLoss(weight=class_weights)
    optimizer_sup = optim.Adam(model_sup.parameters(), lr=0.0005)
    
    config_sup = {'epochs': 20, 'patience': 7}
    results_sup = train_model(model_sup, train_loader_sup, val_loader_sup,
                             criterion_sup, optimizer_sup, config_sup, device, vocab.pad_idx)
    
    test_loss, test_acc, _, _ = evaluate(
        model_sup, test_loader_sup, criterion_sup, device, vocab.pad_idx
    )
    print(f"\nSupervisé - Test: {test_acc:.4f} ({test_acc*100:.2f}%)")
    
    # === AUTO-SUPERVISÉ ===
    print("\n2. AUTO-SUPERVISÉ")
    print("-"*70)
    
    train_dataset_self = ContextDataset(train_texts, vocab, context_size=2)
    val_dataset_self = ContextDataset(val_texts, vocab, context_size=2)
    
    train_loader_self = DataLoader(train_dataset_self, batch_size=64, shuffle=True)
    val_loader_self = DataLoader(val_dataset_self, batch_size=64)
    
    model_self = ContextRNN(vocab_size=len(vocab), emb_size=128,
                           hidden_size=256, dropout=0.3).to(device)
    
    criterion_self = nn.NLLLoss()
    optimizer_self = optim.Adam(model_self.parameters(), lr=0.001)
    
    results_self = train_selfsupervised(
        model_self, train_loader_self, val_loader_self,
        criterion_self, optimizer_self, 25, 7, device
    )
    
    print(f"\nAuto-Supervisé - Val: {results_self['best_val_acc']:.4f}")
    
    # === COMPARAISON ===
    print("\n3. COMPARAISON")
    print("-"*70)
    
    compare_embeddings(model_sup, model_self, vocab,
                      os.path.join(exp_dir, 'comparison.png'))
    
    with open(os.path.join(exp_dir, 'summary.txt'), 'w') as f:
        f.write("COMPARAISON\n" + "="*70 + "\n\n")
        f.write(f"Supervisé:      Test={test_acc:.4f}\n")
        f.write(f"Auto-Supervisé: Val={results_self['best_val_acc']:.4f}\n")
    
    print(f"\nDossier: {exp_dir}/")


# ============================================================================
# MODE 5 : GRID SEARCH
# ============================================================================

def grid_search():
    """Grid search hyperparamètres"""
    print("\n" + "="*70)
    print("GRID SEARCH - RECHERCHE HYPERPARAMÈTRES")
    print("="*70)
    
    exp_dir = create_experiment_dir('grid')
    print(f"Dossier: {exp_dir}")
    
    # Charger
    train_texts, train_labels = load_file('dataset/train.txt')
    val_texts, val_labels = load_file('dataset/val.txt')
    test_texts, test_labels = load_file('dataset/test.txt')
    
    vocab, _ = build_vocabulary(train_texts, min_freq=3, max_vocab=5000)
    label2idx, idx2label = build_label_mapping(train_labels)
    
    # Configurations à tester
    configs = [
        # Varie dropout
        {'name': 'Drop_0.2', 'emb_size': 64, 'hidden_size': 128, 'lr': 0.0005, 'dropout': 0.2},
        {'name': 'Drop_0.4', 'emb_size': 64, 'hidden_size': 128, 'lr': 0.0005, 'dropout': 0.4},
        
        # Varie hidden_size
        {'name': 'Hidden_64', 'emb_size': 64, 'hidden_size': 64, 'lr': 0.0005, 'dropout': 0.3},
        {'name': 'Hidden_256', 'emb_size': 64, 'hidden_size': 256, 'lr': 0.0005, 'dropout': 0.3},
        
        # Varie learning rate
        {'name': 'LR_0.001', 'emb_size': 64, 'hidden_size': 128, 'lr': 0.001, 'dropout': 0.3},
        {'name': 'LR_0.0001', 'emb_size': 64, 'hidden_size': 128, 'lr': 0.0001, 'dropout': 0.3},
    ]
    
    # Sauvegarder configs
    with open(os.path.join(exp_dir, 'grid_configurations.txt'), 'w') as f:
        f.write("="*70 + "\n")
        f.write("CONFIGURATIONS GRID SEARCH\n")
        f.write("="*70 + "\n")
        f.write(f"Nombre: {len(configs)}\n\n")
        for i, cfg in enumerate(configs, 1):
            f.write(f"{i}. {cfg['name']}\n")
            for key, val in cfg.items():
                if key != 'name':
                    f.write(f"   {key}: {val}\n")
            f.write("\n")
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    results_list = []
    
    for i, cfg in enumerate(configs, 1):
        print(f"\n{'='*70}")
        print(f"TEST {i}/{len(configs)}: {cfg['name']}")
        print(f"{'='*70}")
        
        cfg.update({'batch_size': 16, 'epochs': 20, 'patience': 7})
        
        # Datasets
        train_dataset = SentimentDataset(train_texts, train_labels, vocab, label2idx, 25)
        val_dataset = SentimentDataset(val_texts, val_labels, vocab, label2idx, 25)
        test_dataset = SentimentDataset(test_texts, test_labels, vocab, label2idx, 25)
        
        train_loader = DataLoader(train_dataset, batch_size=16, shuffle=True)
        val_loader = DataLoader(val_dataset, batch_size=16)
        test_loader = DataLoader(test_dataset, batch_size=16)
        
        # Modèle
        model = ManualRNN(
            vocab_size=len(vocab),
            emb_size=cfg['emb_size'],
            hidden_size=cfg['hidden_size'],
            output_size=len(label2idx),
            dropout=cfg['dropout']
        ).to(device)
        
        class_weights = get_class_weights(train_labels, label2idx, device)
        criterion = nn.NLLLoss(weight=class_weights)
        optimizer = optim.Adam(model.parameters(), lr=cfg['lr'])
        
        # Entraîner
        results = train_model(model, train_loader, val_loader, criterion, optimizer,
                            cfg, device, vocab.pad_idx)
        
        # Test
        test_loss, test_acc, test_preds, test_labels_list = evaluate(
            model, test_loader, criterion, device, vocab.pad_idx
        )
        results['test_acc'] = test_acc
        results['test_loss'] = test_loss
        results['test_preds'] = test_preds
        results['test_labels'] = test_labels_list
        results['config'] = cfg
        results_list.append(results)
        
        print(f"\nRésultats: Val={results['best_val_acc']:.4f}, Test={test_acc:.4f}")
    
    # Visualisations
    print("\n" + "="*70)
    print("VISUALISATIONS")
    print("="*70)
    plot_grid_search_results(results_list, os.path.join(exp_dir, 'comparison.png'))
    plot_grid_search_evolution(results_list, os.path.join(exp_dir, 'evolution.png'))
    
    # Résumé
    results_sorted = sorted(results_list, key=lambda x: x['test_acc'], reverse=True)
    
    with open(os.path.join(exp_dir, 'results_summary.txt'), 'w') as f:
        f.write("="*70 + "\n")
        f.write("RÉSUMÉ GRID SEARCH\n")
        f.write("="*70 + "\n\n")
        f.write(f"{'Rang':<5} {'Config':<20} {'Val':<10} {'Test':<10}\n")
        f.write("-"*70 + "\n")
        for rank, res in enumerate(results_sorted, 1):
            marker = " ← MEILLEUR" if rank == 1 else ""
            line = f"{rank:<5} {res['config']['name']:<20} {res['best_val_acc']:.4f}    {res['test_acc']:.4f}{marker}\n"
            f.write(line)
            print(line.strip())
    
    # Meilleur modèle
    best = results_sorted[0]
    torch.save({
        'model_state_dict': best['model_state'],
        'vocab': vocab,
        'label2idx': label2idx,
        'idx2label': idx2label,
        'config': best['config']
    }, os.path.join(exp_dir, 'best_model.pth'))
    
    print(f"\n✅ Meilleur: {best['config']['name']}")
    print(f"   Val:  {best['best_val_acc']:.4f}")
    print(f"   Test: {best['test_acc']:.4f}")
    print(f"\nDossier: {exp_dir}/")


# ============================================================================
# MAIN
# ============================================================================

def main():
    if len(sys.argv) < 2:
        print("\n" + "="*70)
        print("RNN PROJET - COMPLET")
        print("="*70)
        print("\nModes disponibles:")
        print("  python main.py baseline    # Baseline optimisé (128D)")
        print("  python main.py tfidf       # TF-IDF avec seuil auto")
        print("  python main.py selfsup     # Auto-supervisé (128D)")
        print("  python main.py compare     # Comparaison sup vs auto-sup")
        print("  python main.py grid        # Grid search hyperparamètres")
        return
    
    mode = sys.argv[1].lower()
    
    if mode == 'baseline':
        run_baseline()
    elif mode == 'tfidf':
        run_tfidf()
    elif mode in ['selfsup', 'auto']:
        run_selfsup()
    elif mode == 'compare':
        run_compare()
    elif mode == 'grid':
        grid_search()
    else:
        print(f"❌ Mode inconnu: {mode}")
        print("Modes: baseline, tfidf, selfsup, compare, grid")


if __name__ == "__main__":
    main()