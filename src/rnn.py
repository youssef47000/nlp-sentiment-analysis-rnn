import torch
import torch.nn as nn
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
from sklearn.metrics import confusion_matrix, classification_report, precision_recall_fscore_support
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE


class ManualRNN(nn.Module):
    """
    RNN avec récurrence manuelle - alimentation mot par mot
    
    Architecture (Figure 1 du sujet):
        Input (index) → One-Hot → Embedding (nn.Linear) → [Embedding ⊕ Hidden] →
        → i2h (nouveau hidden) + i2o (output) → LogSoftmax
    """
    
    def __init__(self, vocab_size, emb_size, hidden_size, output_size, dropout=0.5):
        super(ManualRNN, self).__init__()
        
        self.vocab_size = vocab_size
        self.emb_size = emb_size
        self.hidden_size = hidden_size
        self.output_size = output_size
        
        # Embedding : one-hot → dense (CONFORME AU SUJET)
        self.i2e = nn.Linear(vocab_size, emb_size, bias=False)
        
        # Couches récurrentes
        combined_size = emb_size + hidden_size
        self.i2h = nn.Linear(combined_size, hidden_size)
        self.i2o = nn.Linear(combined_size, output_size)
        
        # Dropout pour régularisation
        self.dropout = nn.Dropout(dropout)
        
        self.softmax = nn.LogSoftmax(dim=1)
        
        # Initialisation des poids
        self._init_weights()
    
    def _init_weights(self):
        """Initialisation Xavier pour une meilleure convergence"""
        nn.init.xavier_uniform_(self.i2e.weight)
        nn.init.xavier_uniform_(self.i2h.weight)
        nn.init.xavier_uniform_(self.i2o.weight)
        nn.init.zeros_(self.i2h.bias)
        nn.init.zeros_(self.i2o.bias)
    
    def forward(self, input_idx, hidden):
        """
        Forward pass pour UN SEUL MOT (récurrence explicite)
        
        Args:
            input_idx: (batch_size,) index du mot
            hidden: (batch_size, hidden_size) état caché
        
        Returns:
            output: (batch_size, output_size)
            hidden: (batch_size, hidden_size)
        """
        batch_size = input_idx.size(0)
        
        # One-hot encoding (MANUEL, conforme au sujet)
        input_onehot = torch.zeros(batch_size, self.vocab_size, 
                                   device=input_idx.device, dtype=torch.float32)
        input_onehot.scatter_(1, input_idx.unsqueeze(1), 1.0)
        
        # Embedding : one-hot → dense via nn.Linear
        embedded = self.i2e(input_onehot)
        embedded = self.dropout(embedded)
        
        # Combiner embedding + hidden
        combined = torch.cat((embedded, hidden), dim=1)
        
        # Nouveau hidden state
        hidden = torch.tanh(self.i2h(combined))
        hidden = self.dropout(hidden)
        
        # Output
        output = self.i2o(combined)
        output = self.softmax(output)
        
        return output, hidden
    
    def init_hidden(self, batch_size, device):
        """Initialise l'état caché à zéro"""
        return torch.zeros(batch_size, self.hidden_size, device=device)


def train_epoch(model, dataloader, criterion, optimizer, device, vocab_pad_idx):
    """
    Entraîne une époque : traite chaque phrase jusqu'à sa longueur réelle
    VERSION OPTIMISÉE avec affichage progression
    """
    model.train()
    total_loss = 0
    correct = 0
    total = 0
    
    num_batches = len(dataloader)
    print_every = max(num_batches // 10, 1)  # Afficher 10 fois par epoch
    
    for batch_idx, (text_indices, labels, lengths) in enumerate(dataloader):
        text_indices = text_indices.to(device)
        labels = labels.to(device)
        batch_size = text_indices.size(0)
        
        optimizer.zero_grad()
        
        # VRAIE OPTIMISATION : Encore séquentiel mais avec feedback
        last_outputs = []
        
        for i in range(batch_size):
            h = model.init_hidden(1, device)
            actual_len = lengths[i].item()
            
            for t in range(actual_len):
                word_idx = text_indices[i:i+1, t]
                output, h = model(word_idx, h)
            
            last_outputs.append(output)
        
        output = torch.cat(last_outputs, dim=0)
        
        loss = criterion(output, labels)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
        optimizer.step()
        
        total_loss += loss.item()
        _, predicted = torch.max(output, 1)
        correct += (predicted == labels).sum().item()
        total += labels.size(0)
        
        # Afficher progression
        if batch_idx % print_every == 0 or batch_idx == 0:
            curr_acc = correct / total if total > 0 else 0
            curr_loss = total_loss / (batch_idx + 1)
            progress = (batch_idx + 1) / num_batches * 100
            print(f"    [{progress:5.1f}%] Batch {batch_idx+1:4d}/{num_batches} | Loss: {curr_loss:.4f} | Acc: {curr_acc:.4f}", end='\r')
    
    print()  # Nouvelle ligne après la progression
    return total_loss / len(dataloader), correct / total


def evaluate(model, dataloader, criterion, device, vocab_pad_idx):
    """Évalue le modèle"""
    model.eval()
    total_loss = 0
    correct = 0
    total = 0
    all_preds = []
    all_labels = []
    
    with torch.no_grad():
        for text_indices, labels, lengths in dataloader:
            text_indices = text_indices.to(device)
            labels = labels.to(device)
            batch_size = text_indices.size(0)
            
            last_outputs = []
            
            # Traiter chaque phrase individuellement
            for i in range(batch_size):
                hidden = model.init_hidden(1, device)
                actual_len = lengths[i].item()
                
                # Boucle récurrente sur longueur réelle
                for t in range(actual_len):
                    word_idx = text_indices[i:i+1, t]
                    output, hidden = model(word_idx, hidden)
                
                last_outputs.append(output)
            
            output = torch.cat(last_outputs, dim=0)
            
            loss = criterion(output, labels)
            total_loss += loss.item()
            
            _, predicted = torch.max(output, 1)
            correct += (predicted == labels).sum().item()
            total += labels.size(0)
            
            all_preds.extend(predicted.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
    
    return total_loss / len(dataloader), correct / total, all_preds, all_labels


def predict_text(model, text, vocab, label2idx, idx2label, max_length, device):
    """Prédit le sentiment d'un texte"""
    from data import tokenizer
    
    model.eval()
    words = tokenizer(text.lower())[:max_length]
    indices = [vocab[w] for w in words]
    actual_length = len(indices)
    
    if len(indices) < max_length:
        indices += [vocab.pad_idx] * (max_length - len(indices))
    
    text_tensor = torch.tensor([indices], dtype=torch.long).to(device)
    
    with torch.no_grad():
        hidden = model.init_hidden(1, device)
        
        # Boucle sur longueur réelle uniquement
        for t in range(actual_length):
            word_idx = text_tensor[:, t]
            output, hidden = model(word_idx, hidden)
        
        probas = torch.exp(output).squeeze().cpu().numpy()
        pred_idx = probas.argmax()
        prediction = idx2label[pred_idx]
    
    return prediction, probas


# ============================================================================
# VISUALISATIONS TRAINING
# ============================================================================

def plot_training_curves(results, save_path='viz/training_curves.png'):
    """Courbes d'apprentissage Train/Val + point Test final"""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 5))
    epochs = range(1, len(results['train_accs']) + 1)
    
    # Loss
    ax1.plot(epochs, results['train_losses'], 'b-', label='Train', linewidth=2, marker='o', markersize=4)
    ax1.plot(epochs, results['val_losses'], 'r-', label='Validation', linewidth=2, marker='s', markersize=4)
    
    # Point test final
    if 'test_loss' in results:
        best_epoch = np.argmax(results['val_accs']) + 1
        ax1.plot(best_epoch, results['test_loss'], 'g*', markersize=15, 
                label=f"Test = {results['test_loss']:.3f}", zorder=5)
    
    ax1.set_xlabel('Epoque', fontsize=12)
    ax1.set_ylabel('Loss', fontsize=12)
    ax1.set_title('Evolution de la Loss', fontsize=14, fontweight='bold')
    ax1.legend(fontsize=10)
    ax1.grid(True, alpha=0.3)
    
    # Accuracy
    ax2.plot(epochs, results['train_accs'], 'b-', label='Train', linewidth=2, marker='o', markersize=4)
    ax2.plot(epochs, results['val_accs'], 'r-', label='Validation', linewidth=2, marker='s', markersize=4)
    
    # Point test final
    if 'test_acc' in results:
        best_epoch = np.argmax(results['val_accs']) + 1
        ax2.plot(best_epoch, results['test_acc'], 'g*', markersize=15,
                label=f"Test = {results['test_acc']:.3f}", zorder=5)
        ax2.axhline(y=results['test_acc'], color='g', linestyle='--', alpha=0.3)
    
    ax2.set_xlabel('Epoque', fontsize=12)
    ax2.set_ylabel('Accuracy', fontsize=12)
    ax2.set_title("Evolution de l'Accuracy", fontsize=14, fontweight='bold')
    ax2.legend(fontsize=10)
    ax2.grid(True, alpha=0.3)
    ax2.set_ylim([0, 1])
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"Courbes: {save_path}")


def plot_confusion_matrix(y_true, y_pred, labels, save_path='viz/confusion_matrix.png'):
    """Matrice de confusion avec pourcentages"""
    cm = confusion_matrix(y_true, y_pred)
    cm_percent = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis] * 100
    
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))
    
    # Matrice absolue
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=labels, yticklabels=labels, ax=ax1, cbar_kws={'label': 'Count'})
    ax1.set_xlabel('Prediction', fontsize=12)
    ax1.set_ylabel('Verite', fontsize=12)
    ax1.set_title('Matrice de Confusion (Absolue)', fontsize=14, fontweight='bold')
    
    # Matrice en pourcentages
    sns.heatmap(cm_percent, annot=True, fmt='.1f', cmap='Greens',
                xticklabels=labels, yticklabels=labels, ax=ax2, cbar_kws={'label': 'Pourcentage (%)'})
    ax2.set_xlabel('Prediction', fontsize=12)
    ax2.set_ylabel('Verite', fontsize=12)
    ax2.set_title('Matrice de Confusion (Pourcentage)', fontsize=14, fontweight='bold')
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"Matrice: {save_path}")

def plot_class_performance(y_true, y_pred, labels, save_path='viz/class_performance.png'):
    """Performance détaillée par classe"""
    # FIX: Convertir labels en liste si c'est un dict
    if isinstance(labels, dict):
        labels = [labels[i] for i in range(len(labels))]
    
    precision, recall, f1, support = precision_recall_fscore_support(y_true, y_pred, labels=range(len(labels)))
    
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))
    
    x = np.arange(len(labels))
    width = 0.25
    
    # Graphique 1: Precision/Recall/F1
    ax1.bar(x - width, precision, width, label='Precision', color='skyblue')
    ax1.bar(x, recall, width, label='Recall', color='lightcoral')
    ax1.bar(x + width, f1, width, label='F1-Score', color='lightgreen')
    
    ax1.set_xlabel('Classe', fontsize=12)
    ax1.set_ylabel('Score', fontsize=12)
    ax1.set_title('Metriques par Classe', fontsize=14, fontweight='bold')
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, rotation=45, ha='right')
    ax1.legend()
    ax1.grid(True, alpha=0.3, axis='y')
    ax1.set_ylim([0, 1])
    
    # Graphique 2: Support (nombre d'exemples)
    # FIX: Utiliser x au lieu de labels
    colors = plt.cm.viridis(support / support.max())
    bars = ax2.bar(x, support, color=colors)
    ax2.set_xlabel('Classe', fontsize=12)
    ax2.set_ylabel('Nombre d\'exemples', fontsize=12)
    ax2.set_title('Distribution des Classes (Test Set)', fontsize=14, fontweight='bold')
    ax2.set_xticks(x)
    ax2.set_xticklabels(labels, rotation=45, ha='right')
    
    # Ajouter les valeurs sur les barres
    for bar in bars:
        height = bar.get_height()
        ax2.text(bar.get_x() + bar.get_width()/2., height,
                f'{int(height)}',
                ha='center', va='bottom', fontsize=10)
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"Performance par classe: {save_path}")


# ============================================================================
# VISUALISATIONS GRID SEARCH
# ============================================================================

def plot_grid_search_results(results_list, save_path='viz/grid_search_comparison.png'):
    """Comparaison visuelle des résultats du grid search"""
    
    configs = [r['config']['name'] for r in results_list]
    val_accs = [r['best_val_acc'] for r in results_list]
    test_accs = [r['test_acc'] for r in results_list]
    test_losses = [r['test_loss'] for r in results_list]
    
    # Extraire les hyperparamètres
    hidden_sizes = [r['config']['hidden_size'] for r in results_list]
    dropouts = [r['config']['dropout'] for r in results_list]
    lrs = [r['config']['lr'] for r in results_list]
    
    fig = plt.figure(figsize=(18, 10))
    gs = fig.add_gridspec(2, 3, hspace=0.3, wspace=0.3)
    
    # 1. Comparaison Val vs Test Accuracy
    ax1 = fig.add_subplot(gs[0, :2])
    x = np.arange(len(configs))
    width = 0.35
    
    bars1 = ax1.bar(x - width/2, val_accs, width, label='Val Accuracy', color='steelblue', alpha=0.8)
    bars2 = ax1.bar(x + width/2, test_accs, width, label='Test Accuracy', color='coral', alpha=0.8)
    
    ax1.set_xlabel('Configuration', fontsize=12)
    ax1.set_ylabel('Accuracy', fontsize=12)
    ax1.set_title('Comparaison Val vs Test Accuracy', fontsize=14, fontweight='bold')
    ax1.set_xticks(x)
    ax1.set_xticklabels(configs, rotation=45, ha='right')
    ax1.legend()
    ax1.grid(True, alpha=0.3, axis='y')
    ax1.set_ylim([0, 1])
    
    # Ajouter les valeurs sur les barres
    for bars in [bars1, bars2]:
        for bar in bars:
            height = bar.get_height()
            ax1.text(bar.get_x() + bar.get_width()/2., height,
                    f'{height:.3f}',
                    ha='center', va='bottom', fontsize=9)
    
    # 2. Test Loss
    ax2 = fig.add_subplot(gs[0, 2])
    colors = plt.cm.RdYlGn_r(np.linspace(0.3, 0.9, len(configs)))
    bars = ax2.barh(configs, test_losses, color=colors)
    ax2.set_xlabel('Test Loss', fontsize=12)
    ax2.set_title('Test Loss par Config', fontsize=12, fontweight='bold')
    ax2.invert_yaxis()
    ax2.grid(True, alpha=0.3, axis='x')
    
    for i, bar in enumerate(bars):
        width = bar.get_width()
        ax2.text(width, bar.get_y() + bar.get_height()/2.,
                f'{width:.3f}',
                ha='left', va='center', fontsize=9)
    
    # 3. Impact du hidden_size
    ax3 = fig.add_subplot(gs[1, 0])
    ax3.scatter(hidden_sizes, test_accs, s=150, c=test_accs, cmap='viridis', alpha=0.7, edgecolors='black')
    for i, config in enumerate(configs):
        ax3.annotate(config, (hidden_sizes[i], test_accs[i]), 
                    fontsize=8, ha='right', va='bottom')
    ax3.set_xlabel('Hidden Size', fontsize=12)
    ax3.set_ylabel('Test Accuracy', fontsize=12)
    ax3.set_title('Impact de Hidden Size', fontsize=12, fontweight='bold')
    ax3.grid(True, alpha=0.3)
    
    # 4. Impact du dropout
    ax4 = fig.add_subplot(gs[1, 1])
    ax4.scatter(dropouts, test_accs, s=150, c=test_accs, cmap='plasma', alpha=0.7, edgecolors='black')
    for i, config in enumerate(configs):
        ax4.annotate(config, (dropouts[i], test_accs[i]), 
                    fontsize=8, ha='right', va='bottom')
    ax4.set_xlabel('Dropout', fontsize=12)
    ax4.set_ylabel('Test Accuracy', fontsize=12)
    ax4.set_title('Impact du Dropout', fontsize=12, fontweight='bold')
    ax4.grid(True, alpha=0.3)
    
    # 5. Impact du learning rate
    ax5 = fig.add_subplot(gs[1, 2])
    ax5.scatter(lrs, test_accs, s=150, c=test_accs, cmap='coolwarm', alpha=0.7, edgecolors='black')
    for i, config in enumerate(configs):
        ax5.annotate(config, (lrs[i], test_accs[i]), 
                    fontsize=8, ha='right', va='bottom')
    ax5.set_xlabel('Learning Rate', fontsize=12)
    ax5.set_ylabel('Test Accuracy', fontsize=12)
    ax5.set_title('Impact du Learning Rate', fontsize=12, fontweight='bold')
    ax5.set_xscale('log')
    ax5.grid(True, alpha=0.3)
    
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"Grid search visualisation: {save_path}")


def plot_grid_search_evolution(results_list, save_path='viz/grid_search_evolution.png'):
    """Évolution de l'entraînement pour chaque configuration"""
    
    n_configs = len(results_list)
    fig, axes = plt.subplots(2, n_configs, figsize=(5*n_configs, 10))
    
    if n_configs == 1:
        axes = axes.reshape(2, 1)
    
    for i, results in enumerate(results_list):
        config_name = results['config']['name']
        epochs = range(1, len(results['train_accs']) + 1)
        
        # Loss
        axes[0, i].plot(epochs, results['train_losses'], 'b-', label='Train', linewidth=2)
        axes[0, i].plot(epochs, results['val_losses'], 'r-', label='Val', linewidth=2)
        axes[0, i].set_title(f'{config_name} - Loss', fontweight='bold')
        axes[0, i].set_xlabel('Epoque')
        axes[0, i].set_ylabel('Loss')
        axes[0, i].legend()
        axes[0, i].grid(True, alpha=0.3)
        
        # Accuracy
        axes[1, i].plot(epochs, results['train_accs'], 'b-', label='Train', linewidth=2)
        axes[1, i].plot(epochs, results['val_accs'], 'r-', label='Val', linewidth=2)
        axes[1, i].axhline(y=results['test_acc'], color='g', linestyle='--', 
                          label=f"Test={results['test_acc']:.3f}", linewidth=2)
        axes[1, i].set_title(f'{config_name} - Accuracy', fontweight='bold')
        axes[1, i].set_xlabel('Epoque')
        axes[1, i].set_ylabel('Accuracy')
        axes[1, i].legend()
        axes[1, i].grid(True, alpha=0.3)
        axes[1, i].set_ylim([0, 1])
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"Grid search evolution: {save_path}")


def print_classification_report(y_true, y_pred, labels):
    """Rapport détaillé"""
    print("\n" + "="*70)
    print("RAPPORT DE CLASSIFICATION")
    print("="*70)
    print(classification_report(y_true, y_pred, target_names=labels, digits=4))


def visualize_embeddings(model, vocab, method='pca', n_words=500, 
                         save_path='viz/embeddings.png'):
    """Visualise les embeddings appris"""
    embedding_matrix = model.i2e.weight.data.cpu().numpy().T
    embedding_matrix = embedding_matrix[:min(n_words, len(vocab))]
    
    if method == 'pca':
        reducer = PCA(n_components=2)
        embeddings_2d = reducer.fit_transform(embedding_matrix)
        title = f'Embeddings (PCA) - {len(embeddings_2d)} mots'
    else:
        reducer = TSNE(n_components=2, random_state=42, perplexity=30)
        embeddings_2d = reducer.fit_transform(embedding_matrix)
        title = f'Embeddings (t-SNE) - {len(embeddings_2d)} mots'
    
    plt.figure(figsize=(14, 10))
    plt.scatter(embeddings_2d[:, 0], embeddings_2d[:, 1], 
               alpha=0.5, s=30, c=range(len(embeddings_2d)), cmap='viridis')
    
    words_to_show = ['<PAD>', '<UNK>', 'happy', 'sad', 'angry', 'fear', 
                     'love', 'feel', 'like', 'good', 'bad']
    
    for word in words_to_show:
        if word in vocab.word2idx:
            idx = vocab.word2idx[word]
            if idx < len(embeddings_2d):
                plt.annotate(word, 
                           xy=(embeddings_2d[idx, 0], embeddings_2d[idx, 1]),
                           xytext=(5, 5), textcoords='offset points',
                           fontsize=9, weight='bold')
    
    plt.xlabel('Dimension 1')
    plt.ylabel('Dimension 2')
    plt.title(title)
    plt.colorbar(label='Index du mot')
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"Embeddings: {save_path}")


def visualize_embeddings_detailed(model, vocab, save_path, method='pca'):
    """Alias pour compatibilité avec main.py"""
    visualize_embeddings(model, vocab, method=method, save_path=save_path)
