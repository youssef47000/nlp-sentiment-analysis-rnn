"""
Auto-supervisé ULTRA-RAPIDE avec subsampling
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
import numpy as np
import random

from data import tokenizer


# ============================================================================
# DATASET AVEC SUBSAMPLING
# ============================================================================

class ContextDataset(Dataset):
    """Dataset contexte→mot avec subsampling pour accélérer"""
    def __init__(self, texts, vocab, context_size=2, max_examples=50000):
        self.vocab = vocab
        self.examples = []
        
        print(f"  Génération exemples (context_size={context_size}, max={max_examples})...")
        
        # Générer TOUS les exemples d'abord
        all_examples = []
        for text in texts:
            words = tokenizer(text)
            for pos in range(context_size, len(words) - context_size):
                left = words[pos - context_size:pos]
                right = words[pos + 1:pos + 1 + context_size]
                target = words[pos]
                
                context = [vocab[w] for w in left + right]
                target_idx = vocab[target]
                all_examples.append((context, target_idx, len(context)))
        
        # Subsample si trop d'exemples
        if len(all_examples) > max_examples:
            print(f"  Subsampling: {len(all_examples)} → {max_examples}")
            self.examples = random.sample(all_examples, max_examples)
        else:
            self.examples = all_examples
    
    def __len__(self):
        return len(self.examples)
    
    def __getitem__(self, idx):
        context, target, length = self.examples[idx]
        return (
            torch.tensor(context, dtype=torch.long),
            torch.tensor(target, dtype=torch.long),
            length
        )


# ============================================================================
# MODÈLE
# ============================================================================

class ContextRNN(nn.Module):
    """RNN contexte→mot avec embeddings 128D"""
    def __init__(self, vocab_size, emb_size=128, hidden_size=256, dropout=0.3):
        super(ContextRNN, self).__init__()
        self.vocab_size = vocab_size
        self.emb_size = emb_size
        self.hidden_size = hidden_size
        
        self.i2e = nn.Linear(vocab_size, emb_size, bias=False)
        
        combined_size = emb_size + hidden_size
        self.i2h = nn.Linear(combined_size, hidden_size)
        self.i2o = nn.Linear(combined_size, vocab_size)
        
        self.dropout = nn.Dropout(dropout)
        self.softmax = nn.LogSoftmax(dim=1)
        
        nn.init.xavier_uniform_(self.i2e.weight)
        nn.init.xavier_uniform_(self.i2h.weight)
        nn.init.xavier_uniform_(self.i2o.weight)
        nn.init.zeros_(self.i2h.bias)
        nn.init.zeros_(self.i2o.bias)
    
    def forward(self, input_idx, hidden):
        batch_size = input_idx.size(0)
        
        # One-hot
        input_onehot = torch.zeros(batch_size, self.vocab_size, 
                                   device=input_idx.device, dtype=torch.float32)
        input_onehot.scatter_(1, input_idx.unsqueeze(1), 1.0)
        
        # Embedding
        embedded = self.i2e(input_onehot)
        embedded = self.dropout(embedded)
        
        # Combine
        combined = torch.cat((embedded, hidden), dim=1)
        
        # Hidden
        hidden = torch.tanh(self.i2h(combined))
        hidden = self.dropout(hidden)
        
        # Output
        output = self.i2o(combined)
        output = self.softmax(output)
        
        return output, hidden
    
    def init_hidden(self, batch_size, device):
        return torch.zeros(batch_size, self.hidden_size, device=device)


# ============================================================================
# ENTRAÎNEMENT RAPIDE
# ============================================================================

def train_epoch_context(model, dataloader, criterion, optimizer, device):
    """Entraîne une époque - VERSION RAPIDE"""
    model.train()
    total_loss = 0
    correct = 0
    total = 0
    
    for contexts, targets, lengths in dataloader:
        contexts = contexts.to(device)
        targets = targets.to(device)
        batch_size = contexts.size(0)
        max_len = contexts.size(1)
        
        optimizer.zero_grad()
        
        # Traiter tout le batch en parallèle
        hidden = model.init_hidden(batch_size, device)
        for t in range(max_len):
            word_idx = contexts[:, t]
            output, hidden = model(word_idx, hidden)
        
        loss = criterion(output, targets)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
        optimizer.step()
        
        total_loss += loss.item()
        _, predicted = torch.max(output, 1)
        correct += (predicted == targets).sum().item()
        total += targets.size(0)
    
    return total_loss / len(dataloader), correct / total


def evaluate_context(model, dataloader, criterion, device):
    """Évalue - VERSION RAPIDE"""
    model.eval()
    total_loss = 0
    correct = 0
    total = 0
    
    with torch.no_grad():
        for contexts, targets, lengths in dataloader:
            contexts = contexts.to(device)
            targets = targets.to(device)
            batch_size = contexts.size(0)
            max_len = contexts.size(1)
            
            # Traiter tout le batch en parallèle
            hidden = model.init_hidden(batch_size, device)
            for t in range(max_len):
                word_idx = contexts[:, t]
                output, hidden = model(word_idx, hidden)
            
            loss = criterion(output, targets)
            total_loss += loss.item()
            
            _, predicted = torch.max(output, 1)
            correct += (predicted == targets).sum().item()
            total += targets.size(0)
    
    return total_loss / len(dataloader), correct / total


def train_selfsupervised(model, train_loader, val_loader, criterion, optimizer,
                         epochs, patience, device):
    """Entraîne avec early stopping"""
    best_val_acc = 0
    patience_counter = 0
    train_accs, val_accs = [], []
    train_losses, val_losses = [], []
    best_state = None
    
    print("\nEntraînement auto-supervisé...")
    print("-" * 70)
    
    for epoch in range(epochs):
        train_loss, train_acc = train_epoch_context(
            model, train_loader, criterion, optimizer, device
        )
        val_loss, val_acc = evaluate_context(model, val_loader, criterion, device)
        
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
        'val_losses': val_losses
    }


# ============================================================================
# VISUALISATIONS
# ============================================================================

def visualize_embeddings_detailed(model, vocab, save_path, method='pca'):
    """Visualisation embeddings"""
    
    emb = model.i2e.weight.data.cpu().numpy().T
    
    emotion_categories = {
        'joy': ['happy', 'joy', 'excited', 'good', 'great', 'wonderful', 'pleased'],
        'sadness': ['sad', 'depressed', 'unhappy', 'miserable', 'down', 'blue'],
        'anger': ['angry', 'mad', 'furious', 'irritated', 'annoyed', 'upset'],
        'fear': ['afraid', 'scared', 'frightened', 'anxious', 'worried', 'nervous'],
        'love': ['love', 'adore', 'cherish', 'like', 'fond'],
        'surprise': ['surprised', 'amazed', 'shocked', 'astonished']
    }
    
    if method == 'pca':
        reducer = PCA(n_components=2)
        emb_2d = reducer.fit_transform(emb[:1000])
        title = f'Embeddings (PCA) - Variance: {reducer.explained_variance_ratio_.sum():.2%}'
    else:
        reducer = TSNE(n_components=2, random_state=42, perplexity=30)
        emb_2d = reducer.fit_transform(emb[:500])
        title = 'Embeddings (t-SNE)'
    
    fig, ax = plt.subplots(figsize=(16, 12))
    
    colors_map = {
        'joy': 'gold',
        'sadness': 'blue',
        'anger': 'red',
        'fear': 'purple',
        'love': 'pink',
        'surprise': 'orange'
    }
    
    ax.scatter(emb_2d[:, 0], emb_2d[:, 1], 
              alpha=0.2, s=20, c='lightgray', label='Autres mots')
    
    for emotion, words in emotion_categories.items():
        indices = []
        for word in words:
            if word in vocab.word2idx:
                idx = vocab.word2idx[word]
                if idx < len(emb_2d):
                    indices.append(idx)
        
        if indices:
            emotion_points = emb_2d[indices]
            ax.scatter(emotion_points[:, 0], emotion_points[:, 1],
                      s=150, alpha=0.8, c=colors_map[emotion],
                      edgecolors='black', linewidth=2,
                      label=emotion.capitalize(), zorder=10)
            
            for idx, word in zip(indices, words):
                if word in vocab.word2idx and vocab.word2idx[word] < len(emb_2d):
                    ax.annotate(word,
                              xy=(emb_2d[idx, 0], emb_2d[idx, 1]),
                              xytext=(5, 5), textcoords='offset points',
                              fontsize=11, weight='bold',
                              bbox=dict(boxstyle='round,pad=0.4',
                                      facecolor=colors_map[emotion],
                                      alpha=0.7, edgecolor='black'))
    
    ax.set_xlabel('Dimension 1', fontsize=13)
    ax.set_ylabel('Dimension 2', fontsize=13)
    ax.set_title(title, fontsize=15, fontweight='bold')
    ax.legend(loc='best', fontsize=11)
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"Embeddings: {save_path}")


def compare_embeddings(model_sup, model_self, vocab, save_path):
    """Compare embeddings supervisés vs auto-supervisés"""
    
    emb_sup = model_sup.i2e.weight.data.cpu().numpy().T[:1000]
    emb_self = model_self.i2e.weight.data.cpu().numpy().T[:1000]
    
    pca_sup = PCA(n_components=2)
    pca_self = PCA(n_components=2)
    
    emb_sup_2d = pca_sup.fit_transform(emb_sup)
    emb_self_2d = pca_self.fit_transform(emb_self)
    
    var_sup = pca_sup.explained_variance_ratio_.sum()
    var_self = pca_self.explained_variance_ratio_.sum()
    
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(20, 9))
    
    emotion_words = ['happy', 'sad', 'angry', 'fear', 'love', 'good', 'bad', 
                     'feel', 'like', 'really']
    
    colors_map = {
        'happy': 'gold', 'sad': 'blue', 'angry': 'red',
        'fear': 'purple', 'love': 'pink', 'good': 'green',
        'bad': 'brown', 'feel': 'cyan', 'like': 'magenta',
        'really': 'orange'
    }
    
    # Supervisé
    ax1.scatter(emb_sup_2d[:, 0], emb_sup_2d[:, 1], 
               alpha=0.2, s=20, c='lightgray')
    
    for word in emotion_words:
        if word in vocab.word2idx:
            idx = vocab.word2idx[word]
            if idx < len(emb_sup_2d):
                ax1.scatter(emb_sup_2d[idx, 0], emb_sup_2d[idx, 1],
                          s=200, c=colors_map.get(word, 'black'),
                          edgecolors='black', linewidth=2, zorder=10)
                ax1.annotate(word,
                           xy=(emb_sup_2d[idx, 0], emb_sup_2d[idx, 1]),
                           xytext=(5, 5), textcoords='offset points',
                           fontsize=12, weight='bold',
                           bbox=dict(boxstyle='round', facecolor=colors_map.get(word, 'white'),
                                   alpha=0.8, edgecolor='black'))
    
    ax1.set_title(f'Supervisé - Variance: {var_sup:.1%}', 
                 fontsize=14, fontweight='bold')
    ax1.grid(True, alpha=0.3)
    
    # Auto-supervisé
    ax2.scatter(emb_self_2d[:, 0], emb_self_2d[:, 1], 
               alpha=0.2, s=20, c='lightgray')
    
    for word in emotion_words:
        if word in vocab.word2idx:
            idx = vocab.word2idx[word]
            if idx < len(emb_self_2d):
                ax2.scatter(emb_self_2d[idx, 0], emb_self_2d[idx, 1],
                          s=200, c=colors_map.get(word, 'black'),
                          edgecolors='black', linewidth=2, zorder=10)
                ax2.annotate(word,
                           xy=(emb_self_2d[idx, 0], emb_self_2d[idx, 1]),
                           xytext=(5, 5), textcoords='offset points',
                           fontsize=12, weight='bold',
                           bbox=dict(boxstyle='round', facecolor=colors_map.get(word, 'white'),
                                   alpha=0.8, edgecolor='black'))
    
    ax2.set_title(f'Auto-Supervisé - Variance: {var_self:.1%}', 
                 fontsize=14, fontweight='bold')
    ax2.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"Comparaison: {save_path}")


def analyze_similarities(model, vocab, target_words, top_k=10):
    """Analyse similarités cosinus"""
    emb = model.i2e.weight.data.cpu().numpy().T
    
    norms = np.linalg.norm(emb, axis=1, keepdims=True)
    emb_norm = emb / (norms + 1e-8)
    
    print("\n" + "="*70)
    print("ANALYSE SIMILARITÉS (Cosinus)")
    print("="*70)
    
    for target in target_words:
        if target not in vocab.word2idx:
            continue
        
        idx = vocab.word2idx[target]
        vec = emb_norm[idx]
        
        sims = np.dot(emb_norm, vec)
        top_idx = np.argsort(sims)[::-1][:top_k+1]
        
        print(f"\nMots similaires à '{target}':")
        for rank, i in enumerate(top_idx, 1):
            if i == idx:
                continue
            word = vocab.get_word(i)
            print(f"  {rank:2d}. {word:20s} ({sims[i]:.4f})")


def plot_training_curves_selfsup(results, save_path):
    """Courbes d'entraînement"""
    epochs = range(1, len(results['train_accs']) + 1)
    
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
    
    # Loss
    ax1.plot(epochs, results['train_losses'], 'b-', label='Train', linewidth=2)
    ax1.plot(epochs, results['val_losses'], 'r-', label='Validation', linewidth=2)
    ax1.set_xlabel('Époque')
    ax1.set_ylabel('Loss')
    ax1.set_title('Loss')
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    
    # Accuracy
    ax2.plot(epochs, results['train_accs'], 'b-', label='Train', linewidth=2)
    ax2.plot(epochs, results['val_accs'], 'r-', label='Validation', linewidth=2)
    ax2.axhline(y=results['best_val_acc'], color='g', linestyle='--', 
               label=f'Meilleur: {results["best_val_acc"]:.4f}')
    ax2.set_xlabel('Époque')
    ax2.set_ylabel('Accuracy')
    ax2.set_title('Accuracy')
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"Courbes: {save_path}")