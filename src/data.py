import torch
from torch.utils.data import Dataset
from collections import Counter


def load_file(filepath, separator=';'):
    """Charge un fichier texte au format 'phrase;label'"""
    texts, labels = [], []
    with open(filepath, 'r', encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            parts = line.rsplit(separator, 1)
            if len(parts) == 2:
                text, sentiment = parts
                texts.append(text.strip().lower())
                labels.append(sentiment.strip())
    return texts, labels


def tokenizer(text):
    """Découpe un texte en mots (simple split)"""
    return text.split()


class Vocabulary:
    """Vocabulaire avec gestion <PAD> et <UNK>"""
    def __init__(self, word2idx, unk_token="<UNK>"):
        self.word2idx = word2idx
        self.idx2word = {idx: word for word, idx in word2idx.items()}
        self.unk_token = unk_token
        self.unk_idx = word2idx[unk_token]
        self.pad_idx = word2idx["<PAD>"]
    
    def __len__(self):
        return len(self.word2idx)
    
    def __getitem__(self, word):
        return self.word2idx.get(word, self.unk_idx)
    
    def get_word(self, idx):
        return self.idx2word.get(idx, self.unk_token)


def build_vocabulary(texts, min_freq=3, max_vocab=5000):
    """Construit le vocabulaire depuis les textes"""
    word_counts = Counter()
    for text in texts:
        word_counts.update(tokenizer(text))
    
    # Filtrer par fréquence
    filtered = {w: c for w, c in word_counts.items() if c >= min_freq}
    most_common = sorted(filtered.items(), key=lambda x: x[1], reverse=True)[:max_vocab-2]
    
    # Créer le mapping
    word2idx = {"<PAD>": 0, "<UNK>": 1}
    for idx, (word, _) in enumerate(most_common, start=2):
        word2idx[word] = idx
    
    vocab = Vocabulary(word2idx)
    print(f"Vocabulaire: {len(vocab)} mots (min_freq={min_freq})")
    return vocab, word_counts


def build_label_mapping(labels):
    """Crée le mapping label <-> index"""
    unique_labels = sorted(set(labels))
    label2idx = {label: idx for idx, label in enumerate(unique_labels)}
    idx2label = {idx: label for label, idx in label2idx.items()}
    return label2idx, idx2label


class SentimentDataset(Dataset):
    """Dataset PyTorch"""
    def __init__(self, texts, labels, vocab, label2idx, max_length=25):
        self.texts = texts
        self.labels = labels
        self.vocab = vocab
        self.label2idx = label2idx
        self.max_length = max_length
    
    def __len__(self):
        return len(self.texts)
    
    def __getitem__(self, idx):
        # Tokeniser et encoder
        words = tokenizer(self.texts[idx])[:self.max_length]
        indices = [self.vocab[w] for w in words]
        actual_length = len(indices)
        
        # Padding
        if len(indices) < self.max_length:
            indices += [self.vocab.pad_idx] * (self.max_length - len(indices))
        
        label = self.label2idx[self.labels[idx]]
        return torch.tensor(indices, dtype=torch.long), label, actual_length


def get_class_weights(labels, label2idx, device):
    """Poids pour gérer le déséquilibre des classes"""
    class_counts = Counter([label2idx[lab] for lab in labels])
    num_classes = len(label2idx)
    
    weights = torch.tensor(
        [1.0 / class_counts[i] for i in range(num_classes)], 
        dtype=torch.float
    ).to(device)
    
    weights = weights / weights.sum() * num_classes
    return weights


def analyze_dataset(train_texts, train_labels, test_texts, test_labels):
    """Analyse statistique du dataset"""
    print("\n" + "="*70)
    print("ANALYSE DU DATASET")
    print("="*70)
    
    # Distribution des classes
    print("\nDistribution des classes (train):")
    train_dist = Counter(train_labels)
    for label in sorted(train_dist.keys()):
        count = train_dist[label]
        pct = count / len(train_labels) * 100
        print(f"  {label:10s}: {count:5d} ({pct:5.2f}%)")
    
    max_count = max(train_dist.values())
    min_count = min(train_dist.values())
    ratio = max_count / min_count
    print(f"\nRatio desequilibre: {ratio:.2f}:1")
    
    # Longueurs des séquences
    lengths = [len(tokenizer(text)) for text in train_texts]
    print(f"\nLongueur des sequences:")
    print(f"  Min: {min(lengths)}, Max: {max(lengths)}")
    print(f"  Moyenne: {sum(lengths)/len(lengths):.1f}")
    print(f"  Mediane: {sorted(lengths)[len(lengths)//2]}")
    
    # Vocabulaire
    word_counts = Counter()
    for text in train_texts:
        word_counts.update(tokenizer(text))
    
    freq_1 = sum(1 for c in word_counts.values() if c == 1)
    freq_2 = sum(1 for c in word_counts.values() if c == 2)
    
    print(f"\nVocabulaire:")
    print(f"  Total: {len(word_counts)} mots uniques")
    print(f"  Frequence = 1: {freq_1} mots ({freq_1/len(word_counts)*100:.1f}%)")
    print(f"  Frequence = 2: {freq_2} mots ({freq_2/len(word_counts)*100:.1f}%)")
    
    print("\nRecommandations:")
    print(f"  - min_freq=3 pour garder plus de vocabulaire")
    print(f"  - max_length=25 optimal (mediane={sorted(lengths)[len(lengths)//2]}, moyenne={sum(lengths)/len(lengths):.0f})")
    print(f"  - weighted loss (ratio {ratio:.1f}:1)")