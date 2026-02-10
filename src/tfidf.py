"""
Module TF-IDF optimisé pour filtrage du vocabulaire
Partie 4 : Meilleure sélection de mots informatifs
"""

import numpy as np
from collections import Counter
from data import tokenizer, Vocabulary


def compute_tfidf_scores(texts):
    """Calcule scores TF-IDF pour tous les mots"""
    n_docs = len(texts)
    
    # IDF : log(N / nb_docs_contenant_mot)
    doc_freq = Counter()
    for text in texts:
        words = set(tokenizer(text))
        doc_freq.update(words)
    
    idf = {word: np.log(n_docs / df) for word, df in doc_freq.items()}
    
    # TF-IDF moyen par mot
    tfidf_scores = {word: [] for word in idf.keys()}
    
    for text in texts:
        words = tokenizer(text)
        word_count = len(words)
        if word_count == 0:
            continue
        
        tf = Counter(words)
        for word in tf:
            if word in idf:
                tfidf_scores[word].append((tf[word] / word_count) * idf[word])
    
    avg_tfidf = {word: np.mean(scores) if scores else 0.0 
                 for word, scores in tfidf_scores.items()}
    
    return avg_tfidf


def analyze_tfidf_distribution(tfidf_scores, word_counts):
    """Analyse détaillée de la distribution TF-IDF"""
    scores = np.array(list(tfidf_scores.values()))
    
    print("\n" + "="*70)
    print("ANALYSE TF-IDF DÉTAILLÉE")
    print("="*70)
    print(f"Nombre de mots total: {len(scores)}")
    print(f"\nStatistiques scores:")
    print(f"  Min:     {scores.min():.6f}")
    print(f"  Max:     {scores.max():.6f}")
    print(f"  Moyenne: {scores.mean():.6f}")
    print(f"  Médiane: {np.median(scores):.6f}")
    print(f"  Std:     {scores.std():.6f}")
    
    # Percentiles
    percentiles = [5, 10, 20, 25, 30, 50, 75, 90]
    print(f"\nPercentiles (pour choisir min_tfidf):")
    for p in percentiles:
        val = np.percentile(scores, p)
        print(f"  {p:3d}%: {val:.6f}  → élimine {p}% mots + communs")
    
    # Recommandations
    p10 = np.percentile(scores, 10)
    p20 = np.percentile(scores, 20)
    p25 = np.percentile(scores, 25)
    
    print(f"\n💡 RECOMMANDATIONS SEUILS:")
    print(f"  Conservative (10%): min_tfidf = {p10:.4f}")
    print(f"  Modéré      (20%): min_tfidf = {p20:.4f}")
    print(f"  Agressif    (25%): min_tfidf = {p25:.4f}")
    
    # Mots avec scores bas (communs non-informatifs)
    sorted_words = sorted(tfidf_scores.items(), key=lambda x: x[1])
    
    print(f"\n📊 15 MOTS AVEC SCORES LES + BAS (à éliminer):")
    for word, score in sorted_words[:15]:
        freq = word_counts.get(word, 0)
        print(f"  {word:20s}: TF-IDF={score:.6f}  freq={freq}")
    
    # Mots avec scores hauts mais pas trop rares
    mid_high = [w for w in sorted_words if 0.3 < w[1] < 1.0 and word_counts.get(w[0], 0) > 50]
    mid_high.sort(key=lambda x: x[1], reverse=True)
    
    print(f"\n✅ 10 MOTS INFORMATIFS (haute TF-IDF, fréq > 50):")
    for word, score in mid_high[:10]:
        freq = word_counts.get(word, 0)
        print(f"  {word:20s}: TF-IDF={score:.6f}  freq={freq}")
    
    return {
        'p10': p10,
        'p20': p20,
        'p25': p25
    }


def build_vocabulary_tfidf(texts, min_freq=3, min_tfidf=None, max_vocab=5000, 
                           auto_threshold=True):
    """
    Construit vocabulaire avec TF-IDF optimisé
    
    Args:
        texts: textes d'entraînement
        min_freq: fréquence minimale
        min_tfidf: seuil TF-IDF (si None, auto)
        max_vocab: taille max
        auto_threshold: si True, choisit automatiquement le seuil optimal
    """
    print("\n" + "="*70)
    print("CONSTRUCTION VOCABULAIRE TF-IDF")
    print("="*70)
    
    # Compter fréquences
    word_counts = Counter()
    for text in texts:
        word_counts.update(tokenizer(text))
    
    print(f"Mots uniques totaux: {len(word_counts)}")
    
    # Filtrer par fréquence
    filtered = {w: c for w, c in word_counts.items() if c >= min_freq}
    print(f"Après min_freq={min_freq}: {len(filtered)} mots")
    
    # Calculer TF-IDF
    print("\nCalcul TF-IDF...")
    tfidf_scores = compute_tfidf_scores(texts)
    
    # Analyse
    thresholds = analyze_tfidf_distribution(tfidf_scores, word_counts)
    
    # Choisir seuil automatique si demandé
    if auto_threshold:
        # Stratégie : percentile 20% (bon compromis)
        min_tfidf = thresholds['p20']
        print(f"\n🎯 Seuil AUTO choisi: {min_tfidf:.4f} (percentile 20%)")
    elif min_tfidf is None:
        min_tfidf = thresholds['p10']  # Conservative par défaut
        print(f"\n🎯 Seuil par défaut: {min_tfidf:.4f} (percentile 10%)")
    else:
        print(f"\n🎯 Seuil manuel: {min_tfidf:.4f}")
    
    # Filtrer par TF-IDF
    filtered_tfidf = {
        word: count for word, count in filtered.items()
        if tfidf_scores.get(word, 0) >= min_tfidf
    }
    
    print(f"\n📉 RÉSULTAT FILTRAGE:")
    print(f"  Avant TF-IDF:  {len(filtered)} mots")
    print(f"  Après TF-IDF:  {len(filtered_tfidf)} mots")
    print(f"  Éliminés:      {len(filtered) - len(filtered_tfidf)} mots ({(len(filtered)-len(filtered_tfidf))/len(filtered)*100:.1f}%)")
    
    # Limiter à max_vocab
    most_common = sorted(filtered_tfidf.items(), key=lambda x: x[1], reverse=True)
    most_common = most_common[:max_vocab-2]
    
    # Créer vocabulaire
    word2idx = {"<PAD>": 0, "<UNK>": 1}
    for idx, (word, _) in enumerate(most_common, start=2):
        word2idx[word] = idx
    
    vocab = Vocabulary(word2idx)
    print(f"\n✅ Vocabulaire final: {len(vocab)} mots")
    
    return vocab, tfidf_scores


def compare_vocabularies(vocab_baseline, vocab_tfidf, tfidf_scores, word_counts):
    """Compare baseline vs TF-IDF en détail"""
    baseline_words = set(vocab_baseline.word2idx.keys()) - {'<PAD>', '<UNK>'}
    tfidf_words = set(vocab_tfidf.word2idx.keys()) - {'<PAD>', '<UNK>'}
    
    common = baseline_words & tfidf_words
    only_baseline = baseline_words - tfidf_words
    only_tfidf = tfidf_words - baseline_words
    
    print("\n" + "="*70)
    print("COMPARAISON VOCABULAIRES")
    print("="*70)
    print(f"Baseline (freq):  {len(baseline_words)} mots")
    print(f"TF-IDF (optimisé): {len(tfidf_words)} mots")
    print(f"Communs:          {len(common)} ({len(common)/len(baseline_words)*100:.1f}%)")
    print(f"Exclus TF-IDF:    {len(only_baseline)}")
    print(f"Nouveaux TF-IDF:  {len(only_tfidf)}")
    
    if only_baseline:
        print(f"\n❌ MOTS EXCLUS par TF-IDF (top 15 + fréquents):")
        excluded = [(w, tfidf_scores.get(w, 0), word_counts.get(w, 0)) 
                   for w in only_baseline]
        excluded.sort(key=lambda x: x[2], reverse=True)  # Trier par fréquence
        
        for word, score, freq in excluded[:15]:
            print(f"  {word:20s}: score={score:.4f}  freq={freq:4d}")
        
        print(f"\n💡 Ces mots sont TROP COMMUNS (haute fréq, faible info)")
    
    if only_tfidf:
        print(f"\n✅ MOTS AJOUTÉS par TF-IDF (top 10):")
        added = [(w, tfidf_scores.get(w, 0), word_counts.get(w, 0)) 
                for w in only_tfidf]
        added.sort(key=lambda x: x[1], reverse=True)  # Trier par score
        
        for word, score, freq in added[:10]:
            print(f"  {word:20s}: score={score:.4f}  freq={freq:4d}")
        
        print(f"\n💡 Ces mots ont HAUTE SPÉCIFICITÉ (discriminants)")


def get_emotion_words_scores(tfidf_scores):
    """Analyse les scores des mots émotionnels importants"""
    emotion_words = {
        'joy': ['happy', 'joy', 'excited', 'cheerful', 'delighted', 'pleased'],
        'sadness': ['sad', 'depressed', 'unhappy', 'miserable', 'sorrowful'],
        'anger': ['angry', 'mad', 'furious', 'irritated', 'annoyed'],
        'fear': ['afraid', 'scared', 'frightened', 'anxious', 'worried'],
        'love': ['love', 'adore', 'cherish', 'affection'],
        'surprise': ['surprised', 'amazed', 'shocked', 'astonished']
    }
    
    print("\n" + "="*70)
    print("SCORES TF-IDF DES MOTS ÉMOTIONNELS")
    print("="*70)
    
    for emotion, words in emotion_words.items():
        print(f"\n{emotion.upper()}:")
        for word in words:
            score = tfidf_scores.get(word, 0)
            status = "✅" if score > 0.23 else "❌"
            print(f"  {status} {word:20s}: {score:.4f}")