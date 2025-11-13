"""
Exercício 3: Análise de Sentimentos com MapReduce
Arquivo: ex3_sentiment_analysis.py
"""

from typing import List, Tuple, Dict
from collections import defaultdict
import re

# Dicionário de palavras positivas e negativas (simplificado)
POSITIVE_WORDS = {
    'excelente', 'ótimo', 'bom', 'maravilhoso', 'perfeito', 'adorei',
    'incrível', 'fantástico', 'recomendo', 'qualidade', 'satisfeito',
    'feliz', 'melhor', 'super', 'top', 'amei'
}

NEGATIVE_WORDS = {
    'ruim', 'péssimo', 'horrível', 'terrível', 'decepcionante', 'odiei',
    'defeito', 'problema', 'insatisfeito', 'pior', 'lixo', 'péssima',
    'nunca', 'não recomendo', 'arrependido', 'fraude'
}


class Review:
    """Classe para representar um review de produto"""

    def __init__(self, product_id: str, rating: int, text: str):
        self.product_id = product_id
        self.rating = rating  # 1 a 5 estrelas
        self.text = text.lower()

    def __repr__(self):
        return f"Review(product={self.product_id}, rating={self.rating})"


def _tokenize(text: str) -> List[str]:
    """Remove pontuação simples e quebra em palavras."""
    cleaned = re.sub(r"[^\w\s]", " ", text.lower())
    return cleaned.split()


def calculate_sentiment_score(text: str) -> float:
    """
    Calcula score de sentimento baseado em palavras-chave

    Args:
        text: Texto do review

    Returns:
        Score: positivo (> 0), negativo (< 0), neutro (0)

    Regra:
    1. Conta palavras positivas no texto
    2. Conta palavras negativas no texto
    3. Retorna: (positivas - negativas) / total_palavras
    """
    words = _tokenize(text)

    if not words:
        return 0.0

    positive_count = sum(1 for w in words if w in POSITIVE_WORDS)
    negative_count = 0

    # Conta negativas simples (palavra única)
    negative_count += sum(1 for w in words if w in NEGATIVE_WORDS)

    # Trata expressão composta "não recomendo" de forma especial
    if "não recomendo" in text.lower():
        negative_count += 1

    score = (positive_count - negative_count) / len(words)
    return score


def classify_sentiment(score: float) -> str:
    """
    Classifica sentimento baseado no score

    Args:
        score: Score calculado

    Returns:
        'positivo', 'negativo' ou 'neutro'

    Regras:
        score > 0.1  -> positivo
        score < -0.1 -> negativo
        caso contrário -> neutro
    """
    if score > 0.1:
        return "positivo"
    if score < -0.1:
        return "negativo"
    return "neutro"


# ==================== TAREFA 1: CLASSIFICAÇÃO DE SENTIMENTOS ====================

def map_sentiment(review: Review) -> Tuple[str, int]:
    """
    MAP: Classifica sentimento de cada review

    Returns:
        Tupla (sentimento, 1)
    """
    score = calculate_sentiment_score(review.text)
    sentiment = classify_sentiment(score)
    return sentiment, 1


def analyze_by_sentiment(reviews: List[Review]) -> Dict[str, int]:
    """
    Conta reviews por categoria de sentimento usando uma
    mini-operação de MapReduce.
    """
    counts: Dict[str, int] = defaultdict(int)

    # MAP + SHUFFLE + REDUCE simples
    for review in reviews:
        sentiment, _ = map_sentiment(review)
        counts[sentiment] += 1

    return dict(counts)


# ==================== TAREFA 2: ANÁLISE POR PRODUTO ====================

def map_product_sentiment(review: Review) -> Tuple[str, Tuple[str, int]]:
    """
    MAP: Mapeia produto -> (sentimento, 1)

    Returns:
        Tupla (product_id, (sentimento, 1))
    """
    score = calculate_sentiment_score(review.text)
    sentiment = classify_sentiment(score)
    return review.product_id, (sentiment, 1)


def reduce_product_sentiment(product_id: str,
                             sentiments: List[Tuple[str, int]]) -> Dict:
    """
    REDUCE: Agrega sentimentos por produto

    Returns:
        Dicionário com estatísticas do produto:
        {
            'product_id': str,
            'total_reviews': int,
            'positivo': int,
            'negativo': int,
            'neutro': int,
            'pct_positivo': float,
            'pct_negativo': float,
            'pct_neutro': float
        }
    """
    counts = defaultdict(int)
    total = 0

    for sent, value in sentiments:
        counts[sent] += value
        total += value

    total = total or 1  # evita divisão por zero

    stats = {
        "product_id": product_id,
        "total_reviews": total,
        "positivo": counts.get("positivo", 0),
        "negativo": counts.get("negativo", 0),
        "neutro": counts.get("neutro", 0),
    }

    stats["pct_positivo"] = stats["positivo"] * 100.0 / total
    stats["pct_negativo"] = stats["negativo"] * 100.0 / total
    stats["pct_neutro"] = stats["neutro"] * 100.0 / total

    return stats


# ==================== TAREFA 3: PALAVRAS MAIS COMUNS POR SENTIMENTO ====================

def map_words_by_sentiment(review: Review) -> List[Tuple[Tuple[str, str], int]]:
    """
    MAP: Extrai palavras agrupadas por sentimento

    Returns:
        Lista de tuplas ((sentimento, palavra), 1)

    Exemplo: Se review é positivo e contém "ótimo produto"
    Retorna: [(('positivo', 'ótimo'), 1), (('positivo', 'produto'), 1)]
    """
    score = calculate_sentiment_score(review.text)
    sentiment = classify_sentiment(score)
    words = _tokenize(review.text)

    pairs: List[Tuple[Tuple[str, str], int]] = []
    for w in words:
        if len(w) <= 2:
            # ignora palavras muito curtas como "de", "em", etc.
            continue
        pairs.append(((sentiment, w), 1))

    return pairs


# ==================== TAREFA 4: RATING vs SENTIMENTO ====================

def compare_rating_sentiment(review: Review) -> Tuple[str, Dict]:
    """
    Compara rating numérico com sentimento do texto

    Returns:
        ('match' ou 'mismatch', detalhes)

    Regras:
        - Se rating >= 4 e sentimento positivo: match
        - Se rating <= 2 e sentimento negativo: match
        - Caso contrário: mismatch
    """
    score = calculate_sentiment_score(review.text)
    sentiment = classify_sentiment(score)

    if (review.rating >= 4 and sentiment == "positivo") or \
       (review.rating <= 2 and sentiment == "negativo"):
        label = "match"
    else:
        label = "mismatch"

    details = {
        "product_id": review.product_id,
        "rating": review.rating,
        "sentiment": sentiment,
        "score": score,
        "text": review.text
    }
    return label, details


# ==================== FUNÇÕES AUXILIARES DE "MAPREDUCE" ====================

def group_by_key(pairs: List[Tuple]) -> Dict:
    """Agrupa lista de (chave, valor) em dict chave -> [valores]."""
    grouped = defaultdict(list)
    for key, value in pairs:
        grouped[key].append(value)
    return grouped


# ==================== TESTE ====================
if __name__ == "__main__":
    # Dataset de reviews simulados
    reviews = [
        Review("PROD001", 5,
               "Produto excelente! Qualidade maravilhosa, super recomendo!"),
        Review("PROD001", 5, "Adorei! Melhor compra que já fiz. Perfeito!"),
        Review("PROD001", 4, "Muito bom, atendeu minhas expectativas"),
        Review("PROD002", 1, "Péssimo produto, qualidade horrível. Não recomendo!"),
        Review("PROD002", 2, "Decepcionante. Muitos defeitos e problemas."),
        Review("PROD002", 5, "Apesar dos reviews ruins, achei ótimo!"),
        Review("PROD003", 3, "Produto normal, nada de especial"),
        Review("PROD003", 3, "Nem bom nem ruim, mediano"),
        Review("PROD004", 5, "Incrível! Fantástico! Top demais!"),
        Review("PROD004", 1, "Pior compra da minha vida. Horrível!")
    ]

    print("=" * 80)
    print("EXERCÍCIO 3: ANÁLISE DE SENTIMENTOS EM REVIEWS")
    print("=" * 80)

    # Análise 1: Distribuição de sentimentos
    print("\n😊 DISTRIBUIÇÃO GERAL DE SENTIMENTOS:")
    print("-" * 80)
    sentiment_dist = analyze_by_sentiment(reviews)
    total = sum(sentiment_dist.values()) or 1
    for sentiment, count in sorted(sentiment_dist.items()):
        pct = (count / total) * 100
        bar = "█" * int(pct / 5)
        print(f"{sentiment.capitalize():15s} : {count:2d} ({pct:5.1f}%) {bar}")

    # Análise 2: Sentimentos por produto
    print("\n📦 ANÁLISE POR PRODUTO:")
    print("-" * 80)
    mapped_prod = [map_product_sentiment(r) for r in reviews]
    grouped_prod = group_by_key(mapped_prod)

    for product_id, sent_list in sorted(grouped_prod.items()):
        stats = reduce_product_sentiment(product_id, sent_list)
        print(
            f"{product_id} | total={stats['total_reviews']:2d} | "
            f"+{stats['positivo']:2d} ({stats['pct_positivo']:5.1f}%)  "
            f"-{stats['negativo']:2d} ({stats['pct_negativo']:5.1f}%)  "
            f"0{stats['neutro']:2d} ({stats['pct_neutro']:5.1f}%)"
        )

    # Análise 3: Palavras mais comuns por sentimento
    print("\n📝 TOP PALAVRAS POR SENTIMENTO:")
    print("-" * 80)
    word_pairs: List[Tuple[Tuple[str, str], int]] = []
    for r in reviews:
        word_pairs.extend(map_words_by_sentiment(r))

    grouped_words = defaultdict(int)
    for (sentiment, word), value in word_pairs:
        grouped_words[(sentiment, word)] += value

    # separa por sentimento
    words_by_sentiment: Dict[str, List[Tuple[str, int]]] = defaultdict(list)
    for (sentiment, word), count in grouped_words.items():
        words_by_sentiment[sentiment].append((word, count))

    for sentiment in sorted(words_by_sentiment.keys()):
        print(f"\nSentimento: {sentiment}")
        print("-" * 40)
        top_words = sorted(
            words_by_sentiment[sentiment],
            key=lambda x: x[1],
            reverse=True
        )[:5]
        for word, count in top_words:
            print(f"{word:15s}: {count:2d}")

    # Análise 4: Concordância rating vs sentimento
    print("\n🔍 ANÁLISE DE CONCORDÂNCIA (Rating vs Sentimento):")
    print("-" * 80)
    match_count = 0
    mismatch_count = 0

    for r in reviews:
        label, details = compare_rating_sentiment(r)
        if label == "match":
            match_count += 1
        else:
            mismatch_count += 1
        print(
            f"{label.upper():8s} | produto={details['product_id']} "
            f"| rating={details['rating']} | sentimento={details['sentiment']}"
        )

    total_reviews = len(reviews) or 1
    print("\nResumo:")
    print(
        f"Matches   : {match_count} ({match_count * 100.0 / total_reviews:5.1f}%)")
    print(
        f"Mismatches: {mismatch_count} ({mismatch_count * 100.0 / total_reviews:5.1f}%)")
