"""
Exercício 1: WordCount com MapReduce
Arquivo: ex1_wordcount.py
"""

from typing import List, Tuple, Dict
from collections import defaultdict
import re


def map_function(document: str) -> List[Tuple[str, int]]:
    """
    Fase MAP: Transforma cada documento em pares (palavra, 1)

    Args:
        document: String contendo o texto do documento

    Returns:
        Lista de tuplas (palavra, 1)

    Exemplo:
        >>> map_function("Big Data is Big")
        [('big', 1), ('data', 1), ('is', 1), ('big', 1)]
    """
    # 1. Remove pontuação (mantendo letras, números e espaços)
    # 2. Converte para minúsculas
    cleaned = re.sub(r"[^\w\s]", " ", document.lower())

    # 3. Divide em palavras
    words = cleaned.split()

    # 4. Retorna lista de pares (palavra, 1)
    return [(word, 1) for word in words]


def shuffle_and_sort(mapped_values: List[Tuple[str, int]]) -> Dict[str, List[int]]:
    """
    Fase SHUFFLE: Agrupa todos os valores pela chave

    Args:
        mapped_values: Lista de pares (chave, valor)

    Returns:
        Dicionário onde cada chave mapeia para lista de valores

    Exemplo:
        >>> shuffle_and_sort([('big', 1), ('data', 1), ('big', 1)])
        {'big': [1, 1], 'data': [1]}
    """
    groups: Dict[str, List[int]] = defaultdict(list)

    for key, value in mapped_values:
        groups[key].append(value)

    return dict(groups)


def reduce_function(key: str, values: List[int]) -> Tuple[str, int]:
    """
    Fase REDUCE: Agrega valores para cada chave

    Args:
        key: A palavra
        values: Lista de contagens

    Returns:
        Tupla (palavra, contagem_total)

    Exemplo:
        >>> reduce_function('big', [1, 1, 1])
        ('big', 3)
    """
    total_count = sum(values)
    return key, total_count


def mapreduce(documents: List[str]) -> List[Tuple[str, int]]:
    """
    Orquestra o processo MapReduce completo

    Args:
        documents: Lista de strings (documentos)

    Returns:
        Lista de tuplas (palavra, contagem) ordenada por frequência (decrescente)
    """
    # 1. Fase MAP: aplica map_function em cada documento
    mapped_all: List[Tuple[str, int]] = []
    for doc in documents:
        mapped_all.extend(map_function(doc))

    # 2. Fase SHUFFLE: agrupa por palavra
    grouped = shuffle_and_sort(mapped_all)

    # 3. Fase REDUCE: agrega contagens por palavra
    reduced: List[Tuple[str, int]] = [
        reduce_function(word, counts) for word, counts in grouped.items()
    ]

    # 4. Ordena por frequência (decrescente) e, em caso de empate, por ordem alfabética
    reduced_sorted = sorted(reduced, key=lambda x: (-x[1], x[0]))

    return reduced_sorted


# ==================== TESTE ====================
if __name__ == "__main__":
    # Dataset de teste
    documents = [
        "Big Data is the future of technology",
        "Data Science uses Big Data analytics",
        "The future is Data driven and Big",
        "Big Data Analytics is important for business",
        "Machine Learning needs Big Data"
    ]

    print("=" * 60)
    print("EXERCÍCIO 1: WORDCOUNT COM MAPREDUCE")
    print("=" * 60)

    results = mapreduce(documents)

    print(f"\nTotal de palavras únicas: {len(results)}")
    print(f"\nTop 15 palavras mais frequentes:")
    print("-" * 60)

    for i, (word, count) in enumerate(results[:15], 1):
        print(f"{i:2d}. {word:20s}: {count:3d}")

    # (Opcional) salvar resultados em arquivo texto
    with open("results.txt", "w", encoding="utf-8") as f:
        f.write("palavra,contagem\n")
        for word, count in results:
            f.write(f"{word},{count}\n")
