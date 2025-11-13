"""
Exercício 2: Análise de Logs de Servidor
Arquivo: ex2_log_analysis.py
"""

from typing import List, Tuple, Dict
from collections import defaultdict
from datetime import datetime
import re

# Formato de log Apache: IP - - [timestamp] "METHOD URL PROTOCOL" STATUS SIZE
# Exemplo:
# 192.168.1.100 - - [01/Jan/2025:08:30:45 +0000] "GET /index.html HTTP/1.1" 200 1234
LOG_PATTERN = r'(\S+) - - \[(.*?)\] "(\S+) (\S+) (\S+)" (\d+) (\d+)'


def parse_log_line(log_line: str) -> Dict:
    """
    Parse uma linha de log Apache

    Args:
        log_line: String com linha de log

    Returns:
        Dicionário com campos parseados

    Exemplo:
        >>> parse_log_line('192.168.1.1 - - [01/Jan/2025:10:30:45 +0000] "GET /index.html HTTP/1.1" 200 1234')
        {
            'ip': '192.168.1.1',
            'timestamp': '01/Jan/2025:10:30:45 +0000',
            'method': 'GET',
            'url': '/index.html',
            'protocol': 'HTTP/1.1',
            'status': '200',
            'size': '1234'
        }
    """
    match = re.match(LOG_PATTERN, log_line)
    if not match:
        raise ValueError(f"Linha de log inválida: {log_line}")

    return {
        "ip": match.group(1),
        "timestamp": match.group(2),  # ex: "01/Jan/2025:08:30:45 +0000"
        "method": match.group(3),
        "url": match.group(4),
        "protocol": match.group(5),
        "status": match.group(6),
        "size": match.group(7),
    }


# ==================== TAREFA 1: URLs MAIS ACESSADAS ====================

def map_urls(log_line: str) -> Tuple[str, int]:
    """
    MAP: Extrai URL de cada linha de log

    Returns:
        Tupla (url, 1)
    """
    info = parse_log_line(log_line)
    return info["url"], 1


def reduce_urls(url: str, counts: List[int]) -> Tuple[str, int]:
    """
    REDUCE: Soma contagens de cada URL

    Returns:
        Tupla (url, total_acessos)
    """
    return url, sum(counts)


# ==================== TAREFA 2: ANÁLISE DE STATUS HTTP ====================

def map_status(log_line: str) -> Tuple[str, int]:
    """
    MAP: Extrai código de status HTTP

    Returns:
        Tupla (status, 1)
    """
    info = parse_log_line(log_line)
    return info["status"], 1


# ==================== TAREFA 3: IPs COM MAIS REQUISIÇÕES ====================

def map_ips(log_line: str) -> Tuple[str, int]:
    """
    MAP: Extrai IP de origem

    Returns:
        Tupla (ip, 1)
    """
    info = parse_log_line(log_line)
    return info["ip"], 1


# ==================== TAREFA 4: DISTRIBUIÇÃO POR HORA ====================

def map_hour(log_line: str) -> Tuple[int, int]:
    """
    MAP: Extrai hora do timestamp

    Returns:
        Tupla (hora, 1)

    Exemplo:
        timestamp "01/Jan/2025:14:30:45 +0000" -> hora 14
    """
    info = parse_log_line(log_line)
    # timestamp vem no formato "01/Jan/2025:14:30:45 +0000"
    # removemos o fuso ("+0000") para parsear
    ts_full = info["timestamp"]
    ts_main = ts_full.split()[0]  # "01/Jan/2025:14:30:45"

    dt = datetime.strptime(ts_main, "%d/%b/%Y:%H:%M:%S")
    return dt.hour, 1


# ==================== FRAMEWORK MAPREDUCE GENÉRICO ====================

def mapreduce_generic(data: List[str],
                      map_func,
                      reduce_func=None) -> List[Tuple]:
    """
    Framework MapReduce genérico que pode ser reutilizado

    Args:
        data: Lista de entradas
        map_func: Função de mapeamento
        reduce_func: Função de redução (opcional)

    Returns:
        Lista de resultados ordenados
    """
    # Fase MAP
    mapped = [map_func(item) for item in data]

    # Fase SHUFFLE
    shuffled = defaultdict(list)
    for key, value in mapped:
        shuffled[key].append(value)

    # Fase REDUCE (se fornecida)
    if reduce_func:
        results = [reduce_func(key, values)
                   for key, values in shuffled.items()]
    else:
        results = [(key, sum(values)) for key, values in shuffled.items()]

    # Ordena por valor (decrescente)
    return sorted(results, key=lambda x: x[1], reverse=True)


# ==================== TESTE ====================
if __name__ == "__main__":
    # Dataset de logs simulados
    logs = [
        '192.168.1.100 - - [01/Jan/2025:08:30:45 +0000] "GET /index.html HTTP/1.1" 200 1234',
        '192.168.1.101 - - [01/Jan/2025:08:31:12 +0000] "GET /about.html HTTP/1.1" 200 2345',
        '192.168.1.100 - - [01/Jan/2025:08:32:33 +0000] "GET /index.html HTTP/1.1" 200 1234',
        '192.168.1.102 - - [01/Jan/2025:09:15:21 +0000] "POST /api/data HTTP/1.1" 201 567',
        '192.168.1.100 - - [01/Jan/2025:09:20:45 +0000] "GET /contact.html HTTP/1.1" 404 0',
        '192.168.1.103 - - [01/Jan/2025:10:05:33 +0000] "GET /index.html HTTP/1.1" 200 1234',
        '192.168.1.101 - - [01/Jan/2025:10:30:12 +0000] "GET /api/users HTTP/1.1" 500 0',
        '192.168.1.104 - - [01/Jan/2025:14:45:21 +0000] "GET /index.html HTTP/1.1" 200 1234',
        '192.168.1.100 - - [01/Jan/2025:14:50:33 +0000] "GET /products.html HTTP/1.1" 200 3456',
        '192.168.1.105 - - [01/Jan/2025:15:20:45 +0000] "GET /index.html HTTP/1.1" 200 1234',
    ]

    print("=" * 80)
    print("EXERCÍCIO 2: ANÁLISE DE LOGS DE SERVIDOR WEB")
    print("=" * 80)

    # Análise 1: URLs mais acessadas
    print("\n📊 TOP 5 URLs MAIS ACESSADAS:")
    print("-" * 80)
    url_results = mapreduce_generic(logs, map_urls)
    for i, (url, count) in enumerate(url_results[:5], 1):
        print(f"{i}. {url:30s} : {count:3d} acessos")

    # Análise 2: Distribuição de status HTTP
    print("\n📊 DISTRIBUIÇÃO DE CÓDIGOS HTTP:")
    print("-" * 80)
    status_results = mapreduce_generic(logs, map_status)
    for status, count in status_results:
        status_desc = {
            "200": "OK",
            "201": "Created",
            "404": "Not Found",
            "500": "Internal Server Error",
        }.get(status, "Unknown")
        print(f"HTTP {status} ({status_desc:20s}) : {count:3d} requisições")

    # Análise 3: IPs com mais requisições
    print("\n📊 TOP 5 IPs COM MAIS REQUISIÇÕES:")
    print("-" * 80)
    ip_results = mapreduce_generic(logs, map_ips)
    for i, (ip, count) in enumerate(ip_results[:5], 1):
        print(f"{i}. {ip:20s} : {count:3d} requisições")

    # Análise 4: Distribuição por hora
    print("\n📊 DISTRIBUIÇÃO DE ACESSOS POR HORA:")
    print("-" * 80)
    hour_results = mapreduce_generic(logs, map_hour)
    for hour, count in sorted(hour_results, key=lambda x: x[0]):
        bar = "█" * count
        print(f"{hour:02d}:00 | {bar} ({count})")
