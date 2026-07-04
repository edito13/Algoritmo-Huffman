"""
huffman.py

Implementação completa e documentada do algoritmo de compressão de
Huffman, incluindo:

    1. Cálculo da tabela de frequências de caracteres;
    2. Construção da árvore binária de Huffman recorrendo a uma
       fila de prioridade (min-heap);
    3. Geração dos códigos binários de comprimento variável;
    4. Compressão de um ficheiro de texto para um ficheiro binário
       (.huff), com serialização da árvore para permitir a
       descompressão sem necessidade de retransmitir a tabela de
       frequências em separado;
    5. Descompressão do ficheiro binário, reconstruindo o texto
       original a partir da árvore serializada;
    6. Cálculo de métricas: tamanho original, tamanho comprimido,
       percentagem de compressão e entropia de Shannon.

Autor: Edito (Edito Tchokoso)
Disciplina: Estruturas de Dados
Tema: Sistema de Compressão de Dados Baseado no Algoritmo de Huffman

Notas de complexidade (n = nº de caracteres distintos do alfabeto,
m = tamanho do texto em caracteres):

    Construção da árvore .......... O(n log n)
    Geração dos códigos ........... O(n)
    Compressão ..................... O(m)
    Descompressão .................. O(m)
"""

from __future__ import annotations

import heapq
import json
import math
import struct
from dataclasses import dataclass, field
from typing import Dict, Optional, Tuple


# --------------------------------------------------------------------------- #
# 1. Estrutura de dados: Nó da árvore binária de Huffman
# --------------------------------------------------------------------------- #

@dataclass(order=False)
class HuffmanNode:
    """
    Representa um nó da árvore binária de Huffman.

    Um nó é:
      - uma FOLHA, quando possui um caractere associado (char is not None)
        e não tem filhos; ou
      - um nó INTERNO, criado durante a construção da árvore, que agrega
        a frequência de dois sub-nós (esquerdo e direito) e não tem
        caractere próprio.

    Atributos
    ---------
    freq : int
        Frequência (peso) acumulada do nó. Para folhas, é o número de
        ocorrências do caractere no texto. Para nós internos, é a soma
        das frequências dos dois filhos.
    char : Optional[str]
        Caractere associado a este nó, se for uma folha. None se for nó
        interno.
    left, right : Optional[HuffmanNode]
        Sub-árvores esquerda e direita (None em folhas).
    order : int
        Contador de inserção, usado apenas para desempate estável na
        fila de prioridade (garante que a árvore gerada é determinística
        mesmo quando duas frequências são iguais).
    """
    freq: int
    char: Optional[str] = None
    left: Optional["HuffmanNode"] = None
    right: Optional["HuffmanNode"] = None
    order: int = 0

    def is_leaf(self) -> bool:
        """Um nó é folha quando ele não possui filhos."""
        return self.left is None and self.right is None

    # A fila de prioridade (heapq) usa comparações '<' entre os elementos
    # inseridos. Definimos __lt__ explicitamente para que o heap compare
    # primeiro pela frequência e, em caso de empate, pela ordem de
    # inserção (desempate estável e determinístico).
    def __lt__(self, other: "HuffmanNode") -> bool:
        if self.freq != other.freq:
            return self.freq < other.freq
        return self.order < other.order


# --------------------------------------------------------------------------- #
# 2. Tabela de frequências
# --------------------------------------------------------------------------- #

def build_frequency_table(text: str) -> Dict[str, int]:
    """
    Constrói a tabela de frequências de caracteres de um texto.

    Percorre o texto uma única vez, contando quantas vezes cada
    caractere (incluindo espaços, pontuação e quebras de linha) ocorre.

    Complexidade: O(m), onde m é o tamanho do texto.

    Parâmetros
    ----------
    text : str
        Texto de entrada (conteúdo do ficheiro a comprimir).

    Retorna
    -------
    Dict[str, int]
        Dicionário {caractere: número_de_ocorrências}.
    """
    freq: Dict[str, int] = {}
    for ch in text:
        freq[ch] = freq.get(ch, 0) + 1
    return freq


# --------------------------------------------------------------------------- #
# 3. Construção da árvore de Huffman (Min-Heap / Fila de Prioridade)
# --------------------------------------------------------------------------- #

def build_huffman_tree(freq_table: Dict[str, int]) -> Optional[HuffmanNode]:
    """
    Constrói a árvore binária de Huffman a partir da tabela de
    frequências, utilizando uma fila de prioridade (min-heap).

    Algoritmo (abordagem "bottom-up", guloso):
      1. Cria-se uma folha para cada caractere e insere-se na min-heap,
         ordenada pela frequência (menor frequência = maior prioridade
         de remoção).
      2. Enquanto existir mais de um nó na heap:
           a. Removem-se os dois nós de menor frequência (extract-min,
              duas vezes);
           b. Cria-se um novo nó interno cujo filho esquerdo é o
              primeiro nó removido, o filho direito é o segundo, e cuja
              frequência é a soma das frequências dos dois;
           c. Insere-se o novo nó interno de volta na heap.
      3. Quando resta apenas um nó na heap, esse nó é a raiz da árvore
         de Huffman completa.

    Cada operação de inserção/remoção numa min-heap custa O(log n).
    Como se realizam O(n) dessas operações (n-1 fusões, cada uma com
    2 remoções e 1 inserção), a complexidade total da construção é
    O(n log n), em que n é o número de caracteres distintos (símbolos).

    Parâmetros
    ----------
    freq_table : Dict[str, int]
        Tabela de frequências produzida por build_frequency_table().

    Retorna
    -------
    Optional[HuffmanNode]
        A raiz da árvore de Huffman, ou None se o texto for vazio.
    """
    if not freq_table:
        return None

    counter = 0  # usado para desempate estável (order)
    heap = []
    for ch, f in freq_table.items():
        heapq.heappush(heap, HuffmanNode(freq=f, char=ch, order=counter))
        counter += 1

    # Caso especial: alfabeto com um único símbolo distinto.
    # Devolve-se a própria folha como raiz; generate_codes() atribui-lhe
    # o código "0" (1 bit) por convenção, e decompress_bytes() trata
    # explicitamente o caso de uma raiz que é folha.
    if len(heap) == 1:
        return heapq.heappop(heap)

    while len(heap) > 1:
        left = heapq.heappop(heap)
        right = heapq.heappop(heap)
        merged = HuffmanNode(
            freq=left.freq + right.freq,
            left=left,
            right=right,
            order=counter,
        )
        counter += 1
        heapq.heappush(heap, merged)

    return heap[0]


# --------------------------------------------------------------------------- #
# 4. Geração dos códigos binários
# --------------------------------------------------------------------------- #

def generate_codes(root: Optional[HuffmanNode]) -> Dict[str, str]:
    """
    Gera a tabela de códigos binários de comprimento variável,
    percorrendo a árvore de Huffman em profundidade (DFS).

    Regra: ao descer para o filho esquerdo acrescenta-se o bit '0' ao
    código; ao descer para o filho direito acrescenta-se o bit '1'.
    Quando se atinge uma folha, o código acumulado é o código de
    Huffman do caractere armazenado nessa folha.

    Caracteres mais frequentes ficam, em geral, mais próximos da raiz
    e recebem códigos mais curtos; caracteres raros ficam em folhas
    mais profundas e recebem códigos mais longos — esta é a
    propriedade central que garante a compressão.

    Complexidade: O(n), onde n é o número de símbolos distintos (a
    árvore tem exactamente 2n-1 nós, logo a DFS visita um número de
    nós proporcional a n).

    Parâmetros
    ----------
    root : Optional[HuffmanNode]
        Raiz da árvore de Huffman.

    Retorna
    -------
    Dict[str, str]
        Dicionário {caractere: código_binário_em_string}.
    """
    codes: Dict[str, str] = {}
    if root is None:
        return codes

    def dfs(node: HuffmanNode, path: str) -> None:
        if node.is_leaf():
            # Garante pelo menos 1 bit mesmo no caso de alfabeto único.
            codes[node.char] = path if path else "0"
            return
        if node.left is not None:
            dfs(node.left, path + "0")
        if node.right is not None:
            dfs(node.right, path + "1")

    dfs(root, "")
    return codes


# --------------------------------------------------------------------------- #
# 5. Entropia de Shannon
# --------------------------------------------------------------------------- #

def shannon_entropy(freq_table: Dict[str, int]) -> float:
    """
    Calcula a entropia de Shannon (em bits/símbolo) do texto, a partir
    da tabela de frequências:

        H(X) = - sum( p_i * log2(p_i) )   para cada símbolo i

    onde p_i é a probabilidade (frequência relativa) de ocorrência do
    símbolo i no texto.

    A entropia representa o número médio mínimo teórico de bits por
    símbolo necessário para codificar a fonte (limite inferior de
    Shannon). O algoritmo de Huffman aproxima-se deste limite, mas
    como atribui códigos com um número inteiro de bits, normalmente
    fica ligeiramente acima da entropia (excepto quando todas as
    probabilidades são potências exactas de 1/2).

    Retorna
    -------
    float
        Entropia em bits por símbolo.
    """
    total = sum(freq_table.values())
    if total == 0:
        return 0.0
    entropy = 0.0
    for f in freq_table.values():
        p = f / total
        entropy -= p * math.log2(p)
    return entropy


def average_code_length(freq_table: Dict[str, int], codes: Dict[str, str]) -> float:
    """
    Calcula o comprimento médio (em bits) dos códigos de Huffman
    efectivamente gerados, ponderado pela frequência de cada símbolo:

        L_médio = sum( p_i * len(code_i) )

    Permite comparar o desempenho real de Huffman com o limite teórico
    dado pela entropia de Shannon (L_médio >= H(X), com igualdade
    apenas em casos especiais).
    """
    total = sum(freq_table.values())
    if total == 0:
        return 0.0
    avg = 0.0
    for ch, f in freq_table.items():
        p = f / total
        avg += p * len(codes[ch])
    return avg


# --------------------------------------------------------------------------- #
# 6. Serialização da árvore (necessária para a descompressão)
# --------------------------------------------------------------------------- #
#
# Para que o ficheiro comprimido possa ser descomprimido de forma
# autónoma (sem reenviar a tabela de frequências), a própria árvore de
# Huffman é serializada e gravada no cabeçalho do ficheiro .huff,
# usando um pré-order traversal:
#
#   - Nó folha:    bit '1' seguido do caractere em 16 bits (UTF-16-ish,
#                  na prática usamos o código de ponto Unicode em 21
#                  bits para cobrir todo o intervalo Unicode válido).
#   - Nó interno:  bit '0', seguido da serialização da sub-árvore
#                  esquerda e, depois, da sub-árvore direita.
#
# Esta abordagem permite reconstruir exactamente a mesma árvore no
# processo de descompressão, sem qualquer ambiguidade.

CHAR_BITS = 21  # suficiente para representar qualquer code point Unicode


class BitWriter:
    """Utilitário para escrever bits individuais, agrupando-os em bytes."""

    def __init__(self) -> None:
        self._bits = []  # lista de '0'/'1' (mantida em memória; depois empacotada)

    def write_bit(self, bit: int) -> None:
        self._bits.append("1" if bit else "0")

    def write_bits_from_string(self, bitstring: str) -> None:
        self._bits.append(bitstring)

    def to_bytes(self) -> Tuple[bytes, int]:
        """
        Converte os bits acumulados numa sequência de bytes.

        Retorna
        -------
        Tuple[bytes, int]
            (bytes resultantes, número de bits "úteis" no último byte,
             necessário porque o número total de bits pode não ser
             múltiplo de 8).
        """
        bitstring = "".join(self._bits)
        padding = (8 - len(bitstring) % 8) % 8
        bitstring_padded = bitstring + "0" * padding
        out = bytearray()
        for i in range(0, len(bitstring_padded), 8):
            byte = bitstring_padded[i:i + 8]
            out.append(int(byte, 2))
        return bytes(out), padding


class BitReader:
    """Utilitário para ler bits individuais de uma sequência de bytes."""

    def __init__(self, data: bytes, padding: int = 0) -> None:
        bits = []
        for b in data:
            bits.append(format(b, "08b"))
        full = "".join(bits)
        if padding:
            full = full[:-padding] if padding < len(full) else full
        self._bits = full
        self._pos = 0

    def read_bit(self) -> int:
        bit = self._bits[self._pos]
        self._pos += 1
        return int(bit)

    def read_bits(self, n: int) -> str:
        chunk = self._bits[self._pos:self._pos + n]
        self._pos += n
        return chunk

    def has_more(self) -> bool:
        return self._pos < len(self._bits)


def serialize_tree(root: HuffmanNode, writer: BitWriter) -> None:
    """
    Serializa a árvore de Huffman em pré-ordem (root, esquerda, direita)
    directamente num BitWriter, para ser incluída no cabeçalho do
    ficheiro comprimido.
    """
    if root.is_leaf():
        writer.write_bit(1)
        code_point = ord(root.char)
        writer.write_bits_from_string(format(code_point, f"0{CHAR_BITS}b"))
        return
    writer.write_bit(0)
    serialize_tree(root.left, writer)
    serialize_tree(root.right, writer)


def deserialize_tree(reader: BitReader) -> HuffmanNode:
    """
    Reconstrói a árvore de Huffman a partir do BitReader, seguindo a
    mesma lógica de pré-ordem usada em serialize_tree().
    """
    bit = reader.read_bit()
    if bit == 1:
        code_point = int(reader.read_bits(CHAR_BITS), 2)
        return HuffmanNode(freq=0, char=chr(code_point))
    left = deserialize_tree(reader)
    right = deserialize_tree(reader)
    return HuffmanNode(freq=0, left=left, right=right)


# --------------------------------------------------------------------------- #
# 7. Compressão
# --------------------------------------------------------------------------- #

@dataclass
class CompressionResult:
    """Agrupa as métricas resultantes de uma operação de compressão."""
    original_size_bytes: int
    compressed_size_bytes: int
    num_chars: int
    num_distinct_symbols: int
    entropy_bits_per_symbol: float
    avg_code_length_bits: float
    compression_ratio_percent: float
    freq_table: Dict[str, int] = field(default_factory=dict)
    codes: Dict[str, str] = field(default_factory=dict)


def compress_text(text: str) -> Tuple[bytes, CompressionResult, HuffmanNode]:
    """
    Comprime uma string de texto usando o algoritmo de Huffman e
    devolve os bytes do ficheiro comprimido (formato .huff descrito
    abaixo), juntamente com as métricas de compressão.

    Formato binário do ficheiro .huff produzido:

        [4 bytes]  número de caracteres do texto original (m), unsigned int
        [4 bytes]  tamanho em bits da árvore serializada
        [N bits]   árvore de Huffman serializada (ver serialize_tree)
        [1 byte]   nº de bits de padding usados no bloco de dados final
        [resto]    fluxo de bits com o texto codificado (códigos de
                   Huffman concatenados, agrupados em bytes)

    Complexidade da fase de codificação: O(m), pois cada um dos m
    caracteres do texto é substituído pelo seu código (lookup O(1) em
    dicionário) e os bits são apenas concatenados/empacotados.

    Parâmetros
    ----------
    text : str
        Texto a comprimir.

    Retorna
    -------
    Tuple[bytes, CompressionResult, HuffmanNode]
        Bytes do ficheiro comprimido, métricas, e a raiz da árvore
        (devolvida também para fins de visualização/desenho).
    """
    freq_table = build_frequency_table(text)
    root = build_huffman_tree(freq_table)
    codes = generate_codes(root)

    # --- serializa a árvore (caso especial: texto vazio -> árvore vazia) ---
    tree_writer = BitWriter()
    if root is not None:
        serialize_tree(root, tree_writer)
    tree_bits = "".join(tree_writer._bits)
    tree_bit_len = len(tree_bits)

    # --- codifica o texto propriamente dito ---
    data_writer = BitWriter()
    for ch in text:
        data_writer.write_bits_from_string(codes[ch])
    data_bytes, padding = data_writer.to_bytes()

    # --- monta o ficheiro binário final ---
    tree_padding = (8 - tree_bit_len % 8) % 8
    tree_bits_padded = tree_bits + "0" * tree_padding
    tree_bytes = bytearray()
    for i in range(0, len(tree_bits_padded), 8):
        tree_bytes.append(int(tree_bits_padded[i:i + 8], 2))

    header = struct.pack(">I", len(text))           # m: nº de caracteres
    header += struct.pack(">I", tree_bit_len)        # tamanho real (sem padding) da árvore em bits
    header += bytes(tree_bytes)                      # árvore serializada (com padding ao byte)
    header += struct.pack(">B", padding)              # padding do bloco de dados
    file_bytes = header + data_bytes

    entropy = shannon_entropy(freq_table)
    avg_len = average_code_length(freq_table, codes)
    original_size = len(text.encode("utf-8"))
    compressed_size = len(file_bytes)
    ratio = (1 - compressed_size / original_size) * 100 if original_size > 0 else 0.0

    result = CompressionResult(
        original_size_bytes=original_size,
        compressed_size_bytes=compressed_size,
        num_chars=len(text),
        num_distinct_symbols=len(freq_table),
        entropy_bits_per_symbol=entropy,
        avg_code_length_bits=avg_len,
        compression_ratio_percent=ratio,
        freq_table=freq_table,
        codes=codes,
    )
    return file_bytes, result, root


def compress_file(input_path: str, output_path: str, encoding: str = "utf-8") -> CompressionResult:
    """
    Lê um ficheiro de texto em claro, comprime-o e grava o resultado
    num ficheiro binário .huff.

    Parâmetros
    ----------
    input_path : str
        Caminho do ficheiro de texto original.
    output_path : str
        Caminho onde o ficheiro comprimido (.huff) será gravado.
    encoding : str
        Codificação de leitura do ficheiro de texto (default: utf-8).

    Retorna
    -------
    CompressionResult
        Métricas da compressão efectuada.
    """
    with open(input_path, "r", encoding=encoding) as f:
        text = f.read()

    file_bytes, result, _root = compress_text(text)

    with open(output_path, "wb") as f:
        f.write(file_bytes)

    return result


# --------------------------------------------------------------------------- #
# 8. Descompressão
# --------------------------------------------------------------------------- #

def decompress_bytes(file_bytes: bytes) -> str:
    """
    Descomprime os bytes de um ficheiro .huff (produzido por
    compress_text/compress_file) e devolve o texto original.

    Passos:
      1. Lê o cabeçalho: nº de caracteres do texto (m) e tamanho em
         bits da árvore serializada;
      2. Reconstrói a árvore de Huffman a partir dos bits serializados
         (deserialize_tree);
      3. Lê o byte de padding do bloco de dados;
      4. Percorre o fluxo de bits restante, navegando a árvore a
         partir da raiz: bit '0' desce à esquerda, bit '1' desce à
         direita; sempre que se atinge uma folha, emite-se o caractere
         correspondente e reinicia-se a navegação a partir da raiz.
         Repete-se até reconstituir os m caracteres originais.

    Complexidade: O(m), pois cada um dos m caracteres do texto original
    corresponde a uma descida na árvore cujo número total de passos
    (ao longo de todo o texto) é proporcional ao número de bits do
    fluxo codificado, que por sua vez é O(m) (limitado pelo
    comprimento máximo dos códigos, que é uma constante para um dado
    alfabeto).

    Parâmetros
    ----------
    file_bytes : bytes
        Conteúdo binário do ficheiro .huff.

    Retorna
    -------
    str
        Texto original reconstruído.
    """
    offset = 0
    (num_chars,) = struct.unpack_from(">I", file_bytes, offset)
    offset += 4
    (tree_bit_len,) = struct.unpack_from(">I", file_bytes, offset)
    offset += 4

    tree_byte_len = math.ceil(tree_bit_len / 8)
    tree_bytes = file_bytes[offset:offset + tree_byte_len]
    offset += tree_byte_len

    root = None
    if tree_bit_len > 0:
        tree_padding = tree_byte_len * 8 - tree_bit_len
        tree_reader = BitReader(tree_bytes, padding=tree_padding)
        root = deserialize_tree(tree_reader)

    (data_padding,) = struct.unpack_from(">B", file_bytes, offset)
    offset += 1

    data_bytes = file_bytes[offset:]
    data_reader = BitReader(data_bytes, padding=data_padding)

    if num_chars == 0 or root is None:
        return ""

    # Caso especial: alfabeto com um único símbolo (a raiz é a própria folha).
    if root.is_leaf():
        return root.char * num_chars

    chars = []
    node = root
    while len(chars) < num_chars:
        bit = data_reader.read_bit()
        node = node.left if bit == 0 else node.right
        if node.is_leaf():
            chars.append(node.char)
            node = root

    return "".join(chars)


def decompress_file(input_path: str, output_path: str, encoding: str = "utf-8") -> str:
    """
    Lê um ficheiro .huff, descomprime-o e grava o texto resultante
    num ficheiro de texto em claro.
    """
    with open(input_path, "rb") as f:
        file_bytes = f.read()
    text = decompress_bytes(file_bytes)
    with open(output_path, "w", encoding=encoding) as f:
        f.write(text)
    return text


# --------------------------------------------------------------------------- #
# 9. Verificação de integridade
# --------------------------------------------------------------------------- #

def verify_integrity(original_text: str, decompressed_text: str) -> Tuple[bool, int]:
    """
    Compara o texto original com o texto descomprimido, caractere a
    caractere, para verificar se a compressão/descompressão é
    "lossless" (sem perdas).

    Retorna
    -------
    Tuple[bool, int]
        (True/False indicando se são idênticos, índice da primeira
        diferença encontrada ou -1 se forem idênticos).
    """
    if original_text == decompressed_text:
        return True, -1
    min_len = min(len(original_text), len(decompressed_text))
    for i in range(min_len):
        if original_text[i] != decompressed_text[i]:
            return False, i
    return False, min_len


# --------------------------------------------------------------------------- #
# 10. Utilitário: exportar tabela de frequências/códigos como JSON
# --------------------------------------------------------------------------- #

def export_tables_json(result: CompressionResult, path: str) -> None:
    """Grava a tabela de frequências e a tabela de códigos em JSON legível."""
    def repr_char(c: str) -> str:
        special = {"\n": "\\n", "\t": "\\t", "\r": "\\r", " ": "[ESPAÇO]"}
        return special.get(c, c)

    data = {
        "original_size_bytes": result.original_size_bytes,
        "compressed_size_bytes": result.compressed_size_bytes,
        "num_chars": result.num_chars,
        "num_distinct_symbols": result.num_distinct_symbols,
        "entropy_bits_per_symbol": result.entropy_bits_per_symbol,
        "avg_code_length_bits": result.avg_code_length_bits,
        "compression_ratio_percent": result.compression_ratio_percent,
        "frequency_table": {repr_char(k): v for k, v in result.freq_table.items()},
        "codes": {repr_char(k): v for k, v in result.codes.items()},
    }
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
