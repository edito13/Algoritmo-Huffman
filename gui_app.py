"""
gui_app.py

Aplicação visual (Tkinter) que ilustra, passo a passo, o funcionamento
do algoritmo de compressão de Huffman:

    Aba 1 - Entrada:        introduzir/colar texto ou carregar um ficheiro.txt
    Aba 2 - Frequências:    tabela de frequências de caracteres
    Aba 3 - Árvore:         desenho interativo da árvore binária de Huffman
    Aba 4 - Códigos:        tabela de códigos binários atribuídos a cada símbolo
    Aba 5 - Compressão:     comprime/descomprime ficheiros e mostra as métricas
                            (tamanho original vs. comprimido, % de compressão,
                            entropia de Shannon, verificação de integridade)
    Aba 6 - Sobre:          identificação do autor e objectivo do trabalho
"""

"""
Autor: Edito Tchokoso
Tema 4: Sistema de Compressão de Dados Baseado no Algoritmo de Huffman
"""


import os
import sys
import tkinter as tk
from tkinter import ttk, filedialog, messagebox

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import huffman as h



# Paleta de cores e estilo

BG = "#f5f6fa"
PANEL_BG = "#ffffff"
ACCENT = "#1f6feb"
ACCENT_DARK = "#0b3d91"
LEAF_FILL = "#d5e8f0"
LEAF_OUTLINE = "#1f6feb"
NODE_FILL = "#fdf3d9"
NODE_OUTLINE = "#c9971f"
TEXT_DARK = "#222222"
OK_GREEN = "#1e8e3e"
ERR_RED = "#d23131"


def repr_char(c: str) -> str:
    # Representação legível de caracteres especiais nas tabelas/diagrama.

    # Serve para pegar os chars essenciais para o mapa de frequência
    special = {
        "\n": "↵ (newline)", 
        "\t": "⇥ (tab)", 
        "\r": "\\r", 
        " ": "␣ (espaço)"
    }

    return special.get(c, c)


def repr_char_short(c: str) -> str:
    # Serve para a mesma coisa que o repr_char, a diferença é que repr_char_short faz isso para os chars mais curtos escapando eles do \.
    special = {
        "\n": "\\n", 
        "\t": "\\t", 
        "\r": "\\r", 
        " ": "␣"
    }

    return special.get(c, c)



# -----------------------Aplicação principal-----------------------

class HuffmanApp(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("Sistema de Compressão de Dados: Algoritmo de Huffman")
        self.geometry("1180x760")
        self.configure(bg=BG)
        self.minsize(980, 650)

        # estado partilhado entre abas
        self.current_text = ""
        self.current_freq = {}
        self.current_codes = {}
        self.current_root = None
        self.current_result = None
        self.compressed_bytes = None
        self.last_input_path = None
        self.last_compressed_path = None

        self._build_style()
        self._build_layout()

    # -----------------Usando Tkinter para construir a interface---------------- #
    def _build_style(self):
        style = ttk.Style(self)
        try:
            style.theme_use("clam")
        except tk.TclError:
            pass
        style.configure("TNotebook", background=BG, borderwidth=0)
        style.configure("TNotebook.Tab", padding=(16, 8), font=("Segoe UI", 10, "bold"))
        style.configure("Treeview", rowheight=24, font=("Consolas", 10))
        style.configure("Treeview.Heading", font=("Segoe UI", 10, "bold"))
        style.configure("Accent.TButton", font=("Segoe UI", 10, "bold"))

    def _build_layout(self):
        header = tk.Frame(self, bg=ACCENT_DARK, height=64)
        header.pack(fill="x", side="top")
        header.pack_propagate(False)
        tk.Label(
            header, text="Sistema de Compressão de Dados: Algoritmo de Huffman",
            bg=ACCENT_DARK, fg="white", font=("Segoe UI", 16, "bold"),
        ).pack(side="left", padx=20, pady=10)
        tk.Label(
            header, text="Estruturas de Dados — Tema 4",
            bg=ACCENT_DARK, fg="#cfe0ff", font=("Segoe UI", 10),
        ).pack(side="right", padx=20)

        notebook = ttk.Notebook(self)
        notebook.pack(fill="both", expand=True, padx=10, pady=10)

        self.tab_input = InputTab(notebook, self)
        self.tab_freq = FreqTab(notebook, self)
        self.tab_tree = TreeTab(notebook, self)
        self.tab_codes = CodesTab(notebook, self)
        self.tab_compress = CompressTab(notebook, self)
        self.tab_about = AboutTab(notebook, self)

        notebook.add(self.tab_input, text="  1. Entrada  ")
        notebook.add(self.tab_freq, text="  2. Frequências  ")
        notebook.add(self.tab_tree, text="  3. Árvore de Huffman  ")
        notebook.add(self.tab_codes, text="  4. Códigos  ")
        notebook.add(self.tab_compress, text="  5. Compressão / Descompressão  ")
        notebook.add(self.tab_about, text="  Sobre  ")

        self.notebook = notebook

        status = tk.Frame(self, bg="#e9ecf3", height=26)
        status.pack(fill="x", side="bottom")
        self.status_var = tk.StringVar(value="Pronto. Introduza ou carregue um texto na aba 1.")
        tk.Label(status, textvariable=self.status_var, bg="#e9ecf3", fg="#333",
                 font=("Segoe UI", 9), anchor="w").pack(fill="x", padx=10)

    # ----------------------------------------------------------------- #
    def set_status(self, msg: str):
        self.status_var.set(msg)

    def process_text(self, text: str):
        """
        Executa o pipeline completo do algoritmo sobre o texto fornecido e
        actualiza todas as abas dependentes (frequências, árvore, códigos).
        """
        if text == "":
            messagebox.showwarning("Texto vazio", "Introduza ou carregue algum texto primeiro.")
            return

        self.current_text = text
        self.current_freq = h.build_frequency_table(text)
        self.current_root = h.build_huffman_tree(self.current_freq)
        self.current_codes = h.generate_codes(self.current_root)

        self.tab_freq.refresh()
        self.tab_tree.refresh()
        self.tab_codes.refresh()
        self.tab_compress.refresh_in_memory()

        n = self.current_freq and len(self.current_freq) or 0
        m = len(text)
        entropy = h.shannon_entropy(self.current_freq)
        avg_len = h.average_code_length(self.current_freq, self.current_codes)
        self.set_status(
            f"Processado: m={m} caracteres, n={n} símbolos distintos | "
            f"Entropia={entropy:.3f} bits/símb | Comprimento médio Huffman={avg_len:.3f} bits/símb"
        )


# --------------------------------------------------------------------------- #
# Aba 1: Entrada
# --------------------------------------------------------------------------- #

class InputTab(tk.Frame):
    """
    Permite ao utilizador escrever/colar texto livremente ou carregar um
    ficheiro de texto (.txt) do disco, e depois disparar o processamento
    (cálculo de frequências, construção da árvore e geração dos códigos).
    """

    def __init__(self, parent, app: HuffmanApp):
        super().__init__(parent, bg=BG)
        self.app = app

        intro = (
            "Passo 1 — Texto de entrada\n"
            "Escreva ou cole um texto abaixo, ou carregue um ficheiro .txt. "
            "Depois clique em \"Processar\" para calcular a tabela de frequências, "
            "construir a árvore de Huffman e gerar os códigos."
        )
        tk.Label(self, text=intro, bg=BG, fg=TEXT_DARK, font=("Segoe UI", 10),
                 justify="left", anchor="w").pack(fill="x", padx=14, pady=(14, 6))

        btn_bar = tk.Frame(self, bg=BG)
        btn_bar.pack(fill="x", padx=14)
        ttk.Button(btn_bar, text="📂 Carregar ficheiro .txt", command=self.load_file).pack(side="left")
        ttk.Button(btn_bar, text="🧪 Usar texto de exemplo", command=self.load_example).pack(side="left", padx=8)
        ttk.Button(btn_bar, text="🧹 Limpar", command=self.clear_text).pack(side="left")
        ttk.Button(btn_bar, text="▶ Processar (gerar árvore e códigos)",
                   command=self.process, style="Accent.TButton").pack(side="right")

        text_frame = tk.Frame(self, bg=BG)
        text_frame.pack(fill="both", expand=True, padx=14, pady=10)
        self.text_widget = tk.Text(text_frame, wrap="word", font=("Consolas", 11),
                                    undo=True, bg=PANEL_BG, relief="solid", borderwidth=1)
        scroll = ttk.Scrollbar(text_frame, command=self.text_widget.yview)
        self.text_widget.configure(yscrollcommand=scroll.set)
        self.text_widget.pack(side="left", fill="both", expand=True)
        scroll.pack(side="right", fill="y")

        self.info_var = tk.StringVar(value="0 caracteres")
        tk.Label(self, textvariable=self.info_var, bg=BG, fg="#555",
                 font=("Segoe UI", 9)).pack(anchor="e", padx=18, pady=(0, 10))
        self.text_widget.bind("<KeyRelease>", self._update_count)

    def _update_count(self, _event=None):
        n = len(self.text_widget.get("1.0", "end-1c"))
        self.info_var.set(f"{n} caracteres")

    def load_file(self):
        path = filedialog.askopenfilename(filetypes=[("Ficheiros de texto", "*.txt"), ("Todos", "*.*")])
        if not path:
            return
        with open(path, "r", encoding="utf-8", errors="replace") as f:
            content = f.read()
        self.text_widget.delete("1.0", "end")
        self.text_widget.insert("1.0", content)
        self.app.last_input_path = path
        self._update_count()
        self.app.set_status(f"Ficheiro carregado: {path}")

    def load_example(self):
        example = (
            "abracadabra abracadabra abracadabra abracadabra\n"
            "abracadabra abracadabra abracadabra abracadabra\n"
        )
        self.text_widget.delete("1.0", "end")
        self.text_widget.insert("1.0", example)
        self.app.last_input_path = None
        self._update_count()

    def clear_text(self):
        self.text_widget.delete("1.0", "end")
        self._update_count()

    def process(self):
        text = self.text_widget.get("1.0", "end-1c")
        self.app.process_text(text)
        self.master.select(self.master.tabs()[1])  # salta para a aba de Frequências


# --------------------------------------------------------------------------- #
# Aba 2: Tabela de frequências
# --------------------------------------------------------------------------- #

class FreqTab(tk.Frame):
    """Mostra a tabela de frequências de caracteres calculada a partir do texto."""

    def __init__(self, parent, app: HuffmanApp):
        super().__init__(parent, bg=BG)
        self.app = app

        intro = (
            "Passo 2 — Tabela de frequências\n"
            "Cada caractere distinto do texto é contado. Estas frequências serão usadas "
            "como peso de cada folha ao construir a árvore de Huffman (complexidade O(m))."
        )
        tk.Label(self, text=intro, bg=BG, fg=TEXT_DARK, font=("Segoe UI", 10),
                 justify="left", anchor="w").pack(fill="x", padx=14, pady=(14, 8))

        columns = ("char", "freq", "percent")
        self.tree = ttk.Treeview(self, columns=columns, show="headings", height=18)
        self.tree.heading("char", text="Caractere")
        self.tree.heading("freq", text="Frequência")
        self.tree.heading("percent", text="% no texto")
        self.tree.column("char", width=160, anchor="center")
        self.tree.column("freq", width=160, anchor="center")
        self.tree.column("percent", width=160, anchor="center")
        self.tree.pack(fill="both", expand=True, padx=14, pady=(0, 14))

    def refresh(self):
        for row in self.tree.get_children():
            self.tree.delete(row)
        freq = self.app.current_freq
        total = sum(freq.values()) if freq else 0
        for ch, f in sorted(freq.items(), key=lambda kv: -kv[1]):
            pct = 100 * f / total if total else 0
            self.tree.insert("", "end", values=(repr_char(ch), f, f"{pct:.2f}%"))


# --------------------------------------------------------------------------- #
# Aba 3: Desenho da árvore de Huffman
# --------------------------------------------------------------------------- #

class TreeTab(tk.Frame):
    """
    Desenha visualmente a árvore binária de Huffman num Canvas, permitindo
    observar a estrutura resultante da fusão sucessiva dos dois nós de
    menor frequência (min-heap / fila de prioridade).
    """

    def __init__(self, parent, app: HuffmanApp):
        super().__init__(parent, bg=BG)
        self.app = app

        intro = (
            "Passo 3 — Árvore binária de Huffman\n"
            "Construída de baixo para cima (bottom-up) com uma fila de prioridade (min-heap): "
            "repetidamente remove-se os dois nós de menor frequência e funde-se num novo nó interno. "
            "Azul = folha (caractere); Amarelo = nó interno (soma das frequências dos filhos). "
            "Complexidade: O(n log n)."
        )
        tk.Label(self, text=intro, bg=BG, fg=TEXT_DARK, font=("Segoe UI", 10),
                 justify="left", anchor="w", wraplength=1120).pack(fill="x", padx=14, pady=(14, 6))

        canvas_frame = tk.Frame(self, bg=PANEL_BG, relief="solid", borderwidth=1)
        canvas_frame.pack(fill="both", expand=True, padx=14, pady=(0, 14))

        hbar = ttk.Scrollbar(canvas_frame, orient="horizontal")
        vbar = ttk.Scrollbar(canvas_frame, orient="vertical")
        self.canvas = tk.Canvas(canvas_frame, bg="white",
                                 xscrollcommand=hbar.set, yscrollcommand=vbar.set)
        hbar.config(command=self.canvas.xview)
        vbar.config(command=self.canvas.yview)
        hbar.pack(side="bottom", fill="x")
        vbar.pack(side="right", fill="y")
        self.canvas.pack(side="left", fill="both", expand=True)

    def refresh(self):
        self.canvas.delete("all")
        root = self.app.current_root
        if root is None:
            return

        # 1) atribuir profundidade a cada nó
        def set_depth(node, d=0):
            node._depth = d
            if node.left:
                set_depth(node.left, d + 1)
            if node.right:
                set_depth(node.right, d + 1)
        set_depth(root)

        # 2) atribuir posição x sequencial às folhas (in-order) e propagar para internos
        positions = {}
        counter = [0]

        def assign_x(node):
            if node.is_leaf():
                x = counter[0]
                counter[0] += 1
                positions[id(node)] = x
                return x
            xs = []
            if node.left:
                xs.append(assign_x(node.left))
            if node.right:
                xs.append(assign_x(node.right))
            x = sum(xs) / len(xs)
            positions[id(node)] = x
            return x
        assign_x(root)

        x_gap, y_gap = 90, 90
        x_offset, y_offset = 60, 50

        def coord(node):
            x = x_offset + positions[id(node)] * x_gap
            y = y_offset + node._depth * y_gap
            return x, y

        # 3) desenhar arestas
        def draw_edges(node):
            x1, y1 = coord(node)
            if node.left:
                x2, y2 = coord(node.left)
                self.canvas.create_line(x1, y1, x2, y2, fill="#999999", width=2)
                mx, my = (x1 + x2) / 2, (y1 + y2) / 2
                self.canvas.create_text(mx - 8, my, text="0", fill=ACCENT, font=("Segoe UI", 10, "bold"))
                draw_edges(node.left)
            if node.right:
                x2, y2 = coord(node.right)
                self.canvas.create_line(x1, y1, x2, y2, fill="#999999", width=2)
                mx, my = (x1 + x2) / 2, (y1 + y2) / 2
                self.canvas.create_text(mx + 8, my, text="1", fill=ACCENT, font=("Segoe UI", 10, "bold"))
                draw_edges(node.right)
        draw_edges(root)

        # 4) desenhar nós (por cima das arestas)
        def draw_nodes(node):
            x, y = coord(node)
            if node.is_leaf():
                label = f"'{repr_char_short(node.char)}'\nf={node.freq}"
                w, h_ = 34, 24
                self.canvas.create_oval(x - w, y - h_, x + w, y + h_,
                                         fill=LEAF_FILL, outline=LEAF_OUTLINE, width=2)
            else:
                label = f"{node.freq}"
                w, h_ = 26, 18
                self.canvas.create_oval(x - w, y - h_, x + w, y + h_,
                                         fill=NODE_FILL, outline=NODE_OUTLINE, width=2)
            self.canvas.create_text(x, y, text=label, font=("Segoe UI", 9, "bold"), justify="center")
            if node.left:
                draw_nodes(node.left)
            if node.right:
                draw_nodes(node.right)
        draw_nodes(root)

        max_x = x_offset + (counter[0]) * x_gap + 60
        max_depth = max(positions and [0] or [0])
        max_y = y_offset + (root and self._max_depth(root) + 1) * y_gap + 60
        self.canvas.configure(scrollregion=(0, 0, max_x, max_y))

    @staticmethod
    def _max_depth(node):
        if node.is_leaf():
            return getattr(node, "_depth", 0)
        d = getattr(node, "_depth", 0)
        if node.left:
            d = max(d, TreeTab._max_depth(node.left))
        if node.right:
            d = max(d, TreeTab._max_depth(node.right))
        return d


# --------------------------------------------------------------------------- #
# Aba 4: Tabela de códigos
# --------------------------------------------------------------------------- #

class CodesTab(tk.Frame):
    # Mostra a tabela final de códigos binários de comprimento variável.

    def __init__(self, parent, app: HuffmanApp):
        super().__init__(parent, bg=BG)
        self.app = app

        intro = (
            "Passo 4 — Geração dos códigos\n"
            "Percorrendo a árvore em profundidade (DFS): '0' para a esquerda, '1' para a direita. "
            "Caracteres frequentes (mais próximos da raiz) recebem códigos mais curtos. Complexidade: O(n)."
        )
        tk.Label(self, text=intro, bg=BG, fg=TEXT_DARK, font=("Segoe UI", 10),
                 justify="left", anchor="w").pack(fill="x", padx=14, pady=(14, 8))

        columns = ("char", "freq", "code", "len")
        self.tree = ttk.Treeview(self, columns=columns, show="headings", height=16)
        self.tree.heading("char", text="Caractere")
        self.tree.heading("freq", text="Frequência")
        self.tree.heading("code", text="Código de Huffman")
        self.tree.heading("len", text="Nº de bits")
        self.tree.column("char", width=140, anchor="center")
        self.tree.column("freq", width=120, anchor="center")
        self.tree.column("code", width=320, anchor="center")
        self.tree.column("len", width=100, anchor="center")
        self.tree.pack(fill="both", expand=True, padx=14, pady=(0, 6))

        self.stats_var = tk.StringVar(value="")
        tk.Label(self, textvariable=self.stats_var, bg=BG, fg="#333",
                 font=("Segoe UI", 10, "bold")).pack(anchor="w", padx=16, pady=(0, 12))

    def refresh(self):
        for row in self.tree.get_children():
            self.tree.delete(row)
        freq = self.app.current_freq
        codes = self.app.current_codes
        for ch, f in sorted(freq.items(), key=lambda kv: -kv[1]):
            code = codes.get(ch, "")
            self.tree.insert("", "end", values=(repr_char(ch), f, code, len(code)))

        entropy = h.shannon_entropy(freq)
        avg_len = h.average_code_length(freq, codes)
        fixed_bits = 8  # comparação com codificação de comprimento fixo (ex.: ASCII/UTF-8 1 byte)
        self.stats_var.set(
            f"Entropia de Shannon: {entropy:.4f} bits/símbolo   |   "
            f"Comprimento médio (Huffman): {avg_len:.4f} bits/símbolo   |   "
            f"Codificação fixa de referência: {fixed_bits} bits/símbolo"
        )


# --------------------------------------------------------------------------- #
# Aba 5: Compressão / Descompressão de ficheiros
# --------------------------------------------------------------------------- #

class CompressTab(tk.Frame):
    """
    Permite comprimir o texto actualmente carregado para um ficheiro
    binário .huff, descomprimi-lo de volta, e visualizar as métricas:
    tamanho original vs. comprimido, percentagem de compressão,
    entropia, e o resultado da verificação de integridade
    (comparação caractere a caractere).
    """

    def __init__(self, parent, app: HuffmanApp):
        super().__init__(parent, bg=BG)
        self.app = app

        intro = (
            "Passo 5 — Compressão e descompressão\n"
            "Comprime o texto processado para um ficheiro binário .huff (cabeçalho com a árvore "
            "serializada + fluxo de bits codificado), depois descomprime e verifica a integridade "
            "caractere a caractere. Compressão: O(m). Descompressão: O(m)."
        )
        tk.Label(self, text=intro, bg=BG, fg=TEXT_DARK, font=("Segoe UI", 10),
                 justify="left", anchor="w", wraplength=1120).pack(fill="x", padx=14, pady=(14, 8))

        btn_bar = tk.Frame(self, bg=BG)
        btn_bar.pack(fill="x", padx=14)
        ttk.Button(btn_bar, text="🗜 Comprimir texto actual → ficheiro .huff",
                   command=self.compress, style="Accent.TButton").pack(side="left")
        ttk.Button(btn_bar, text="📦 Descomprimir ficheiro .huff…",
                   command=self.decompress).pack(side="left", padx=8)
        ttk.Button(btn_bar, text="✅ Verificar integridade (original vs. recuperado)",
                   command=self.verify).pack(side="left")

        # painel de métricas
        metrics_frame = tk.Frame(self, bg=PANEL_BG, relief="solid", borderwidth=1)
        metrics_frame.pack(fill="x", padx=14, pady=14)
        self.metrics_text = tk.Text(metrics_frame, height=11, font=("Consolas", 10),
                                     bg=PANEL_BG, relief="flat", wrap="word", state="disabled")
        self.metrics_text.pack(fill="both", expand=True, padx=10, pady=10)

        self.result_var = tk.StringVar(value="")
        self.result_label = tk.Label(self, textvariable=self.result_var, bg=BG,
                                      font=("Segoe UI", 11, "bold"))
        self.result_label.pack(anchor="w", padx=18)

        self.decompressed_preview = None

    def refresh_in_memory(self):
        self._write_metrics("Texto processado. Use os botões acima para comprimir/descomprimir.")
        self.result_var.set("")

    def _write_metrics(self, content: str):
        self.metrics_text.configure(state="normal")
        self.metrics_text.delete("1.0", "end")
        self.metrics_text.insert("1.0", content)
        self.metrics_text.configure(state="disabled")

    def compress(self):
        if not self.app.current_text:
            messagebox.showwarning("Sem texto", "Processe um texto na aba 1 antes de comprimir.")
            return
        file_bytes, result, root = h.compress_text(self.app.current_text)
        self.app.compressed_bytes = file_bytes
        self.app.current_result = result

        path = filedialog.asksaveasfilename(defaultextension=".huff",
                                             filetypes=[("Huffman comprimido", "*.huff")],
                                             initialfile="saida.huff")
        if path:
            with open(path, "wb") as f:
                f.write(file_bytes)
            self.app.last_compressed_path = path

        info = (
            f"=== RELATÓRIO DE COMPRESSÃO ===\n"
            f"Caracteres no texto (m):        {result.num_chars}\n"
            f"Símbolos distintos (n):         {result.num_distinct_symbols}\n"
            f"Tamanho original:               {result.original_size_bytes} bytes\n"
            f"Tamanho comprimido:             {result.compressed_size_bytes} bytes\n"
            f"Percentagem de compressão:      {result.compression_ratio_percent:.2f}%\n"
            f"Entropia de Shannon:            {result.entropy_bits_per_symbol:.4f} bits/símbolo\n"
            f"Comprimento médio (Huffman):    {result.avg_code_length_bits:.4f} bits/símbolo\n"
            f"Ficheiro gravado em:            {path if path else '(não gravado em disco)'}\n"
        )
        self._write_metrics(info)
        self.result_var.set(f"✔ Compressão concluída — redução de {result.compression_ratio_percent:.2f}%")
        self.result_label.configure(fg=OK_GREEN)
        self.app.set_status("Compressão concluída com sucesso.")

    def decompress(self):
        path = filedialog.askopenfilename(filetypes=[("Huffman comprimido", "*.huff"), ("Todos", "*.*")])
        if not path:
            return
        with open(path, "rb") as f:
            file_bytes = f.read()
        text = h.decompress_bytes(file_bytes)
        self.decompressed_preview = text

        out_path = filedialog.asksaveasfilename(defaultextension=".txt",
                                                  filetypes=[("Texto", "*.txt")],
                                                  initialfile="saida_descomprimida.txt")
        if out_path:
            with open(out_path, "w", encoding="utf-8") as f:
                f.write(text)

        preview = text[:600] + ("…" if len(text) > 600 else "")
        info = (
            f"=== DESCOMPRESSÃO ===\n"
            f"Ficheiro lido:                  {path}\n"
            f"Caracteres reconstituídos:      {len(text)}\n"
            f"Gravado em:                     {out_path if out_path else '(não gravado em disco)'}\n\n"
            f"--- Pré-visualização (primeiros 600 caracteres) ---\n{preview}\n"
        )
        self._write_metrics(info)
        self.result_var.set("✔ Descompressão concluída")
        self.result_label.configure(fg=OK_GREEN)
        self.app.set_status("Descompressão concluída com sucesso.")

    def verify(self):
        if not self.app.current_text:
            messagebox.showwarning("Sem texto", "Processe um texto na aba 1 primeiro.")
            return
        if self.app.compressed_bytes is None:
            file_bytes, result, root = h.compress_text(self.app.current_text)
            self.app.compressed_bytes = file_bytes
            self.app.current_result = result
        decoded = h.decompress_bytes(self.app.compressed_bytes)
        ok, idx = h.verify_integrity(self.app.current_text, decoded)
        if ok:
            self.result_var.set("✔ Integridade verificada: o texto recuperado é IDÊNTICO ao original "
                                 "(comparação caractere a caractere).")
            self.result_label.configure(fg=OK_GREEN)
        else:
            self.result_var.set(f"✘ Falha de integridade na posição {idx}.")
            self.result_label.configure(fg=ERR_RED)
        self.app.set_status("Verificação de integridade concluída.")


# --------------------------------------------------------------------------- #
# Aba "Sobre"
# --------------------------------------------------------------------------- #

class AboutTab(tk.Frame):
    def __init__(self, parent, app: HuffmanApp):
        super().__init__(parent, bg=BG)

        content = (
            "Sistema de Compressão de Dados Baseado no Algoritmo de Huffman\n\n"
            "Autor: Edito Tchokoso\n"
            "Disciplina: Estruturas de Dados\n"
            "Tema 4: Sistema de Compressão de Dados Baseado no Algoritmo de Huffman\n\n"
            "Objectivo do trabalho:\n"
            "Implementar, de forma documentada e demonstrável, um sistema completo de compressão "
            "e descompressão de ficheiros de texto utilizando o algoritmo de Huffman, cobrindo desde "
            "a construção da árvore binária com recurso a uma fila de prioridade (min-heap), até à "
            "geração dos códigos, à compressão/descompressão bit a bit, e à análise da relação entre "
            "a entropia de Shannon e a percentagem de compressão obtida.\n\n"
            "Esta aplicação foi concebida não apenas como ferramenta funcional de compressão, mas "
            "também como instrumento pedagógico: cada aba corresponde a uma etapa do algoritmo, "
            "permitindo observar visualmente a tabela de frequências, a estrutura da árvore "
            "resultante e os códigos atribuídos antes de qualquer compressão ser efectuada.\n\n"
            "Stack utilizada: Python 3 (algoritmo e estruturas de dados) + Tkinter (interface "
            "gráfica) + Matplotlib (geração da figura da árvore para o relatório)."
        )
        box = tk.Frame(self, bg=PANEL_BG, relief="solid", borderwidth=1)
        box.pack(fill="both", expand=True, padx=24, pady=24)
        tk.Label(box, text=content, bg=PANEL_BG, fg=TEXT_DARK, font=("Segoe UI", 11),
                 justify="left", anchor="nw", wraplength=1000).pack(padx=24, pady=24, anchor="nw")


# --------------------------------------------------------------------------- #
# Ponto de entrada
# --------------------------------------------------------------------------- #

def main():
    app = HuffmanApp()
    app.mainloop()


if __name__ == "__main__":
    main()
