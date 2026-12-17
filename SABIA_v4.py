import os
import logging
import threading
import sqlite3
import warnings
import time  # ADICIONADO: para medir tempo de treinamento (relatório da tese)
from datetime import datetime

# Interface Gráfica
import tkinter as tk
from tkinter import filedialog, messagebox, scrolledtext, ttk
from PIL import Image, ImageTk

# Processamento de Dados
import pandas as pd
import numpy as np

# Visualização
import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg, NavigationToolbar2Tk
import shap

# Machine Learning - Modelos e Otimização
import lightgbm as lgb
from lightgbm import LGBMRegressor
from sklearn.model_selection import cross_val_score
from sklearn.cluster import KMeans
from sklearn.model_selection import cross_val_score, train_test_split

# Relatórios PDF
from reportlab.lib.pagesizes import A4
from reportlab.pdfgen import canvas
from reportlab.lib import colors
from reportlab.lib.units import cm

# Configurações Iniciais
warnings.filterwarnings('ignore')

# Configurações Iniciais
warnings.filterwarnings('ignore')

# ==============================================================================
# CONFIGURAÇÃO INICIAL (LOGS E WARNINGS)
# ==============================================================================

if not os.path.exists('logs'):
    os.makedirs('logs')

logging.basicConfig(
    filename=f'logs/sabia_{datetime.now().strftime("%Y%m%d")}.log',
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)

warnings.filterwarnings('ignore')

# ==============================================================================
# CLASSE PARA DADOS PEDAGÓGICOS ESTÁTICOS
# ==============================================================================
class DadosPedagogicos:
    NIVEIS_PROFICIENCIA_INEP = {
        'Abaixo do Nível 1': (0, 225),
        'Nível 1': (225, 250),
        'Nível 2': (250, 275),
        'Nível 3': (275, 300),
        'Nível 4': (300, 325),
        'Nível 5': (325, 350),
        'Nível 6': (350, 375),
        'Nível 7': (375, 400),
        'Nível 8': (400, 425),
        'Nível 9': (425, 450),
        'Nível 10': (450, 500)
    }

    DESCRITORES_MATEMATICA = {
        'D1': 'Identificar figuras semelhantes mediante o reconhecimento de relações de proporcionalidade.',
        'D2': 'Reconhecer aplicações das relações métricas do triângulo retângulo em um problema que envolva figuras planas ou espaciais.',
        'D3': 'Relacionar diferentes poliedros ou corpos redondos com suas planificações ou vistas.',
        'D4': 'Identificar a relação entre o número de vértices, faces e/ou arestas de poliedros expressa em um problema.',
        'D5': 'Resolver problema que envolva razões trigonométricas no triângulo retângulo (seno, cosseno, tangente).',
        'D6': 'Identificar a localização de pontos no plano cartesiano.',
        'D7': 'Interpretar geometricamente os coeficientes da equação de uma reta.',
        'D8': 'Identificar a equação de uma reta apresentada a partir de dois pontos dados ou de um ponto e sua inclinação.',
        'D9': 'Relacionar a determinação do ponto de interseção de duas ou mais retas com a resolução de um sistema de equações com duas incógnitas.',
        'D10': 'Reconhecer, dentre as equações do 2º grau com duas incógnitas, as que representam circunferências.',
        'D11': 'Resolver problema envolvendo o cálculo de perímetro de figuras planas.',
        'D12': 'Resolver problema envolvendo o cálculo de área de figuras planas.',
        'D13': 'Resolver problema envolvendo a área total e/ou volume de um sólido (prisma, pirâmide, cilindro, cone, esfera).',
        'D14': 'Identificar a localização de números reais na reta numérica.',
        'D15': 'Resolver problema que envolva variação proporcional, direta ou inversa, entre grandezas.',
        'D16': 'Resolver problema que envolva porcentagem.',
        'D17': 'Resolver problema envolvendo equação do 2º grau.',
        'D18': 'Reconhecer expressão algébrica que representa uma função a partir de uma tabela.',
        'D19': 'Resolver problema envolvendo uma função do 1º grau.',
        'D20': 'Analisar crescimento/decrescimento, zeros de funções reais apresentadas em gráficos.',
        'D21': 'Identificar o gráfico que representa uma situação descrita em um texto.',
        'D22': 'Resolver problema envolvendo P.A./P.G. dada a fórmula do termo geral.',
        'D23': 'Reconhecer o gráfico de uma função polinomial de 1º grau por meio de seus coeficientes.',
        'D24': 'Reconhecer a representação algébrica de uma função do 1º grau dado o seu gráfico.',
        'D25': 'Resolver problemas que envolvam os pontos de máximo ou de mínimo no gráfico de uma função polinomial do 2º grau.',
        'D26': 'Relacionar as raízes de um polinômio com sua decomposição em fatores do 1º grau.',
        'D27': 'Identificar a representação algébrica e/ou gráfica de uma função exponencial.',
        'D28': 'Identificar a representação algébrica e/ou gráfica de uma função logarítmica, reconhecendo-a como inversa da função exponencial.',
        'D29': 'Resolver problema que envolva função exponencial.',
        'D30': 'Identificar gráficos de funções trigonométricas (seno, cosseno, tangente) reconhecendo suas propriedades.',
        'D31': 'Determinar a solução de um sistema linear associando-o à uma matriz.',
        'D32': 'Resolver problema de contagem utilizando o princípio multiplicativo ou noções de permutação simples, arranjo simples e/ou combinação simples.',
        'D33': 'Calcular a probabilidade de um evento.',
        'D34': 'Resolver problema envolvendo informações apresentadas em tabelas e/ou gráficos.',
        'D35': 'Associar informações apresentadas em listas e/ou tabelas simples aos gráficos que as representam e vice-versa.'
    }

    MAPEAMENTO_SAEB_BNCC = {
        'D1': {'eixo': 'Espaço e Forma', 'habilidades': ['EM13MAT105'], 'contexto': 'Semelhança e proporcionalidade'},
        'D2': {'eixo': 'Espaço e Forma', 'habilidades': ['EM13MAT308'], 'contexto': 'Relações métricas e Pitágoras'},
        'D3': {'eixo': 'Espaço e Forma', 'habilidades': ['EM13MAT402'], 'contexto': 'Sólidos e planificações'},
        'D4': {'eixo': 'Espaço e Forma', 'habilidades': ['EM13MAT504'], 'contexto': 'Relação de Euler'},
        'D5': {'eixo': 'Espaço e Forma', 'habilidades': ['EM13MAT308'], 'contexto': 'Trigonometria no triângulo'},
        'D6': {'eixo': 'Espaço e Forma', 'habilidades': ['EM13MAT401'], 'contexto': 'Plano cartesiano'},
        'D7': {'eixo': 'Espaço e Forma', 'habilidades': ['EM13MAT401'], 'contexto': 'Geometria analítica (coeficientes)'},
        'D8': {'eixo': 'Espaço e Forma', 'habilidades': ['EM13MAT301'], 'contexto': 'Equação da reta'},
        'D9': {'eixo': 'Espaço e Forma', 'habilidades': ['EM13MAT301'], 'contexto': 'Interseção de retas'},
        'D10': {'eixo': 'Espaço e Forma', 'habilidades': ['EM13MAT402'], 'contexto': 'Equação da circunferência'},
        'D11': {'eixo': 'Grandezas e Medidas', 'habilidades': ['EM13MAT201'], 'contexto': 'Perímetro'},
        'D12': {'eixo': 'Grandezas e Medidas', 'habilidades': ['EM13MAT201'], 'contexto': 'Áreas'},
        'D13': {'eixo': 'Grandezas e Medidas', 'habilidades': ['EM13MAT309'], 'contexto': 'Volumes'},
        'D14': {'eixo': 'Números e Operações', 'habilidades': ['EM13MAT401'], 'contexto': 'Reta numérica'},
        'D15': {'eixo': 'Álgebra e Funções', 'habilidades': ['EM13MAT101'], 'contexto': 'Proporcionalidade'},
        'D16': {'eixo': 'Números e Operações', 'habilidades': ['EM13MAT203'], 'contexto': 'Porcentagem'},
        'D17': {'eixo': 'Álgebra e Funções', 'habilidades': ['EM13MAT302'], 'contexto': 'Equação 2º grau'},
        'D18': {'eixo': 'Álgebra e Funções', 'habilidades': ['EM13MAT404'], 'contexto': 'Função por tabela'},
        'D19': {'eixo': 'Álgebra e Funções', 'habilidades': ['EM13MAT302'], 'contexto': 'Função 1º grau'},
        'D20': {'eixo': 'Álgebra e Funções', 'habilidades': ['EM13MAT101'], 'contexto': 'Análise de gráficos'},
        'D21': {'eixo': 'Álgebra e Funções', 'habilidades': ['EM13MAT101'], 'contexto': 'Gráficos e textos'},
        'D22': {'eixo': 'Álgebra e Funções', 'habilidades': ['EM13MAT507'], 'contexto': 'PA e PG'},
        'D23': {'eixo': 'Álgebra e Funções', 'habilidades': ['EM13MAT401'], 'contexto': 'Gráfico 1º grau'},
        'D24': {'eixo': 'Álgebra e Funções', 'habilidades': ['EM13MAT401'], 'contexto': 'Lei de formação'},
        'D25': {'eixo': 'Álgebra e Funções', 'habilidades': ['EM13MAT503'], 'contexto': 'Máximos e mínimos'},
        'D26': {'eixo': 'Álgebra e Funções', 'habilidades': ['EM13MAT502'], 'contexto': 'Raízes e fatores'},
        'D27': {'eixo': 'Álgebra e Funções', 'habilidades': ['EM13MAT403'], 'contexto': 'Função Exponencial'},
        'D28': {'eixo': 'Álgebra e Funções', 'habilidades': ['EM13MAT403'], 'contexto': 'Função Logarítmica'},
        'D29': {'eixo': 'Álgebra e Funções', 'habilidades': ['EM13MAT304'], 'contexto': 'Problema Exponencial'},
        'D30': {'eixo': 'Álgebra e Funções', 'habilidades': ['EM13MAT306'], 'contexto': 'Gráficos Trigonométricos'},
        'D31': {'eixo': 'Álgebra e Funções', 'habilidades': ['EM13MAT301'], 'contexto': 'Sistemas e Matrizes'},
        'D32': {'eixo': 'Números e Operações', 'habilidades': ['EM13MAT310'], 'contexto': 'Análise Combinatória'},
        'D33': {'eixo': 'Números e Operações', 'habilidades': ['EM13MAT311'], 'contexto': 'Probabilidade'},
        'D34': {'eixo': 'Tratamento da Informação', 'habilidades': ['EM13MAT102'], 'contexto': 'Tabelas e Gráficos'},
        'D35': {'eixo': 'Tratamento da Informação', 'habilidades': ['EM13MAT406'], 'contexto': 'Listas e Gráficos'}
    }

    DESCRICOES_PROFICIENCIA_INEP = {
        'Abaixo do Nível 1': {'faixa': (0, 225), 'descricao_geral': 'Não consolidou habilidades básicas.', 'estrategias_ensino': ['Material concreto', 'Reforço básico']},
        'Nível 1': {'faixa': (225, 250), 'descricao_geral': 'Leitura básica de tabelas e gráficos.', 'estrategias_ensino': ['Leitura de gráficos', 'Tabelas simples']},
        'Nível 2': {'faixa': (250, 275), 'descricao_geral': 'Coordenadas e funções básicas.', 'estrategias_ensino': ['Plano cartesiano', 'Funções iniciais']},
        'Nível 3': {'faixa': (275, 300), 'descricao_geral': 'Função quadrática e proporcionalidade.', 'estrategias_ensino': ['Regra de três', 'Parábolas']},
        'Nível 4': {'faixa': (300, 325), 'descricao_geral': 'Sistemas lineares e probabilidade.', 'estrategias_ensino': ['Probabilidade simples', 'Sistemas 2x2']},
        'Nível 5': {'faixa': (325, 350), 'descricao_geral': 'Semelhança e exponenciais.', 'estrategias_ensino': ['Semelhança de triângulos', 'Exponencial']},
        'Nível 6': {'faixa': (350, 375), 'descricao_geral': 'Pitágoras e volumes.', 'estrategias_ensino': ['Geometria espacial', 'Teorema de Pitágoras']},
        'Nível 7': {'faixa': (375, 400), 'descricao_geral': 'Trigonometria e funções avançadas.', 'estrategias_ensino': ['Trigonometria', 'Combinatória']},
        'Nível 8': {'faixa': (400, 425), 'descricao_geral': 'Matrizes e sólidos complexos.', 'estrategias_ensino': ['Matrizes', 'Sistemas lineares']},
        'Nível 9': {'faixa': (425, 450), 'descricao_geral': 'Circunferência e Logaritmos.', 'estrategias_ensino': ['Logaritmos', 'Geometria Analítica']},
        'Nível 10': {'faixa': (450, 500), 'descricao_geral': 'Domínio total do currículo.', 'estrategias_ensino': ['Aprofundamento', 'Olimpíadas']}
    }

# ==============================================================================
# CLASSE PRINCIPAL DO SISTEMA
# ==============================================================================
class AnalisadorSAEB:
    def __init__(self):
        self.janela = tk.Tk()
        self.janela.title("SABIÁ+ - Sistema de Análise (SAEB) Baseado em IA Plus")
        try:
            # Tenta o comando de Windows
            self.janela.state('zoomed')
        except:
            # Se der erro (porque é Linux), usa o comando de Linux
            self.janela.attributes('-zoomed', True)
        
        # Inicialização de variáveis de dados
        self.dados = None
        self.alunos = None
        self.questoes = None
        self.modelo_nota = None
        self.cv_scores = None
        self.explainer_shap = None
        self.shap_values_global = None
        self.perfis_kmeans = None
        self.analise_descritores = None
        self.desc_por_aluno = None
        self.importancia = None
        
        # Variável para armazenar EXATAMENTE quais colunas a IA usou no treino
        self.features_treinamento = None 
        
        # Arquivos e Conexão
        self.db_path = None
        self.db_conexao = None
        self.logo_img = None
        self.bandeira_sc_img = None
        
        # Controle de Threading
        self.processamento_ativo = False
        
        # Setup inicial
        self.carregar_recursos_visuais()
        self.criar_interface()
        
        # Protocolo de fechamento
        self.janela.protocol("WM_DELETE_WINDOW", self.fechar_aplicacao)

    def carregar_recursos_visuais(self):
        self.bandeira_sc_img = None
        self.logo_img = None
        base_dir = os.path.dirname(os.path.abspath(__file__))
        try:
            path_bandeira = os.path.join(base_dir, "bandeira de SC.jpg")
            if os.path.exists(path_bandeira):
                img = Image.open(path_bandeira)
                altura = 25
                prop = img.width / img.height
                largura = int(altura * prop)
                self.bandeira_sc_img = ImageTk.PhotoImage(img.resize((largura, altura), Image.Resampling.LANCZOS))
        except: pass
        try:
            path_logo = os.path.join(base_dir, "LOGO_SABIA.png")
            if os.path.exists(path_logo):
                img = Image.open(path_logo)
                self.logo_img = ImageTk.PhotoImage(img.resize((80, 80), Image.Resampling.LANCZOS))
        except: pass
        
    def criar_interface(self):
        notebook = ttk.Notebook(self.janela)
        notebook.pack(fill='both', expand=True, padx=10, pady=10)
    
        # Abas
        aba_dados = tk.Frame(notebook)
        notebook.add(aba_dados, text='📂 Carregar Dados')
        self.criar_aba_dados(aba_dados)
    
        aba_analise = tk.Frame(notebook)
        notebook.add(aba_analise, text='📊 Análise Geral')
        self.criar_aba_analise(aba_analise)

        aba_graficos = tk.Frame(notebook)
        notebook.add(aba_graficos, text='📈 Painel de Gráficos')
        self.frame_graficos = tk.Frame(aba_graficos)
        self.frame_graficos.pack(fill='both', expand=True, padx=10, pady=10)
    
        aba_descritores = tk.Frame(notebook)
        notebook.add(aba_descritores, text='📋 Análise por Descritor')
        self.txt_descritores = scrolledtext.ScrolledText(aba_descritores, font=("Courier", 9))
        self.txt_descritores.pack(fill='both', expand=True, padx=10, pady=10)
    
        aba_ia = tk.Frame(notebook)
        notebook.add(aba_ia, text='🤖 Modelo LightGBM')
        self.txt_ia = scrolledtext.ScrolledText(aba_ia, font=("Courier", 9))
        self.txt_ia.pack(fill='both', expand=True, padx=10, pady=10)
    
        aba_perfis = tk.Frame(notebook)
        notebook.add(aba_perfis, text='🧠 Perfis de Aprendizagem')
        self.txt_perfis = scrolledtext.ScrolledText(aba_perfis, font=("Courier", 9)) 
        self.txt_perfis.pack(fill='both', expand=True, padx=10, pady=10)            

        aba_grupos = tk.Frame(notebook)
        notebook.add(aba_grupos, text='👥 Grupos Intervenção')
        self.txt_grupos = scrolledtext.ScrolledText(aba_grupos, font=("Courier", 9))
        self.txt_grupos.pack(fill='both', expand=True, padx=10, pady=10)

        aba_shap = tk.Frame(notebook)
        notebook.add(aba_shap, text='🔍 Explicabilidade SHAP')
        self.criar_aba_shap(aba_shap)

        aba_simulador = tk.Frame(notebook)
        notebook.add(aba_simulador, text='🔮 Simulador de Metas')
        self.criar_aba_simulador(aba_simulador)
    
        aba_trilhas = tk.Frame(notebook)
        notebook.add(aba_trilhas, text='🎯 Caminho Metodológico')
        self.criar_aba_trilhas(aba_trilhas)
        
    def criar_aba_dados(self, aba):
        frame_titulo = tk.Frame(aba)
        frame_titulo.pack(pady=15)
        if self.logo_img: tk.Label(frame_titulo, image=self.logo_img).pack(side='left', padx=5)
        if self.bandeira_sc_img: tk.Label(frame_titulo, image=self.bandeira_sc_img).pack(side='left', padx=5)
        tk.Label(frame_titulo, text="SABIÁ+      SISTEMA DE ANÁLISE (SAEB) BASEADO EM IA", font=("Arial", 16, "bold")).pack(side='left', padx=(5, 0))
        frame_db = ttk.LabelFrame(aba, text="📁 1. Fonte de Dados", padding=15)
        frame_db.pack(fill="x", padx=20, pady=10)
        tk.Button(frame_db, text="🗄️ Selecionar Banco de Dados (.db)", command=self.selecionar_banco_dados, width=40, height=2, bg="#005b96", fg="white").pack(pady=10)
        self.lbl_db_path = tk.Label(frame_db, text="Nenhum banco selecionado.", font=("Arial", 10), fg="gray")
        self.lbl_db_path.pack(pady=5)
        tk.Label(frame_db, text="📊 Tabelas disponíveis no banco:", font=("Arial", 10, "bold")).pack(anchor="w", padx=10)
        self.listbox_tabelas = tk.Listbox(frame_db, height=4, font=("Courier", 9))
        self.listbox_tabelas.pack(fill="x", pady=5, padx=10)
        self.listbox_tabelas.insert(tk.END, "  Aguardando conexão...")

        # ==============================================================================
        # CAMPO ADICIONAL — IDENTIFICAÇÃO DO SIMULADO PARA RELATÓRIO DA TESE
        # Permite nomear o arquivo .txt exportado automaticamente após cada análise.
        # ==============================================================================
        frame_id_sim = ttk.LabelFrame(aba, text="🎓 2. Identificação do Simulado (para o relatório da tese)", padding=10)
        frame_id_sim.pack(fill="x", padx=20, pady=5)
        tk.Label(frame_id_sim, text="Identificador (ex.: simulado1, simulado2, simulado3):").pack(side='left', padx=5)
        self.entry_id_simulado = tk.Entry(frame_id_sim, width=25, font=("Arial", 10))
        self.entry_id_simulado.insert(0, "simulado")
        self.entry_id_simulado.pack(side='left', padx=5)

        frame_botoes = tk.Frame(aba)
        frame_botoes.pack(pady=20)
        self.btn_processar = tk.Button(frame_botoes, text="▶️ INICIAR ANÁLISE", command=self.iniciar_processamento_thread, width=30, height=2, bg="#4CAF50", fg="white", font=("Arial", 11, "bold"), state="disabled")
        self.btn_processar.pack(side='left', padx=10)
        self.btn_reset = tk.Button(frame_botoes, text="🔄 Limpar", command=self.resetar_analise, width=20, height=2, bg="#f44336", fg="white", font=("Arial", 11))
        self.btn_reset.pack(side='left', padx=10)
        
        self.btn_pdf = tk.Button(frame_botoes, text="📄 PDF", command=self.gerar_relatorio_pdf, width=15, height=2, bg="#FF9800", fg="white", font=("Arial", 11, "bold"), state="disabled")
        self.btn_pdf.pack(side='left', padx=10)
        self.progress = ttk.Progressbar(aba, orient="horizontal", length=400, mode="indeterminate")
        self.progress.pack(pady=10)
        self.lbl_status = tk.Label(aba, text="Aguardando dados...", font=("Arial", 10))
        self.lbl_status.pack(pady=5)

    def criar_aba_analise(self, aba):
        self.txt_analise = scrolledtext.ScrolledText(aba, font=("Courier", 9))
        self.txt_analise.pack(fill='both', expand=True, padx=10, pady=10)

    def criar_aba_trilhas(self, aba):
        frame_busca = tk.Frame(aba)
        frame_busca.pack(pady=5)
        tk.Label(frame_busca, text="Buscar Aluno:").pack(side='left', padx=5)
        self.entry_busca = tk.Entry(frame_busca, width=30)
        self.entry_busca.pack(side='left', padx=5)
        tk.Button(frame_busca, text="🔍", command=self.buscar_aluno).pack(side='left')
        self.listbox_alunos = tk.Listbox(aba, height=6, font=("Courier", 9))
        self.listbox_alunos.pack(fill='x', padx=20, pady=5)
        frame_botoes = tk.Frame(aba)
        frame_botoes.pack(pady=5)
        tk.Button(frame_botoes, text="📋 Gerar Texto do Caminho Pedagógico", command=self.gerar_trilha_individual_expandida, bg="#2196F3", fg="white", height=2).pack(side='left', padx=5)
        tk.Button(frame_botoes, text="📊 Ver Radar de Competências", command=self.gerar_grafico_individual_radar, bg="#9C27B0", fg="white", height=2).pack(side='left', padx=5)
        self.txt_trilha = scrolledtext.ScrolledText(aba, font=("Courier", 9))
        self.txt_trilha.pack(fill='both', expand=True, padx=20, pady=10)

    def criar_aba_shap(self, aba):
        frame_sel = tk.Frame(aba)
        frame_sel.pack(pady=10)
        tk.Label(frame_sel, text="Selecione Aluno:").pack(side='left')
        self.combo_aluno_shap = ttk.Combobox(frame_sel, width=40, state='readonly')
        self.combo_aluno_shap.pack(side='left', padx=5)
        tk.Button(frame_sel, text="Análise Individual", command=self.gerar_analise_shap_individual, bg="#2196F3", fg="white").pack(side='left', padx=5)
        tk.Button(frame_sel, text="Análise Turma", command=self.gerar_analise_shap_turma, bg="#4CAF50", fg="white").pack(side='left', padx=5)
        self.frame_shap_graficos = tk.Frame(aba)
        self.frame_shap_graficos.pack(fill='both', expand=True, padx=10, pady=5)
        self.txt_shap_explicacao = scrolledtext.ScrolledText(aba, height=10, font=("Courier", 9))
        self.txt_shap_explicacao.pack(fill='x', padx=10, pady=10)

    def criar_aba_simulador(self, aba):
        frame_topo = tk.Frame(aba)
        frame_topo.pack(pady=10, padx=10, fill='x')
        
        tk.Label(frame_topo, text="🔮 SIMULADOR DE METAS (WHAT-IF)", font=("Arial", 12, "bold")).pack()
        tk.Label(frame_topo, text="Simule: 'E se a turma melhorar X% neste descritor?'", font=("Arial", 10), fg="gray").pack()
        
        # Controles
        frame_controles = ttk.LabelFrame(aba, text="⚙️ Parâmetros da Simulação", padding=10)
        frame_controles.pack(pady=10, padx=20, fill='x')
        
        tk.Label(frame_controles, text="Escolha o Descritor:").pack(side='left', padx=5)
        self.combo_sim_descritor = ttk.Combobox(frame_controles, width=15, state='readonly')
        self.combo_sim_descritor.pack(side='left', padx=5)
        
        tk.Label(frame_controles, text="Variação de Desempenho:").pack(side='left', padx=10)
        self.slider_sim = tk.Scale(frame_controles, from_=-50, to=50, orient='horizontal', length=200, label="% Melhoria/Piora")
        self.slider_sim.set(0) # Começa no 0
        self.slider_sim.pack(side='left', padx=5)
        
        tk.Button(frame_controles, text="▶️ Simular Impacto", command=self.executar_simulacao, bg="#2196F3", fg="white").pack(side='left', padx=10)
        
        # Resultados
        self.frame_resultados_sim = tk.Frame(aba)
        self.frame_resultados_sim.pack(fill='both', expand=True, padx=20, pady=10)
        
        self.txt_resultado_sim = scrolledtext.ScrolledText(self.frame_resultados_sim, font=("Courier", 10), height=10)
        self.txt_resultado_sim.pack(fill='both', expand=True)

    def executar_simulacao(self):
        if self.modelo_nota is None:
            messagebox.showwarning("Aviso", "A IA ainda não foi treinada. Carregue os dados primeiro.")
            return

        desc = self.combo_sim_descritor.get()
        if not desc:
            messagebox.showwarning("Aviso", "Selecione um descritor.")
            return
            
        variacao = self.slider_sim.get() / 100.0 # Converte 10 em 0.10
        
        # 1. Preparar Dados Originais
        X_original = self.desc_por_aluno[self.features_treinamento].copy()
        pred_original = self.modelo_nota.predict(X_original)
        nota_media_original = np.clip(pred_original, 0, 500).mean()
        
        # 2. Aplicar Variação (Simulação)
        X_simulado = X_original.copy()
        
        if desc in X_simulado.columns:
            # Aplica a melhora/piora, limitando entre 0 e 1 (0% a 100% de acerto)
            X_simulado[desc] = (X_simulado[desc] + variacao).clip(0, 1)
        else:
            messagebox.showerror("Erro", f"Descritor {desc} não foi usado no treinamento da IA.")
            return

        # 3. Predição com IA
        notas_simuladas = self.modelo_nota.predict(X_simulado)
        notas_simuladas = np.clip(notas_simuladas, 0, 500)
        nota_media_simulada = notas_simuladas.mean()
        
        delta = nota_media_simulada - nota_media_original
        
        # 4. Exibir Resultados
        res = f"🔮 RESULTADO DA SIMULAÇÃO: {desc} ({'+' if variacao > 0 else ''}{variacao*100:.0f}%)\n"
        res += "="*60 + "\n\n"
        
        res += f"📉 Média da Turma (ANTES):  {nota_media_original:.2f}\n"
        res += f"📈 Média da Turma (DEPOIS): {nota_media_simulada:.2f}\n"
        
        cor_delta = "🟢" if delta > 0 else "🔴"
        res += f"\n{cor_delta} IMPACTO ESTIMADO: {delta:+.2f} pontos na média geral.\n\n"
        
        # Análise de Ganhos Extras
        if delta > 0:
            res += f"💡 INTERPRETAÇÃO:\n"
            res += f"   Se a turma melhorar {variacao*100:.0f}% no descritor {desc},\n"
            res += f"   a média geral do SAEB subiria {delta:.1f} pontos.\n"
            res += f"   Isso mostra a sensibilidade (peso) deste tópico na nota final.\n"
            
        self.txt_resultado_sim.delete(1.0, tk.END)
        self.txt_resultado_sim.insert(tk.END, res)

    def selecionar_banco_dados(self):
        arquivo = filedialog.askopenfilename(title="Selecione o banco de dados SQLite", filetypes=[("Banco SQLite", "*.db *.sqlite *.sqlite3"), ("Todos", "*.*")])
        if arquivo:
            try:
                if self.db_conexao: self.db_conexao.close()
                self.db_conexao = sqlite3.connect(arquivo)
                self.db_path = arquivo
                cursor = self.db_conexao.cursor()
                cursor.execute("SELECT name FROM sqlite_master WHERE type='table';")
                tabelas = cursor.fetchall()
                tab_nomes = [t[0] for t in tabelas]
                self.listbox_tabelas.delete(0, tk.END)
                if 'respostas_alunos' in tab_nomes and 'mapeamento_questoes' in tab_nomes:
                    self.btn_processar.config(state="normal")
                    self.lbl_status.config(text="Banco válido! Pronto para analisar.", fg="green")
                    self.lbl_db_path.config(text=f"✅ Conectado: {os.path.basename(arquivo)}", fg="green")
                    for t in tab_nomes: self.listbox_tabelas.insert(tk.END, f"✅ {t}")
                else:
                    messagebox.showerror("Banco Incompleto", "As tabelas 'respostas_alunos' e 'mapeamento_questoes' são obrigatórias.")
                    self.db_conexao.close()
                    self.db_conexao = None
            except Exception as e:
                logging.error(f"Erro ao conectar DB: {e}")
                messagebox.showerror("Erro de Conexão", f"Falha: {e}")

    def iniciar_processamento_thread(self):
        self.btn_processar.config(state="disabled")
        self.btn_reset.config(state="disabled")
        self.progress.start(10)
        self.lbl_status.config(text="⏳ Processando... Treinando IA e gerando estatísticas...", fg="orange")
        thread = threading.Thread(target=self._worker_processamento, daemon=True)
        thread.start()

    def _worker_processamento(self):
        try:
            sucesso = self.carregar_dados_sqlite()
            if not sucesso: raise Exception("Falha no carregamento dos dados do SQL.")
            self.calcular_estatisticas()
            self.treinar_modelos_saeb()
            self.detectar_padroes_desempenho()
            self.agrupar_para_intervencao_inep()
            self.analisar_descritores_saeb()
            self.agrupar_alunos_kmeans()
            self.janela.after(0, self._finalizar_processamento_sucesso)
        except Exception as e:
            logging.error(f"Erro fatal no processamento: {e}", exc_info=True)
            self.janela.after(0, lambda: self._finalizar_processamento_erro(str(e)))

    def _finalizar_processamento_sucesso(self):
        self.progress.stop()
        self.btn_reset.config(state="normal")
        self.btn_pdf.config(state="normal")
        self.lbl_status.config(text="✅ Análise concluída com sucesso!", fg="green")
        self.exibir_analise_geral_enriquecida()
        self.exibir_previsoes()
        self.exibir_perfis_aprendizagem()
        self.exibir_grupos_intervencao_detalhados()
        self.exibir_analise_descritores()
        self.criar_graficos_expandidos()
        self.preparar_lista_alunos()

        # ADICIONADO PARA A TESE — exportação automática do relatório técnico.
        # Não bloqueia o fluxo nem alarma o usuário em caso de falha.
        caminho_relatorio = self.exportar_relatorio_tese()
        if caminho_relatorio:
            messagebox.showinfo(
                "Processamento Concluído",
                f"Análise realizada com sucesso! Verifique as abas para detalhes.\n\n"
                f"📄 Relatório técnico para a tese gerado em:\n{caminho_relatorio}"
            )
        else:
            messagebox.showinfo("Processamento Concluído", "Análise realizada com sucesso! Verifique as abas para detalhes.")

    def _finalizar_processamento_erro(self, msg):
        self.progress.stop()
        self.btn_processar.config(state="normal")
        self.btn_reset.config(state="normal")
        self.lbl_status.config(text="❌ Erro no processamento", fg="red")
        messagebox.showerror("Erro Crítico", f"Ocorreu um erro durante o processamento:\n\n{msg}\n\nVerifique o arquivo de log na pasta 'logs'.")

    def carregar_dados_sqlite(self):
        try:
            conn_thread = sqlite3.connect(self.db_path)
            df_respostas = pd.read_sql_query("SELECT * FROM respostas_alunos", conn_thread)
            df_mapeamento = pd.read_sql_query("SELECT * FROM mapeamento_questoes", conn_thread)
            conn_thread.close()
            df_respostas.rename(columns={'correta': 'acertou', 'nome': 'nome_aluno'}, inplace=True, errors='ignore')
            df_mapeamento.rename(columns={'descritor': 'descritor_saeb'}, inplace=True, errors='ignore')
            if 'id_questao' not in df_respostas.columns or 'id_questao' not in df_mapeamento.columns: return False
            self.dados = pd.merge(df_respostas, df_mapeamento, on='id_questao', how='left')
            if 'nome_aluno' in self.dados.columns:
                self.dados['nome_aluno'] = self.dados['nome_aluno'].astype(str).str.strip().str.upper()
            # DEFESA: garante que 'acertou' seja sempre 0 ou 1
            # Valores inválidos (ex.: digitação errada como '4') são tratados como erro (0).
            n_invalidos = (~self.dados['acertou'].isin([0, 1])).sum()
            if n_invalidos > 0:
                logging.warning(f"Encontrados {n_invalidos} registros com 'acertou' inválido (≠ 0, 1). Convertidos para 0.")
            self.dados['acertou'] = self.dados['acertou'].apply(lambda x: 1 if x == 1 else 0)
            self.dados.dropna(subset=['descritor_saeb'], inplace=True)
            return True
        except Exception as e:
            logging.error(f"Erro no SQL (Thread): {e}", exc_info=True)
            return False

    def calcular_estatisticas(self):
        # Calcula peso das questões (TRI simplificada: quanto mais gente erra, mais vale)
        taxa_acerto_questao = self.dados.groupby('id_questao')['acertou'].mean()
        dificuldade = (1 - taxa_acerto_questao).reset_index()
        dificuldade.columns = ['id_questao', 'peso_tri']
        
        # Junta os pesos aos dados originais
        dados_pesos = self.dados.merge(dificuldade, on='id_questao')
        dados_pesos['pontos_ponderados'] = dados_pesos['peso_tri'] * dados_pesos['acertou']
        
        # Agrega por aluno
        self.alunos = dados_pesos.groupby('nome_aluno').agg(
            acertos=('acertou', 'sum'),
            total_questoes=('acertou', 'count'),
            score_raw=('pontos_ponderados', 'sum')
        ).reset_index()
        
        self.alunos.rename(columns={'nome_aluno': 'nome'}, inplace=True)
        
        # --- CORREÇÃO DA FÓRMULA DE NOTA (REALISTA) ---
        # Fórmula Híbrida: Base 175 + (Acerto% * Fator) + (Bônus TRI)
        # Isso garante que 50% de acerto fique próximo de 300 (média SAEB padrão)
        # e evita que uma turma fraca tenha média 500.
        self.alunos['taxa_acerto'] = (self.alunos['acertos'] / self.alunos['total_questoes']) * 100
        
        # Fator 2.75 faz com que 100% de acerto leve a ~450 + bônus TRI
        base_calculo = 175 + (self.alunos['taxa_acerto'] * 2.75)
        
        # O Score Raw (TRI) serve como ajuste fino (+- 25 pontos dependendo da dificuldade das questões acertadas)
        fator_tri = (self.alunos['score_raw'] / self.alunos['score_raw'].max()) * 50 if self.alunos['score_raw'].max() > 0 else 0
        
        self.alunos['nota_estimada'] = base_calculo + fator_tri
        
        # Trava as notas entre limites realistas do SAEB (0 a 500)
        self.alunos['nota_estimada'] = self.alunos['nota_estimada'].clip(0, 500)
        
        self.alunos['id_aluno'] = range(len(self.alunos))
        
        # Cria matriz de descritores por aluno
        self.desc_por_aluno = dados_pesos.pivot_table(index='nome_aluno', columns='descritor_saeb', values='acertou', aggfunc='mean').fillna(0)
        self.desc_por_aluno = self.desc_por_aluno.reset_index()
        self.desc_por_aluno = self.desc_por_aluno.merge(self.alunos[['nome', 'id_aluno']], left_on='nome_aluno', right_on='nome')
        self.desc_por_aluno.set_index('id_aluno', inplace=True)
        self.desc_por_aluno.drop(columns=['nome_aluno', 'nome'], inplace=True, errors='ignore')

    def treinar_modelos_saeb(self):
        # Verifica se há dados mínimos
        if len(self.alunos) < 10:
            self.modelo_nota = None
            self.explainer_shap = None
            self.janela.after(0, lambda: self.lbl_status.config(text="⚠️ Poucos alunos para IA (Mín. 10).", fg="orange"))
            return

        try:
            # Preparação dos dados (X e y)
            X = self.desc_por_aluno.copy()
            y = self.alunos.set_index('id_aluno').loc[X.index, 'nota_estimada']
            
            # Remove colunas sem variância
            X = X.loc[:, (X != X.iloc[0]).any()]
            self.features_treinamento = X.columns.tolist()
            
            n_alunos = len(X)

            # ==============================================================================
            # DEFINIÇÃO DE HIPERPARÂMETROS (AJUSTE FINO PARA PEQUENOS DATASETS)
            # ==============================================================================
            # Regra para 57 alunos: Queremos folhas com pelo menos ~15 alunos.
            # Lógica: Mínimo absoluto 10, ideal 25% da turma, teto 30.
            min_child_dinamico = max(10, min(30, int(n_alunos * 0.25)))

            params_single = {
                'n_estimators': 500,        # Alto + Early Stopping = Segurança
                'max_depth': 2,             # MUDANÇA: Profundidade 2 é ideal para <100 amostras
                'num_leaves': 4,            # MUDANÇA: Conservador (2^2 = 4)
                'learning_rate': 0.05,      # Mantém aprendizado lento
                'min_child_samples': min_child_dinamico, 
                
                # Regularização (Forte, conforme sugestão)
                'reg_alpha': 1.0,           # L1
                'reg_lambda': 15.0,         # L2 (Bem alto para evitar pesos extremos)
                'min_split_gain': 0.05,     # Aumentei um pouco para ignorar ganhos marginais
                
                # Subamostragem (Bagging e Feature Fraction) - CRÍTICO PARA N PEQUENO
                'colsample_bytree': 0.8,    # Usa 80% dos descritores por árvore
                'subsample': 0.8,           # MUDANÇA: Usa 80% dos alunos por rodada (Bagging)
                'subsample_freq': 1,        # MUDANÇA: Reembaralha os alunos a cada iteração
                
                'n_jobs': 1,
                'random_state': 42,
                'verbosity': -1
            }

            self.janela.after(0, lambda: self.lbl_status.config(text="🔄 Validando Modelo (Cross-Validation)...", fg="blue"))
            
            # Instancia modelo base para validação cruzada
            lgbm_cv = LGBMRegressor(**params_single)
            
            # ADICIONADO: medir tempo do CV (relatório da tese)
            t_cv_inicio = time.time()
            # Validação Cruzada
            cv_scores_r2 = cross_val_score(lgbm_cv, X, y, cv=5, scoring='r2', n_jobs=1)
            self.tempo_cv = time.time() - t_cv_inicio
            r2 = cv_scores_r2.mean()
            self.cv_scores = cv_scores_r2
            
            logging.info(f"Métricas LightGBM (CV) -> R2 Médio: {r2:.4f}")

            # ==============================================================================
            # TREINAMENTO FINAL COM EARLY STOPPING
            # ==============================================================================
            self.historico_lgbm = {}
            
            # Split para validação do Early Stopping
            # Com 57 alunos, o split 80/20 deixa ~11 alunos na validação.
            # É pouco, mas necessário para o Early Stopping funcionar.
            # A regularização forte configurada acima mitiga a instabilidade.
            if n_alunos >= 20:
                X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.2, random_state=42)
                eval_set = [(X_val, y_val)]
            else:
                X_train, y_train = X, y
                eval_set = [(X, y)]

            # Callback visual
            def tk_progress_callback(env):
                if env.iteration % 10 == 0:
                    try:
                        if env.evaluation_result_list:
                            erro = env.evaluation_result_list[0][2]
                            msg = f"🚀 Treinando IA... Iter: {env.iteration} | RMSE: {erro:.2f}"
                        else:
                            msg = f"🚀 Treinando IA... Iter: {env.iteration}"
                        self.janela.after(0, lambda: self.lbl_status.config(text=msg, fg="blue"))
                    except:
                        pass

            # Treino
            lgbm_model = LGBMRegressor(**params_single)

            # ADICIONADO: medir tempo do treino final (relatório da tese)
            t_fit_inicio = time.time()
            lgbm_model.fit(
                X_train, y_train,
                eval_set=eval_set,
                eval_metric='rmse',
                callbacks=[
                    lgb.early_stopping(stopping_rounds=40, verbose=False), # Aumentei p/ 40 pela LR baixa
                    lgb.record_evaluation(self.historico_lgbm),
                    tk_progress_callback
                ]
            )
            self.tempo_fit = time.time() - t_fit_inicio

            # ADICIONADO: guardar hiperparâmetros e tamanho do dataset (relatório da tese)
            self.params_usados = dict(params_single)
            self.n_alunos_treino = n_alunos
            self.n_descritores_treino = len(self.features_treinamento)

            # Importância e SHAP
            imp = lgbm_model.feature_importances_
            if imp.sum() > 0:
                imp = (imp / imp.sum()) * 100
            
            self.importancia = pd.DataFrame({
                'descritor': X.columns,
                'impacto': imp
            }).sort_values('impacto', ascending=False)

            self.modelo_nota = lgbm_model
            self.explainer_shap = shap.TreeExplainer(lgbm_model)
            self.shap_values_global = self.explainer_shap.shap_values(X)
            
            logging.info(f"Treinamento finalizado. Melhor iteração: {lgbm_model.best_iteration_}")

        except Exception as e:
            logging.error(f"Erro LightGBM: {e}", exc_info=True)
            self.modelo_nota = None
            self.janela.after(0, lambda: self.lbl_status.config(text="❌ Erro no treinamento da IA.", fg="red"))

    def detectar_padroes_desempenho(self):
        def classificar(nota):
            for nivel, (min_n, max_n) in DadosPedagogicos.NIVEIS_PROFICIENCIA_INEP.items():
                if min_n <= nota < max_n: return nivel
            return "Nível 10"
        self.alunos['nivel'] = self.alunos['nota_estimada'].apply(classificar)

    def agrupar_para_intervencao_inep(self):
        def get_grupo(nota):
            if nota < 250: return "🔴 Recomposição Intensiva"
            elif nota < 300: return "🟡 Recomposição Regular"
            elif nota < 350: return "🟢 Consolidação"
            elif nota < 400: return "🔵 Aprofundamento"
            else: return "🟣 Excelência"
        self.alunos['grupo_intervencao_nome'] = self.alunos['nota_estimada'].apply(get_grupo)

    def analisar_descritores_saeb(self):
        self.analise_descritores = {}
        if self.desc_por_aluno is None: return
        for desc in self.desc_por_aluno.columns:
            media = self.desc_por_aluno[desc].mean() * 100
            status = "Consolidado" if media >= 70 else "Em desenvolvimento" if media >= 50 else "Em risco"
            self.analise_descritores[desc] = {
                'taxa_media': media,
                'dominio': status,
                'descricao': DadosPedagogicos.DESCRITORES_MATEMATICA.get(desc, 'Sem descrição')
            }

    def agrupar_alunos_kmeans(self):
        if len(self.alunos) < 5:
            self.perfis_kmeans = None
            return
        try:
            X = self.desc_por_aluno
            k = min(6, len(self.alunos) // 2)
            kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
            clusters = kmeans.fit_predict(X)
            self.alunos['perfil_kmeans'] = self.alunos['id_aluno'].map(dict(zip(X.index, clusters)))
            self.perfis_kmeans = {}
            for i in range(k):
                indices = X.index[clusters == i]
                centroide = X.loc[indices].mean()
                self.perfis_kmeans[i] = {
                    'fracos': centroide.nsmallest(5),
                    'fortes': centroide.nlargest(5),
                    'n_alunos': len(indices)
                }
        except Exception as e:
            logging.error(f"Erro no KMeans: {e}")
            self.perfis_kmeans = None

    def exibir_analise_geral_enriquecida(self):
        txt = self.txt_analise
        txt.delete(1.0, tk.END)
        
        # --- CABEÇALHO COM ESTATÍSTICAS ---
        txt.insert(tk.END, "📊 RELATÓRIO GERAL DE PROFICIÊNCIA SAEB/INEP\n" + "="*60 + "\n\n")
        txt.insert(tk.END, f"• Total de Alunos: {len(self.alunos)}\n")
        txt.insert(tk.END, f"• Média SAEB Estimada: {self.alunos['nota_estimada'].mean():.1f} pontos\n")
        txt.insert(tk.END, f"• Taxa Média de Acerto: {self.alunos['taxa_acerto'].mean():.1f}%\n\n")
        
        # --- NOVO: GUIA PEDAGÓGICO ---
        guia = (
            "📘 GUIA DE LEITURA: O QUE SIGNIFICA O 'PERFIL'?\n"
            "------------------------------------------------------------\n"
            "O Perfil indica o 'degrau' da escada do conhecimento onde o aluno parou.\n"
            "A escala SAEB é CUMULATIVA, ou seja:\n\n"
            "1. ESCADA DO SABER: Entende-se que um aluno no Nível 5 já domina\n"
            "   também o que é pedido nos níveis anteriores (1, 2, 3 e 4).\n\n"
            "2. O PERFIL DESCREVE A FRONTEIRA: O texto descreve a habilidade\n"
            "   mais complexa que aquele grupo de alunos já consegue realizar.\n\n"
            "3. COMO ATUAR:\n"
            "   🔴 Abaixo do Nível 1: Precisam de reforço na base (operações fundamentais).\n"
            "   🟡 Níveis Intermediários: Precisam avançar da prática para a abstração.\n"
            "   🟢 Nível 10: Dominam tudo. Precisam de desafios extras para não desmotivar.\n"
            "------------------------------------------------------------\n\n"
        )
        txt.insert(tk.END, guia)
        
        txt.insert(tk.END, "🎯 DISTRIBUIÇÃO POR NÍVEIS\n" + "-"*60 + "\n")
        
        ordem_niveis = list(DadosPedagogicos.NIVEIS_PROFICIENCIA_INEP.keys())
        
        for nivel in ordem_niveis:
            # Filtra apenas os alunos deste nível
            sub_df = self.alunos[self.alunos['nivel'] == nivel]
            qtd = len(sub_df)
            
            if qtd > 0:
                pct = (qtd / len(self.alunos)) * 100
                info = DadosPedagogicos.DESCRICOES_PROFICIENCIA_INEP.get(nivel, {})
                
                # Cabeçalho do Nível
                txt.insert(tk.END, f"\n📌 {nivel.upper()} ({info.get('faixa', (0,0))[0]}-{info.get('faixa', (0,0))[1]} pts)\n")
                txt.insert(tk.END, f"   👥 {qtd} alunos ({pct:.1f}%)\n")
                
                # AQUI ESTÁ O CAMPO PERFIL QUE O PROFESSOR VAI LER
                txt.insert(tk.END, f"   📖 Perfil (O que já sabem): {info.get('descricao_geral', '')}\n")
                
                # --- LISTAGEM DE NOMES ---
                txt.insert(tk.END, "   📝 Lista de Alunos:\n")
                
                # Ordenar por nome para facilitar a busca
                lista_alunos = sub_df.sort_values('nome')[['nome', 'nota_estimada']]
                
                for _, row in lista_alunos.iterrows():
                    # Exibe: Nome (Nota)
                    txt.insert(tk.END, f"      • {row['nome']} ({row['nota_estimada']:.0f})\n")
                
                # Linha separadora suave
                txt.insert(tk.END, "\n   " + "."*40 + "\n")

    def exibir_previsoes(self):
        txt = self.txt_ia
        txt.delete(1.0, tk.END)
        
        if self.modelo_nota is None:
            txt.insert(tk.END, "⚠️ Modelo de IA não treinado (dados insuficientes).\n")
            return
        
        # --- GRÁFICO ASCII DA CONVERGÊNCIA ---
        if hasattr(self, 'historico_lgbm') and self.historico_lgbm:
            txt.insert(tk.END, "📉 DINÂMICA DE APRENDIZADO (CONVERGÊNCIA)\n" + "="*60 + "\n")
            try:
                # CORREÇÃO: lgb.record_evaluation salva sob a chave do eval_set, que é 'valid_0'
                # quando há split treino/validação. A chave 'training' não existe nesse caso.
                # Localiza dinamicamente a primeira chave disponível para robustez.
                chave_eval = next(iter(self.historico_lgbm.keys()))
                rmse_history = self.historico_lgbm[chave_eval]['rmse']
                inicio = rmse_history[0]
                fim = rmse_history[-1]
                melhoria = inicio - fim
                
                txt.insert(tk.END, f"• Erro Inicial: {inicio:.2f}\n")
                txt.insert(tk.END, f"• Erro Final:   {fim:.2f}\n")
                txt.insert(tk.END, f"• Otimização:   O modelo reduziu o erro em {melhoria:.2f} pontos.\n\n")
                
                txt.insert(tk.END, "Evolução do Erro (a cada 10% do treino):\n")
                passo = max(1, len(rmse_history) // 10)
                for i in range(0, len(rmse_history), passo):
                    val = rmse_history[i]
                    bar_len = int((val / inicio) * 30) 
                    txt.insert(tk.END, f"Iter {i:03d}: {'█' * bar_len} ({val:.2f})\n")
                txt.insert(tk.END, "\n")
            except Exception as e:
                txt.insert(tk.END, f"(Erro ao plotar histórico: {e})\n")

        # --- LISTA DE IMPORTÂNCIA LIMPA ---
        txt.insert(tk.END, "🤖 ANÁLISE DE IMPORTÂNCIA (MODELO: LightGBM)\n" + "="*60 + "\n")
        txt.insert(tk.END, "Descritores mais determinantes para a nota:\n\n")
        
        for k, (idx, row) in enumerate(self.importancia.head(10).iterrows()):
            pct_val = row['impacto']
            
            barra = "█" * int(pct_val / 5) 
            
            desc_codigo = row['descritor']
            desc_texto = DadosPedagogicos.DESCRITORES_MATEMATICA.get(desc_codigo, '')
            dados_bncc = DadosPedagogicos.MAPEAMENTO_SAEB_BNCC.get(desc_codigo, {})
            codigos_bncc = ", ".join(dados_bncc.get('habilidades', ['-']))
            eixo_bncc = dados_bncc.get('eixo', '')
            
            # Exibição simplificada sem referências a outros modelos
            txt.insert(tk.END, f"{k+1}. {desc_codigo} (Impacto: {pct_val:.1f}%) {barra}\n")
            txt.insert(tk.END, f"   📖 {desc_texto}\n")
            
            if eixo_bncc:
                txt.insert(tk.END, f"   🔗 BNCC: {codigos_bncc} ({eixo_bncc})\n")
            else:
                txt.insert(tk.END, f"   🔗 BNCC: {codigos_bncc}\n")
            
            txt.insert(tk.END, "\n")
            
        if self.cv_scores is not None:
            # CORREÇÃO: "Confiabilidade" é termo impreciso; R² mede ajuste, não confiabilidade.
            txt.insert(tk.END, f"\nℹ️ Ajuste do Modelo LightGBM (R² em validação cruzada de 5 folds sobre estudantes): {self.cv_scores.mean():.4f}\n")
            txt.insert(tk.END, f"   • R² por fold: {', '.join([f'{s:.4f}' for s in self.cv_scores])}\n")
            txt.insert(tk.END, f"   • Desvio-padrão entre folds: {self.cv_scores.std():.4f}\n")
            if hasattr(self, 'modelo_nota') and self.modelo_nota is not None and hasattr(self.modelo_nota, 'best_iteration_'):
                bi = self.modelo_nota.best_iteration_
                if bi is not None:
                    txt.insert(tk.END, f"   • best_iteration_ (parada por early stopping): {bi} árvores\n")

    def exibir_perfis_aprendizagem(self):
        txt = self.txt_perfis
        txt.delete(1.0, tk.END)
        
        if not self.perfis_kmeans:
            txt.insert(tk.END, "⚠️ Clusterização não disponível (poucos alunos para agrupar).")
            return

        # ======================================================================
        # GUIA PEDAGÓGICO DE CLUSTERS (INTELIGÊNCIA ARTIFICIAL)
        # ======================================================================
        guia = (
            "🧠 GUIA DE LEITURA: O QUE SÃO ESTES PERFIS (CLUSTERS)?\n"
            "============================================================\n"
            "A Inteligência Artificial analisou as respostas de cada aluno e os\n"
            "agroupou por SEMELHANÇA DE COMPORTAMENTO.\n\n"
            "1. NÃO É SÓ NOTA: Diferente dos níveis SAEB (que medem a altura da nota),\n"
            "   estes perfis agrupam alunos que 'tropeçam nas mesmas pedras'.\n\n"
            "2. COMO USAR EM SALA (ROTAÇÃO POR ESTAÇÕES):\n"
            "   Cada perfil (A, B, C...) representa um grupo com necessidades idênticas.\n"
            "   Ex's.: • Se o Perfil A erra Geometria, dê atividades com visualização espacial.\n"
            "          • Se o Perfil B erra Interpretação de Texto, trabalhe leitura de enunciados.\n\n"
            "💡 DICA: Use esta lista para separar a turma em grupos de trabalho focados.\n"
            "============================================================\n\n"
        )
        txt.insert(tk.END, guia)
            
        for pid in sorted(self.perfis_kmeans.keys()):
            dados = self.perfis_kmeans[pid]
            
            # --- TÍTULO DO PERFIL ---
            nome_perfil = chr(65+pid) # A, B, C...
            txt.insert(tk.END, f"🧩 PERFIL {nome_perfil} - {dados['n_alunos']} Alunos (Características Comuns)\n" + "="*60 + "\n")
            
            # --- SEÇÃO 1: MAIORES DIFICULDADES ---
            txt.insert(tk.END, "🚨 ONDE ELES TRAVAM (Foco da Intervenção):\n")
            for d, val in dados['fracos'].items():
                desc_texto = DadosPedagogicos.DESCRITORES_MATEMATICA.get(d, 'Sem descrição')
                bncc_info = DadosPedagogicos.MAPEAMENTO_SAEB_BNCC.get(d, {})
                bncc_hab = ", ".join(bncc_info.get('habilidades', ['-']))
                bncc_eixo = bncc_info.get('eixo', '')
                
                txt.insert(tk.END, f"   🔻 {d} ({val*100:.0f}% de acerto): {desc_texto}\n")
                if bncc_eixo:
                    txt.insert(tk.END, f"      🔗 BNCC: {bncc_hab} ({bncc_eixo})\n")
                else:
                    txt.insert(tk.END, f"      🔗 BNCC: {bncc_hab}\n")
                txt.insert(tk.END, "\n")

            # --- SEÇÃO 2: PONTOS FORTES ---
            txt.insert(tk.END, "✅ O QUE JÁ DOMINAM (Ponto de partida):\n")
            for d, val in dados['fortes'].items():
                desc_texto = DadosPedagogicos.DESCRITORES_MATEMATICA.get(d, 'Sem descrição')
                bncc_info = DadosPedagogicos.MAPEAMENTO_SAEB_BNCC.get(d, {})
                bncc_hab = ", ".join(bncc_info.get('habilidades', ['-']))
                bncc_eixo = bncc_info.get('eixo', '')
                
                txt.insert(tk.END, f"   ❇️ {d} ({val*100:.0f}% de acerto): {desc_texto}\n")
                if bncc_eixo:
                    txt.insert(tk.END, f"      🔗 BNCC: {bncc_hab} ({bncc_eixo})\n")
                else:
                    txt.insert(tk.END, f"      🔗 BNCC: {bncc_hab}\n")
                txt.insert(tk.END, "\n")

            # --- SEÇÃO 3: LISTA DE ALUNOS ---
            alunos_no_grupo = self.alunos[self.alunos['perfil_kmeans'] == pid]['nome'].tolist()
            alunos_no_grupo.sort()
            
            txt.insert(tk.END, "👥 ALUNOS DESTE PERFIL:\n")
            if not alunos_no_grupo:
                txt.insert(tk.END, "   (Nenhum aluno classificado neste perfil)\n")
            else:
                for nome in alunos_no_grupo:
                    txt.insert(tk.END, f"   • {nome}\n")
            
            txt.insert(tk.END, "\n" + "="*60 + "\n\n")

    def exibir_grupos_intervencao_detalhados(self):
        txt = self.txt_grupos
        txt.delete(1.0, tk.END)
        txt.insert(tk.END, "👥 GRUPOS DE INTERVENÇÃO PEDAGÓGICA\n" + "="*60 + "\n")
        
        # --- CORREÇÃO DE ORDENAÇÃO ---
        # Definimos a ordem lógica pedagógica (do menor para o maior desempenho)
        ordem_hierarquica = [
            "🔴 Recomposição Intensiva",
            "🟡 Recomposição Regular",
            "🟢 Consolidação",
            "🔵 Aprofundamento",
            "🟣 Excelência"
        ]
        
        # Filtramos apenas os grupos que existem na turma atual
        grupos_existentes = set(self.alunos['grupo_intervencao_nome'].unique())
        
        # Cria a lista final baseada na ordem hierárquica, ignorando grupos vazios
        grupos_ordenados = [g for g in ordem_hierarquica if g in grupos_existentes]
        
        for g in grupos_ordenados:
            sub = self.alunos[self.alunos['grupo_intervencao_nome'] == g]
            media_grupo = sub['nota_estimada'].mean()
            
            txt.insert(tk.END, f"\n{g} - {len(sub)} Alunos\n")
            txt.insert(tk.END, f"📊 Média do Grupo: {media_grupo:.0f} pontos\n")
            txt.insert(tk.END, "-"*40 + "\n")
            txt.insert(tk.END, "👤 ALUNOS:\n")
            
            # Ordena os alunos dentro do grupo pela nota (do menor para o maior)
            for _, al in sub.sort_values('nota_estimada').iterrows():
                txt.insert(tk.END, f"   • {al['nome']} ({al['nota_estimada']:.0f})\n")
            
            txt.insert(tk.END, "\n" + "="*60 + "\n")

    def exibir_analise_descritores(self):
        txt = self.txt_descritores
        txt.delete(1.0, tk.END)
        
        if not self.analise_descritores: 
            txt.insert(tk.END, "⚠️ Nenhum dado disponível para análise.")
            return

        # Ordenar: Primeiro os que tem menor taxa de acerto (as maiores dificuldades)
        ordenado = sorted(self.analise_descritores.items(), key=lambda x: x[1]['taxa_media'])

        # --- NOVO: PLANO DE AULA AUTOMÁTICO ---
        top_3_criticos = [d[0] for d in ordenado[:3] if d[1]['taxa_media'] < 60]
        
        cabecalho = (
            "📘 GUIA DE LEITURA E AÇÃO PARA O PROFESSOR\n"
            "============================================================\n"
        )
        
        if top_3_criticos:
            sugestao = ", ".join(top_3_criticos)
            alerta_plano = (
                f"🚨 SUGESTÃO DE PLANO DE AULA (URGENTE):\n"
                f"Professor, os descritores [{sugestao}] tiveram desempenho crítico.\n"
                f"Recomenda-se iniciar a próxima aula revisando estes temas, pois\n"
                f"a maior parte da turma não os compreendeu.\n"
                f"============================================================\n\n"
            )
            cabecalho += alerta_plano
        else:
            cabecalho += "✅ A turma apresenta bom desempenho geral. Focar em aprofundamento.\n============================================================\n\n"

        cabecalho += (
            "LEGENDA DAS CORES:\n"
            "❌ EM RISCO (< 50%) | ⚠️ EM DESENVOLVIMENTO (50-70%) | ✅ CONSOLIDADO (> 70%)\n"
            "------------------------------------------------------------\n"
            "📋 LISTA COMPLETA DE HABILIDADES (Do Pior para o Melhor):\n"
            "------------------------------------------------------------\n"
        )
        txt.insert(tk.END, cabecalho)

        for desc, info in ordenado:
            media = info['taxa_media']
            
            if media < 50:
                icone = "❌"
                situacao = "Em risco (Reensinar)"
            elif media < 70:
                icone = "⚠️"
                situacao = "Em desenvolvimento (Revisar)"
            else:
                icone = "✅"
                situacao = "Consolidado (Avançar)"
            
            texto_extra = ""
            if media == 0: texto_extra = " (Nenhum acerto)"
            elif media == 100: texto_extra = " (Todos acertaram!)"
            
            txt.insert(tk.END, f"{icone} {desc}: {media:.1f}%{texto_extra} - {situacao}\n")
            
            descricao = info['descricao']
            txt.insert(tk.END, f"   📖 Habilidade: {descricao}\n\n")

    def criar_graficos_expandidos(self):
        for widget in self.frame_graficos.winfo_children(): widget.destroy()
        plt.close('all')
        
        # Cria figura com grid 2x2
        fig = plt.figure(figsize=(14, 8), dpi=100)
        gs = fig.add_gridspec(2, 2, wspace=0.3, hspace=0.4) 

        # --- 1. RADAR DE COMPETÊNCIAS (BNCC) ---
        ax1 = fig.add_subplot(gs[0, 0], polar=True)
        if self.analise_descritores:
            # Agrupar médias por eixo
            eixos_bncc = {}
            for desc, dados in self.analise_descritores.items():
                eixo = DadosPedagogicos.MAPEAMENTO_SAEB_BNCC.get(desc, {}).get('eixo', 'Outros')
                if eixo not in eixos_bncc: eixos_bncc[eixo] = []
                eixos_bncc[eixo].append(dados['taxa_media'])
            
            categorias = list(eixos_bncc.keys())
            valores = [np.mean(v) for v in eixos_bncc.values()]
            
            # Fechar o ciclo do radar
            valores += valores[:1]
            angulos = [n / float(len(categorias)) * 2 * np.pi for n in range(len(categorias))]
            angulos += angulos[:1]
            
            ax1.plot(angulos, valores, color='#FF9800', linewidth=2, linestyle='solid')
            ax1.fill(angulos, valores, color='#FF9800', alpha=0.25)
            ax1.set_xticks(angulos[:-1])
            ax1.set_xticklabels(categorias, size=8)
            ax1.set_title('Competências por Eixo (BNCC)', pad=20)
            ax1.set_ylim(0, 100)

        # --- 2. NÍVEIS DE PROFICIÊNCIA (BARRAS) - Mantido ---
        ax2 = fig.add_subplot(gs[0, 1])
        if self.alunos is not None and not self.alunos.empty:
            contagem = self.alunos['nivel'].value_counts().sort_index()
            # Cores para os níveis (0 a 8+)
            cores_niveis = plt.cm.RdYlGn(np.linspace(0, 1, len(contagem)))
            ax2.barh(contagem.index, contagem.values, color=cores_niveis, edgecolor='black', alpha=0.8)
            ax2.set_title('Distribuição por Nível de Proficiência')
            for i, v in enumerate(contagem.values):
                ax2.text(v + 0.1, i, str(v), va='center', fontweight='bold')

        # --- 3. TOP 10 MAIORES DIFICULDADES (BARRAS) ---
        ax3 = fig.add_subplot(gs[1, 0])
        if self.analise_descritores:
            # Ordenar por taxa de acerto (menor para maior) -> Pega os 10 piores
            ordenado = sorted(self.analise_descritores.items(), key=lambda x: x[1]['taxa_media'])[:10]
            descritores = [x[0] for x in ordenado]
            taxas = [x[1]['taxa_media'] for x in ordenado]
            
            ax3.barh(descritores, taxas, color='#e74c3c', edgecolor='black', alpha=0.7)
            ax3.set_title('Top 10 Maiores Dificuldades (Menor Acerto)', pad=15)
            ax3.text(0.5, 1.01, "O que a turma errou (O Passado)", transform=ax3.transAxes, ha='center', fontsize=8, color='gray')
            ax3.set_xlim(0, 100)
            ax3.grid(axis='x', linestyle='--', alpha=0.5)
            
        # --- 4. BOXPLOT DE DESIGUALDADE (NOTAS) ---
        ax4 = fig.add_subplot(gs[1, 1])
        if self.alunos is not None and not self.alunos.empty:
            notas = self.alunos['nota_estimada']
            ax4.boxplot(notas, vert=False, patch_artist=True, 
                       boxprops=dict(facecolor='#3498db', alpha=0.6),
                       medianprops=dict(color='red', linewidth=2))
            ax4.set_title('Dispersão das Notas (Desigualdade)', pad=15)
            ax4.text(0.5, 1.01, "Distribuição da Turma (Quartis)", transform=ax4.transAxes, ha='center', fontsize=8, color='gray')
            ax4.set_xlabel('Nota Saeb (0-500)')
            ax4.grid(axis='x', linestyle='--', alpha=0.5)
            
            # Adicionar anotações estatísticas
            q1 = np.percentile(notas, 25)
            q3 = np.percentile(notas, 75)
            mediana = np.median(notas)
            ax4.text(q1, 1.1, f'Q1: {q1:.0f}', ha='center', size=8, color='blue')
            ax4.text(q3, 1.1, f'Q3: {q3:.0f}', ha='center', size=8, color='blue')
            ax4.text(mediana, 0.9, f'Med: {mediana:.0f}', ha='center', size=8, color='red', fontweight='bold')

        plt.tight_layout(pad=3.0)
        canvas = FigureCanvasTkAgg(fig, master=self.frame_graficos)
        canvas.draw()
        toolbar = NavigationToolbar2Tk(canvas, self.frame_graficos)
        toolbar.update()
        canvas.get_tk_widget().pack(fill='both', expand=True)

    # ==============================================================================
    # CORREÇÃO NAS FUNÇÕES SHAP (Usando features salvas)
    # ==============================================================================
    
    def gerar_analise_shap_turma(self):
        """Gera gráfico de barras com Cores Semafóricas (Desempenho)"""
        if self.shap_values_global is None or self.desc_por_aluno is None: return
        
        for widget in self.frame_shap_graficos.winfo_children(): widget.destroy()
            
        # 1. Calcular Impacto (SHAP)
        impacto = np.abs(self.shap_values_global).mean(axis=0)
        
        # 2. Criar DataFrame com Impacto E Taxa de Acerto Real
        df = pd.DataFrame({'desc': self.features_treinamento, 'val': impacto})
        
        # Adicionar coluna de desempenho real da turma (Média de acertos)
        df['acerto_medio'] = df['desc'].apply(lambda d: self.desc_por_aluno[d].mean())
        
        # Pegar os Top 15 mais impactantes
        df = df.sort_values('val', ascending=True).tail(15)
        
        # 3. Definir Cores baseadas no Acerto (Semáforo)
        cores = []
        for taxa in df['acerto_medio']:
            if taxa < 0.50:
                cores.append('#e74c3c') # Vermelho (Crítico - Puxa nota pra baixo)
            elif taxa < 0.70:
                cores.append('#f1c40f') # Amarelo (Atenção)
            else:
                cores.append('#2ecc71') # Verde (Dominado - Puxa nota pra cima)

        plt.close('all')
        fig, ax = plt.subplots(figsize=(12, 7), dpi=100)
        
        # Plotar barras
        barras = ax.barh(df['desc'], df['val'], color=cores, edgecolor='black', alpha=0.9)
        
        # Título mais claro
        ax.set_title('Top 15 Descritores de Maior Peso na Nota Final', fontweight='bold', fontsize=12)
        ax.set_xlabel('Grau de Influência (SHAP)', fontsize=10)
        
        # Valores nas barras
        max_val = df['val'].max()
        for i, (val, taxa) in enumerate(zip(df['val'], df['acerto_medio'])):
            ax.text(val + (max_val*0.01), i, f"{val:.1f}", va='center', fontweight='bold', fontsize=9)
            # Opcional: Mostrar a % de acerto dentro da barra ou ao lado
            # ax.text(max_val*0.02, i, f"Acerto: {taxa*100:.0f}%", va='center', color='white', fontweight='bold', fontsize=8)

        ax.set_xlim(0, max_val * 1.15)
        
        # 4. Criar Legenda Manual para explicar as cores
        import matplotlib.patches as mpatches
        red_patch = mpatches.Patch(color='#e74c3c', label='Puxando nota p/ BAIXO (Acerto < 50%)')
        yellow_patch = mpatches.Patch(color='#f1c40f', label='Influência Mista (Acerto 50-70%)')
        green_patch = mpatches.Patch(color='#2ecc71', label='Puxando nota p/ CIMA (Acerto > 70%)')
        ax.legend(handles=[red_patch, yellow_patch, green_patch], loc='lower right', fontsize=9)

        plt.tight_layout()
        canvas = FigureCanvasTkAgg(fig, master=self.frame_shap_graficos)
        canvas.draw()
        toolbar = NavigationToolbar2Tk(canvas, self.frame_shap_graficos)
        toolbar.update()
        canvas.get_tk_widget().pack(fill='both', expand=True)
        
        # Texto explicativo atualizado
        self.txt_shap_explicacao.delete(1.0, tk.END)
        self.txt_shap_explicacao.insert(tk.END, "COMO LER ESTE GRÁFICO:\n")
        self.txt_shap_explicacao.insert(tk.END, "• O TAMANHO da barra indica a IMPORTÂNCIA do descritor (se ele define quem tira nota alta ou baixa).\n")
        self.txt_shap_explicacao.insert(tk.END, "• A COR indica se a turma está indo BEM ou MAL:\n")
        self.txt_shap_explicacao.insert(tk.END, "  🔴 VERMELHO: Descritor muito importante, mas a turma erra muito (Prioridade Máxima de intervenção!).\n")
        self.txt_shap_explicacao.insert(tk.END, "  🟢 VERDE: Descritor muito importante e a turma domina (Ponto forte que garante a nota).\n")

    def gerar_grafico_individual_radar(self):
        sel = self.listbox_alunos.curselection()
        if not sel: 
            messagebox.showwarning("Aviso", "Selecione um aluno.")
            return
        
        nome = self.listbox_alunos.get(sel[0])
        if "|" in nome: nome = nome.split("|")[0].strip()
        
        # Recupera dados
        aluno_row = self.alunos[self.alunos['nome'] == nome]
        if aluno_row.empty: return
        pid = aluno_row.iloc[0]['id_aluno']
        
        # Eixos BNCC
        eixos = ['Espaço e Forma', 'Grandezas e Medidas', 'Números e Operações', 'Álgebra e Funções', 'Tratamento da Info.']
        labels_curtos = ['Espaço', 'Grandezas', 'Números', 'Álgebra', 'Tratamento']
        
        vals_aluno = []
        vals_turma = []
        
        for e in eixos:
            # Filtra colunas que pertencem a este eixo
            cols = [c for c in self.desc_por_aluno.columns if e in DadosPedagogicos.MAPEAMENTO_SAEB_BNCC.get(c, {}).get('eixo', '')]
            
            if cols:
                # Média do Aluno no eixo
                vals_aluno.append(self.desc_por_aluno.loc[pid, cols].mean() * 100)
                # Média da Turma no eixo
                vals_turma.append(self.desc_por_aluno[cols].mean().mean() * 100)
            else:
                vals_aluno.append(0)
                vals_turma.append(0)

        # Fecha o ciclo do radar (repete o primeiro ponto no final)
        vals_aluno += vals_aluno[:1]
        vals_turma += vals_turma[:1]
        
        # Calcula ângulos
        num_vars = len(labels_curtos)
        angles = np.linspace(0, 2 * np.pi, num_vars, endpoint=False).tolist()
        angles += angles[:1]
        
        # --- CONFIGURAÇÃO VISUAL ---
        janela = tk.Toplevel(self.janela)
        janela.title(f"Radar BNCC: {nome}")
        janela.geometry("700x580")
        
        fig, ax = plt.subplots(figsize=(7, 5.5), subplot_kw=dict(polar=True))
        fig.patch.set_facecolor('white')
        
        # 1. Rotação (Começa no topo, sentido horário)
        ax.set_theta_offset(np.pi / 2)
        ax.set_theta_direction(-1)
        
        # 2. Linhas de Grade suaves
        ax.xaxis.grid(color='#DDDDDD', linestyle='-', linewidth=0.5)
        ax.yaxis.grid(color='#E0E0E0', linestyle='-', linewidth=0.4)
        ax.set_facecolor('#FAFAFA')
        ax.spines['polar'].set_visible(False)
        
        # 3. Labels dos Eixos
        ax.set_xticks(angles[:-1])
        ax.set_xticklabels(labels_curtos, fontsize=9, color='#444444')
        ax.tick_params(axis='x', pad=12)
        
        # 4. Eixo Y (porcentagens)
        ax.set_rlabel_position(30)
        ax.set_ylim(0, 100)
        ax.set_yticks([20, 40, 60, 80, 100])
        ax.set_yticklabels(['20%', '40%', '60%', '80%', ''], color='#AAAAAA', fontsize=7)
        
        # 5. Plotagem dos Dados
        # Turma (laranja tracejado, sem preenchimento)
        ax.plot(angles, vals_turma, color='#FF9800', linewidth=1.5, linestyle='--', label='Média Turma', zorder=2)
        
        # Aluno (azul sólido, preenchimento suave)
        ax.plot(angles, vals_aluno, color='#1976D2', linewidth=2, linestyle='-', label='Aluno', zorder=3)
        ax.fill(angles, vals_aluno, color='#1976D2', alpha=0.08)
        
        # Pontos nos vértices do aluno
        ax.scatter(angles[:-1], vals_aluno[:-1], color='#1976D2', s=25, zorder=4)
        
        # Labels de valor em cada vértice do aluno
        for angle, val in zip(angles[:-1], vals_aluno[:-1]):
            ax.annotate(f'{val:.0f}%', xy=(angle, val), fontsize=7, color='#1565C0',
                       ha='center', va='bottom', textcoords='offset points', xytext=(0, 6))
        
        # 6. Título (fora da área do radar para não sobrepor labels)
        fig.suptitle(f'Domínio por Eixo Cognitivo (BNCC)', fontsize=11, color='#333333', y=0.98)
        fig.text(0.5, 0.93, nome, ha='center', fontsize=9, color='#777777')
        
        # 7. Legenda (abaixo do gráfico)
        ax.legend(loc='lower center', bbox_to_anchor=(0.5, -0.15), ncol=2, fontsize=9, frameon=False)
        
        # Renderização
        fig.subplots_adjust(top=0.85, bottom=0.12)
        canvas = FigureCanvasTkAgg(fig, master=janela)
        canvas.draw()
        canvas.get_tk_widget().pack(fill='both', expand=True)
        
        toolbar = NavigationToolbar2Tk(canvas, janela)
        toolbar.update()

    def preparar_lista_alunos(self):
        self.listbox_alunos.delete(0, tk.END)
        if self.alunos is not None:
            nomes = sorted(self.alunos['nome'].tolist())
            for n in nomes: self.listbox_alunos.insert(tk.END, n)
            self.combo_aluno_shap['values'] = nomes
        
        if self.features_treinamento:
             self.combo_sim_descritor['values'] = sorted(self.features_treinamento)

    def buscar_aluno(self):
        termo = self.entry_busca.get().upper()
        self.listbox_alunos.delete(0, tk.END)
        for nome in self.alunos['nome']:
            if termo in nome: self.listbox_alunos.insert(tk.END, nome)

    def gerar_trilha_individual_expandida(self):
        sel = self.listbox_alunos.curselection()
        if not sel: 
            messagebox.showwarning("Aviso", "Selecione um aluno.")
            return
        
        nome = self.listbox_alunos.get(sel[0])
        if "|" in nome: nome = nome.split("|")[0].strip()
        
        aluno = self.alunos[self.alunos['nome'] == nome].iloc[0]
        pid = aluno['id_aluno']
        nota = aluno['nota_estimada']
        
        # Lista de descritores considerados "Base" (Fundamentais)
        descritores_base = ['D1', 'D2', 'D6', 'D11', 'D14', 'D15', 'D16', 'D34', 'D35']
        
        trilha = f"{'='*70}\n🎯 CAMINHO METODOLÓGICO PERSONALIZADO: {nome}\n"
        trilha += f"📊 Nota SAEB Estimada: {nota:.0f} | Nível: {aluno['nivel']}\n{'='*70}\n\n"
        
        info_nivel = DadosPedagogicos.DESCRICOES_PROFICIENCIA_INEP.get(aluno['nivel'], {})
        trilha += f"1️⃣ ONDE VOCÊ ESTÁ ({aluno['nivel']}):\n   {info_nivel.get('descricao_geral', '')}\n\n"
        
        if pid in self.desc_por_aluno.index:
            desempenho = self.desc_por_aluno.loc[pid]
            # Pega descritores com acerto < 50%
            fracos = desempenho[desempenho < 0.5].index.tolist()
            
            trilha += f"2️⃣ ANÁLISE DE ERROS (Foco Prioritário):\n"
            if not fracos: 
                trilha += "   🎉 Parabéns! O aluno não apresenta lacunas críticas (<50%) nos descritores avaliados.\n"
                trilha += "   Recomendação: Focar em desafios de Nível 9 e 10 e Monitoria.\n"
            else:
                for d in fracos[:10]: # Limita aos 10 piores para não poluir
                    desc_texto = DadosPedagogicos.DESCRITORES_MATEMATICA.get(d, 'Sem descrição')
                    
                    # Lógica Inteligente: Se aluno é Nível Avançado (>300) e erra Base
                    alerta = ""
                    if nota > 300 and d in descritores_base:
                        alerta = " ⚠️ [LACUNA DE BASE]"
                    
                    trilha += f"   📍 {d}{alerta}: {desc_texto}\n"
                    
                if any(d in descritores_base for d in fracos) and nota > 300:
                    trilha += "\n   ⚠️ OBSERVAÇÃO IMPORTANTE:\n"
                    trilha += "   Este aluno possui desempenho avançado, mas errou conteúdos básicos (marcados acima).\n"
                    trilha += "   Isso indica falta de atenção ou conceitos fundamentais esquecidos, não falta de capacidade.\n"
                    
        self.txt_trilha.delete(1.0, tk.END)
        self.txt_trilha.insert(tk.END, trilha)

    def gerar_analise_shap_individual(self):
        nome = self.combo_aluno_shap.get()
        if not nome: return
        if self.explainer_shap is None:
            messagebox.showwarning("Erro", "IA não treinada.")
            return
        
        # Limpa a área do gráfico
        for w in self.frame_shap_graficos.winfo_children(): w.destroy()
        
        # 1. Recuperar dados do aluno
        aluno_id = self.alunos[self.alunos['nome'] == nome].iloc[0]['id_aluno']
        
        # Garante que estamos pegando as colunas certas na ordem certa
        dados_aluno_filtrados = self.desc_por_aluno.loc[[aluno_id], self.features_treinamento]
        
        # Calcula SHAP local
        vals = self.explainer_shap.shap_values(dados_aluno_filtrados)[0]
        
        # Cria DataFrame temporário e ordena
        df = pd.DataFrame({'feat': self.features_treinamento, 'shap': vals})
        df['abs'] = df['shap'].abs()
        df = df.sort_values('abs', ascending=True).tail(10) # Top 10 mais impactantes
        
        # 2. Configuração do Gráfico
        plt.style.use('default')
        fig, ax = plt.subplots(figsize=(10, 6), dpi=100)
        
        # Cores Profissionais: Verde Sucesso (#27ae60) e Vermelho Alerta (#c0392b)
        colors = ['#c0392b' if x < 0 else '#27ae60' for x in df['shap']]
        
        # Plotagem das barras
        bars = ax.barh(range(len(df)), df['shap'], color=colors, edgecolor='none', height=0.7)
        
        # 3. Rótulos (APENAS SIGLAS)
        ax.set_yticks(range(len(df)))
        # Usa negrito e fonte um pouco maior já que o texto é curto
        ax.set_yticklabels(df['feat'], fontsize=11, fontweight='bold', color='#333333')
        
        # 4. Anotações de Valor (Números nas pontas)
        max_v = df['abs'].max()
        margin = max_v * 0.02 # Margem pequena
        
        for i, v in enumerate(df['shap']):
            str_val = f"{v:+.1f}" # Ex: +12.5 ou -5.2
            if v < 0:
                ax.text(v - margin, i, str_val, va='center', ha='right', fontsize=10, fontweight='bold', color='#c0392b')
            else:
                ax.text(v + margin, i, str_val, va='center', ha='left', fontsize=10, fontweight='bold', color='#27ae60')

        # 5. Acabamento Visual Limpo
        ax.axvline(0, color='black', linewidth=0.8, alpha=0.5) # Linha zero
        ax.grid(axis='x', linestyle='--', alpha=0.3) # Grid vertical suave
        
        # Remove bordas desnecessárias (Design limpo)
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
        ax.spines['left'].set_visible(False) 
        
        # Ajuste de limites para os textos não cortarem
        ax.set_xlim(df['shap'].min() * 1.2, df['shap'].max() * 1.2)
        
        ax.set_title(f"Análise de Impacto na Nota: {nome}", fontweight='bold', pad=15)
        ax.set_xlabel("Pontos ganhos ou perdidos (Estimativa)", fontsize=9, color='gray')
        
        plt.tight_layout()
        
        # Renderização no Tkinter
        canvas = FigureCanvasTkAgg(fig, master=self.frame_shap_graficos)
        canvas.draw()
        toolbar = NavigationToolbar2Tk(canvas, self.frame_shap_graficos)
        toolbar.update()
        canvas.get_tk_widget().pack(fill='both', expand=True)
        
        # Texto explicativo
        self.txt_shap_explicacao.delete(1.0, tk.END)
        self.txt_shap_explicacao.insert(tk.END, f"ANÁLISE INDIVIDUAL: {nome}\n")
        self.txt_shap_explicacao.insert(tk.END, "="*50 + "\n")
        self.txt_shap_explicacao.insert(tk.END, "• Barras VERDES: O que o aluno sabe e garantiu pontos.\n")
        self.txt_shap_explicacao.insert(tk.END, "• Barras VERMELHAS: O que o aluno errou e perdeu pontos.\n")

    def gerar_relatorio_pdf(self):
        if self.alunos is None:
            messagebox.showwarning("Aviso", "Processe os dados antes de gerar o PDF.")
            return
            
        arquivo = filedialog.asksaveasfilename(defaultextension=".pdf", filetypes=[("Arquivo PDF", "*.pdf")], title="Salvar Relatório")
        if not arquivo: return
        
        try:
            c = canvas.Canvas(arquivo, pagesize=A4)
            width, height = A4
            
            # --- TÍTULO ---
            c.setFont("Helvetica-Bold", 16)
            c.drawString(2*cm, height - 2*cm, "RELATÓRIO PEDAGÓGICO - SABIÁ+")
            c.setFont("Helvetica", 10)
            c.drawString(2*cm, height - 2.5*cm, f"Gerado em: {datetime.now().strftime('%d/%m/%Y %H:%M')}")
            
            y = height - 4*cm
            
            # --- ESTATÍSTICAS GERAIS ---
            c.setFont("Helvetica-Bold", 12)
            c.drawString(2*cm, y, "1. VISÃO GERAL DA TURMA")
            y -= 0.8*cm
            c.setFont("Helvetica", 10)
            c.drawString(2.5*cm, y, f"• Média da Turma: {self.alunos['nota_estimada'].mean():.1f}")
            y -= 0.5*cm
            c.drawString(2.5*cm, y, f"• Taxa de Acerto: {self.alunos['taxa_acerto'].mean():.1f}%")
            y -= 0.5*cm
            c.drawString(2.5*cm, y, f"• Total de Alunos: {len(self.alunos)}")
            y -= 1.5*cm
            
            # --- TABELA DE ALUNOS ---
            c.setFont("Helvetica-Bold", 12)
            c.drawString(2*cm, y, "2. SITUAÇÃO DOS ALUNOS")
            y -= 1*cm
            
            c.setFont("Helvetica-Bold", 9)
            c.drawString(2*cm, y, "NOME")
            c.drawString(10*cm, y, "NOTA")
            c.drawString(13*cm, y, "NÍVEL")
            c.drawString(16*cm, y, "SITUAÇÃO")
            y -= 0.5*cm
            c.line(2*cm, y+0.2*cm, 19*cm, y+0.2*cm)
            
            c.setFont("Helvetica", 9)
            for _, aluno in self.alunos.sort_values('nome').iterrows():
                if y < 2*cm:
                    c.showPage()
                    c.setFont("Helvetica", 9)
                    y = height - 2*cm
                
                nome = aluno['nome'][:30]
                nota = f"{aluno['nota_estimada']:.0f}"
                nivel = aluno['nivel']
                grupo = aluno['grupo_intervencao_nome'].split(' ')[1] # Pega só o nome (ex: Intensiva)
                
                c.drawString(2*cm, y, nome)
                c.drawString(10*cm, y, nota)
                c.drawString(13*cm, y, nivel)
                c.drawString(16*cm, y, grupo)
                y -= 0.5*cm
                
            c.showPage()
            y = height - 2*cm
            
            # --- PONTOS CRÍTICOS (DESCRITORES) ---
            c.setFont("Helvetica-Bold", 12)
            c.drawString(2*cm, y, "3. MAPA DE FRAGILIDADES (O que a turma errou?)")
            y -= 1*cm
            
            if self.analise_descritores:
                ordenado = sorted(self.analise_descritores.items(), key=lambda x: x[1]['taxa_media'])
                # Pega os 10 piores
                for desc, info in ordenado[:10]:
                    if y < 2*cm:
                        c.showPage()
                        c.setFont("Helvetica", 9)
                        y = height - 2*cm
                        
                    media = info['taxa_media']
                    descricao = info['descricao'][:80] + "..." if len(info['descricao']) > 80 else info['descricao']
                    
                    if media < 50: cor = colors.red
                    elif media < 70: cor = colors.orange
                    else: cor = colors.green
                    
                    c.setFillColor(cor)
                    c.setFont("Helvetica-Bold", 10)
                    c.drawString(2*cm, y, f"{desc} ({media:.0f}%)")
                    c.setFillColor(colors.black)
                    c.setFont("Helvetica", 9)
                    c.drawString(4.5*cm, y, descricao)
                    y -= 0.6*cm
            
            c.save()
            messagebox.showinfo("Sucesso", f"Relatório salvo em:\n{arquivo}")
            
        except Exception as e:
            logging.error(f"Erro ao gerar PDF: {e}")
            messagebox.showerror("Erro", f"Falha ao gerar PDF: {e}")

    # ==============================================================================
    # ADICIONADO PARA A TESE — EXPORTAÇÃO AUTOMÁTICA DE RELATÓRIO TÉCNICO EM .TXT
    # ==============================================================================
    def exportar_relatorio_tese(self):
        """
        Gera arquivo .txt em pasta dedicada (relatorios_tese/) com todos os dados
        técnicos necessários para a redação da tese de doutorado:
          - R² médio e por fold (validação cruzada de 5 folds sobre estudantes)
          - best_iteration_ do LightGBM (parada por early stopping)
          - Hiperparâmetros efetivamente usados
          - Importância de TODOS os descritores (ordenada)
          - Tempos de execução (CV e treinamento final)
          - Informações sobre dataset (N alunos, N descritores, descritores usados)
          - Métricas de SHAP agregadas
        O arquivo é nomeado conforme o identificador do simulado preenchido pelo
        usuário na aba 'Carregar Dados', acrescido de timestamp.
        Falhas na exportação não interrompem o fluxo normal do sistema.
        """
        try:
            # CORREÇÃO: criar a pasta SEMPRE ao lado do script .py, não no
            # diretório de trabalho do Python (que varia conforme onde foi executado).
            try:
                import sys
                if getattr(sys, 'frozen', False):
                    # Executável (PyInstaller --onefile): __file__ aponta para uma
                    # pasta temporária apagada ao fechar; usa a pasta do .exe.
                    base_dir = os.path.dirname(os.path.abspath(sys.executable))
                else:
                    base_dir = os.path.dirname(os.path.abspath(__file__))
            except NameError:
                # Caso __file__ não esteja definido (ex.: execução interativa)
                base_dir = os.getcwd()
            pasta = os.path.join(base_dir, "relatorios_tese")
            if not os.path.exists(pasta):
                os.makedirs(pasta)
            print(f"[SABIÁ+] Pasta de relatórios da tese: {pasta}")

            # Identificador do simulado (preenchido pelo usuário)
            try:
                id_simulado = self.entry_id_simulado.get().strip()
                if not id_simulado:
                    id_simulado = "simulado_sem_id"
                # Sanitiza o identificador (remove caracteres problemáticos)
                id_simulado = "".join(c if c.isalnum() or c in ('-', '_') else '_' for c in id_simulado)
            except Exception:
                id_simulado = "simulado_sem_id"

            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            nome_arquivo = f"relatorio_tese_{id_simulado}_{timestamp}.txt"
            caminho = os.path.join(pasta, nome_arquivo)

            linhas = []
            linhas.append("=" * 70)
            linhas.append("RELATÓRIO TÉCNICO PARA A TESE DE DOUTORADO — SABIÁ+")
            linhas.append("=" * 70)
            linhas.append(f"Identificador:     {id_simulado}")
            linhas.append(f"Gerado em:         {datetime.now().strftime('%d/%m/%Y %H:%M:%S')}")
            if self.db_path:
                linhas.append(f"Banco de dados:    {os.path.basename(self.db_path)}")
            linhas.append("")

            # ---- DATASET ----
            linhas.append("-" * 70)
            linhas.append("1. CARACTERIZAÇÃO DO DATASET")
            linhas.append("-" * 70)
            if self.alunos is not None:
                linhas.append(f"N estudantes (com dados):              {len(self.alunos)}")
            if hasattr(self, 'n_alunos_treino'):
                linhas.append(f"N estudantes usados no treinamento:    {self.n_alunos_treino}")
            if hasattr(self, 'n_descritores_treino'):
                linhas.append(f"N descritores usados no treinamento:   {self.n_descritores_treino}")
            if self.features_treinamento:
                linhas.append(f"Descritores (após filtro de variância): {', '.join(self.features_treinamento)}")
                # Listar descritores que foram REMOVIDOS por falta de variância
                if self.desc_por_aluno is not None:
                    todos = set(self.desc_por_aluno.columns)
                    usados = set(self.features_treinamento)
                    removidos = sorted(todos - usados)
                    if removidos:
                        linhas.append(f"Descritores removidos (sem variância):   {', '.join(removidos)}")
            linhas.append("")

            # ---- AJUSTE DO MODELO ----
            linhas.append("-" * 70)
            linhas.append("2. AJUSTE DO MODELO LIGHTGBM (VALIDAÇÃO CRUZADA)")
            linhas.append("-" * 70)
            linhas.append("Estratégia: 5-fold cross-validation sobre os ESTUDANTES (linhas da matriz X).")
            linhas.append("Em cada fold: ~80% dos estudantes para treino, ~20% para teste.")
            linhas.append("")
            if self.cv_scores is not None:
                linhas.append(f"R² médio:              {self.cv_scores.mean():.4f}")
                linhas.append(f"R² desvio-padrão:      {self.cv_scores.std():.4f}")
                linhas.append("R² por fold:")
                for i, s in enumerate(self.cv_scores, 1):
                    linhas.append(f"  Fold {i}: {s:.4f}")
            else:
                linhas.append("(cv_scores não disponível)")
            linhas.append("")

            # ---- TREINAMENTO FINAL ----
            linhas.append("-" * 70)
            linhas.append("3. TREINAMENTO FINAL COM EARLY STOPPING")
            linhas.append("-" * 70)
            if self.modelo_nota is not None:
                bi = getattr(self.modelo_nota, 'best_iteration_', None)
                if bi is not None:
                    linhas.append(f"best_iteration_ (parada por early stopping): {bi} árvores")
                else:
                    linhas.append("best_iteration_ não disponível.")
                # Histórico de RMSE
                if hasattr(self, 'historico_lgbm') and self.historico_lgbm:
                    try:
                        chave_eval = next(iter(self.historico_lgbm.keys()))
                        rmse_history = self.historico_lgbm[chave_eval]['rmse']
                        linhas.append(f"Chave do eval_set no histórico: '{chave_eval}'")
                        linhas.append(f"Iterações registradas:          {len(rmse_history)}")
                        linhas.append(f"RMSE inicial:                   {rmse_history[0]:.4f}")
                        linhas.append(f"RMSE final:                     {rmse_history[-1]:.4f}")
                        linhas.append(f"RMSE mínimo no histórico:       {min(rmse_history):.4f}")
                    except Exception as e:
                        linhas.append(f"(erro ao ler histórico de RMSE: {e})")
            linhas.append("")
            if hasattr(self, 'tempo_cv'):
                linhas.append(f"Tempo da validação cruzada (5 folds): {self.tempo_cv:.3f} s")
            if hasattr(self, 'tempo_fit'):
                linhas.append(f"Tempo do treino final com early stopping: {self.tempo_fit:.3f} s")
            linhas.append("")

            # ---- HIPERPARÂMETROS ----
            linhas.append("-" * 70)
            linhas.append("4. HIPERPARÂMETROS EFETIVAMENTE USADOS")
            linhas.append("-" * 70)
            if hasattr(self, 'params_usados') and self.params_usados:
                for k, v in self.params_usados.items():
                    linhas.append(f"  {k}: {v}")
            else:
                linhas.append("(params_usados não disponível)")
            linhas.append("")

            # ---- IMPORTÂNCIA DOS DESCRITORES ----
            linhas.append("-" * 70)
            linhas.append("5. IMPORTÂNCIA DOS DESCRITORES (LightGBM feature_importances_)")
            linhas.append("-" * 70)
            linhas.append("(normalizada para somar 100% — em ordem decrescente)")
            linhas.append("")
            if self.importancia is not None and not self.importancia.empty:
                # Tamanho fixo de campo para alinhamento
                linhas.append(f"{'Posição':<10}{'Descritor':<15}{'Impacto (%)':<15}")
                linhas.append("-" * 40)
                for i, (_, row) in enumerate(self.importancia.iterrows(), 1):
                    linhas.append(f"{i:<10}{row['descritor']:<15}{row['impacto']:<15.4f}")
            else:
                linhas.append("(importância não disponível)")
            linhas.append("")

            # ---- SHAP AGREGADO ----
            linhas.append("-" * 70)
            linhas.append("6. SHAP — IMPACTO MÉDIO ABSOLUTO POR DESCRITOR")
            linhas.append("-" * 70)
            linhas.append("(|SHAP|.mean(axis=0) — em ordem decrescente)")
            linhas.append("")
            if self.shap_values_global is not None and self.features_treinamento:
                try:
                    impacto_shap = np.abs(self.shap_values_global).mean(axis=0)
                    df_shap = pd.DataFrame({
                        'descritor': self.features_treinamento,
                        'impacto_shap_abs_medio': impacto_shap
                    }).sort_values('impacto_shap_abs_medio', ascending=False)
                    linhas.append(f"{'Posição':<10}{'Descritor':<15}{'|SHAP|.mean':<18}")
                    linhas.append("-" * 43)
                    for i, (_, row) in enumerate(df_shap.iterrows(), 1):
                        linhas.append(f"{i:<10}{row['descritor']:<15}{row['impacto_shap_abs_medio']:<18.4f}")
                except Exception as e:
                    linhas.append(f"(erro ao calcular SHAP agregado: {e})")
            else:
                linhas.append("(SHAP não disponível)")
            linhas.append("")

            # ---- PERFIS KMEANS ----
            linhas.append("-" * 70)
            linhas.append("7. PERFIS K-MEANS — RESUMO")
            linhas.append("-" * 70)
            if self.perfis_kmeans:
                for pid in sorted(self.perfis_kmeans.keys()):
                    dados = self.perfis_kmeans[pid]
                    nome_perfil = chr(65 + pid)
                    linhas.append(f"Perfil {nome_perfil}: {dados['n_alunos']} estudantes")
                    linhas.append(f"  5 descritores mais frágeis (centroide): " +
                                  ", ".join([f"{d}={v*100:.1f}%" for d, v in dados['fracos'].items()]))
                    linhas.append(f"  5 descritores mais consolidados (centroide): " +
                                  ", ".join([f"{d}={v*100:.1f}%" for d, v in dados['fortes'].items()]))
                    linhas.append("")
            else:
                linhas.append("(perfis K-Means não disponíveis)")
            linhas.append("")

            # ---- ESTATÍSTICAS GERAIS DA TURMA ----
            linhas.append("-" * 70)
            linhas.append("8. ESTATÍSTICAS GERAIS DA TURMA")
            linhas.append("-" * 70)
            if self.alunos is not None and not self.alunos.empty:
                notas = self.alunos['nota_estimada']
                linhas.append(f"Nota SAEB estimada — média:    {notas.mean():.2f}")
                linhas.append(f"Nota SAEB estimada — mediana:  {notas.median():.2f}")
                linhas.append(f"Nota SAEB estimada — DP:       {notas.std():.2f}")
                linhas.append(f"Nota SAEB estimada — mínimo:   {notas.min():.2f}")
                linhas.append(f"Nota SAEB estimada — máximo:   {notas.max():.2f}")
                linhas.append(f"Taxa de acerto média (turma):  {self.alunos['taxa_acerto'].mean():.2f}%")
                linhas.append("")
                # Distribuição por nível
                if 'nivel' in self.alunos.columns:
                    linhas.append("Distribuição por nível de proficiência (INEP):")
                    contagem = self.alunos['nivel'].value_counts()
                    for nivel in DadosPedagogicos.NIVEIS_PROFICIENCIA_INEP.keys():
                        if nivel in contagem.index:
                            n = contagem[nivel]
                            pct = (n / len(self.alunos)) * 100
                            linhas.append(f"  {nivel}: {n} ({pct:.1f}%)")
            linhas.append("")

            # ---- ANÁLISE POR DESCRITOR ----
            linhas.append("-" * 70)
            linhas.append("9. TAXA DE ACERTO POR DESCRITOR (todos)")
            linhas.append("-" * 70)
            if self.analise_descritores:
                ordenado = sorted(self.analise_descritores.items(), key=lambda x: x[1]['taxa_media'])
                linhas.append(f"{'Descritor':<12}{'Taxa de acerto (%)':<22}{'Status':<25}")
                linhas.append("-" * 60)
                for desc, info in ordenado:
                    linhas.append(f"{desc:<12}{info['taxa_media']:<22.2f}{info['dominio']:<25}")
            linhas.append("")
            linhas.append("=" * 70)
            linhas.append("FIM DO RELATÓRIO")
            linhas.append("=" * 70)

            # Gravar arquivo
            caminho_absoluto = os.path.abspath(caminho)
            with open(caminho_absoluto, 'w', encoding='utf-8') as f:
                f.write("\n".join(linhas))

            logging.info(f"Relatório da tese exportado: {caminho_absoluto}")
            print(f"[SABIÁ+] ✅ Relatório da tese salvo em: {caminho_absoluto}")
            return caminho_absoluto

        except Exception as e:
            # CORREÇÃO: mostrar o erro em messagebox além do log,
            # para o usuário saber quando a exportação falha silenciosamente.
            import traceback
            tb = traceback.format_exc()
            logging.error(f"Erro ao exportar relatório da tese: {e}\n{tb}")
            print(f"[SABIÁ+] ❌ ERRO ao exportar relatório da tese: {e}")
            print(tb)
            try:
                messagebox.showwarning(
                    "Aviso — Relatório da Tese",
                    f"A análise foi concluída com sucesso, mas a exportação do\n"
                    f"relatório técnico para a tese FALHOU.\n\n"
                    f"Motivo: {e}\n\n"
                    f"Detalhes técnicos foram registrados no log da aplicação\n"
                    f"(pasta 'logs/' ao lado do script)."
                )
            except Exception:
                pass
            return None

    def resetar_analise(self):
        if self.db_conexao: self.db_conexao.close()
        self.dados = None
        self.alunos = None
        self.lbl_db_path.config(text="Resetado")
        self.listbox_tabelas.delete(0, tk.END)
        self.btn_processar.config(state="disabled")
        self.txt_analise.delete(1.0, tk.END)
        for w in self.frame_graficos.winfo_children(): w.destroy()

    def fechar_aplicacao(self):
        # Tenta fechar o banco de dados gentilmente
        try:
            if self.db_conexao: self.db_conexao.close()
        except: 
            pass

        # Tenta fechar a janela visual
        try:
            self.janela.quit()    # Para o loop principal
            self.janela.destroy() # Destrói os componentes visuais
        except: 
            pass
        
        # Encerramento Nuclear: Mata o processo imediatamente via Sistema Operacional
        import os
        os._exit(0)

if __name__ == '__main__':
    app = AnalisadorSAEB()
    self = app # Hook para debug se necessário
    app.janela.mainloop()