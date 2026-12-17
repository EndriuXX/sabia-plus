# SABIÁ+

Sistema de Análise Pedagógica e Interpretação de Perfis de Aprendizagem com Inteligência Artificial.

Código associado à tese de doutorado *SABIÁ+: um sistema baseado em aprendizado de máquina e teoria histórico-cultural aplicado a simulados de matemática para mediação docente* (André de Campos, PPGECT/UTFPR, 2026; orientador: Prof. Dr. Romeu Miqueias Szmoski).

## Versão

Versão 4, revisão de 07/12/2026 (`SABIA_v4.py`).

## Manual

[Manual Técnico-Pedagógico do Sistema SABIÁ+](Manual_SABIA_plus.pdf)

## O que faz

A partir das respostas de um simulado, o programa calcula a estimativa de desempenho por fórmula heurística, treina um modelo LightGBM, explica o modelo com valores SHAP, agrupa os alunos com K-Means e apresenta análises por descritor do SAEB, com interface gráfica e relatório em PDF.

As estimativas são relativas à turma analisada e não equivalem à proficiência oficial do SAEB.

## Instalação e uso

Requer Python 3 com Tkinter.

```
pip install pandas numpy matplotlib shap lightgbm scikit-learn reportlab pillow
python SABIA_v4.py
```

## Dados de entrada

Banco SQLite (`.db`) com duas tabelas:

| Tabela | Colunas |
|---|---|
| `respostas_alunos` | `id_questao`, `nome_aluno` (ou `nome`), `acertou` (ou `correta`; 0 ou 1) |
| `mapeamento_questoes` | `id_questao`, `descritor_saeb` (ou `descritor`; ex.: D1) |

O modelo LightGBM exige pelo menos 10 alunos.

Os dados e os simulados usados na pesquisa não são distribuídos.

## Verificação de integridade (SHA-512)

```
69dd132bf91e96ee57427aaa3ace0a05a83ca31a4a1569648d935761d5df462eb557ade56e5a5c9c7c3bd3f53f9e4422b223910c01dda449823659d726c34042  SABIA_v4.py
```

## Como citar

CAMPOS, André de. **SABIÁ+**: código-fonte (versão 4). 2026. Disponível em: https://github.com/EndriuXX/sabia-plus.

## Licença

[CC BY 4.0 (Atribuição 4.0 Internacional)](LICENSE.txt).
