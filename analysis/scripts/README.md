# Scripts de Análise (`analysis/scripts/`)

Índice dos scripts Python que sustentam a busca, a consolidação e a primeira etapa do fluxo PRISMA — descrição geral da pasta no [`README.md`](../README.md) de `analysis/`.

## Fluxo do Pipeline

```text
Exportações de busca (5 bases)
        │
        ▼
juntar_csvs.py ──► analysis/combined_search_results.csv  (N_i = 64.878)
        │
        ▼
gerar_identified.py ──► screening/identified.csv  (Identification)
```

## Scripts

| Script | Base / Função | Requisitos |
| :----- | :------------ | :--------- |
| **`pubmed_search_export.py`** | 3 buscas no **PubMed** (E-utilities/NCBI); um CSV por busca. | `pip install biopython`; e-mail NCBI na constante `ENTREZ_EMAIL` |
| **`arxiv_search_export.py`** | 6 buscas no **arXiv** (API oficial, gratuita, sem chave); um CSV por busca. | `pip install requests` |
| **`ieee_search_export.py`** | Busca na API **IEEE Xplore** (v1, article search). | chave da API IEEE Xplore na constante `API_KEY`; `requests` |
| **`google_scholar_search_export.py`** | **Semantic Scholar** (Allen Institute for AI) — substitui o Google Scholar, que não tem API pública e bloqueia scraping (ToS). | sem chave; `requests` |
| **`acm_bibtex_to_csv.py`** | Complemento da **ACM Digital Library** via Crossref público (DOI com prefixo `10.1145`) — sem assinatura Premium. | sem chave; `requests` |
| **`juntar_csvs.py`** | Une todos os `.csv` da pasta de buscas em `analysis/combined_search_results.csv` ($N_i = 64.878$). | `pandas` |
| **`gerar_identified.py`** | Gera `screening/identified.csv` (Identification do PRISMA): esquema único entre bases + ID de rastreio, a partir do consolidado. | `pandas` |

> **Nota de governança:** os scripts são ponto a ponto reexecutáveis; as saídas oficiais alimentam `search_results/`, `screening/` e `prisma/` (ver [`README.md`](../README.md) e o guia de reprodutibilidade em `docs/docs_reproducibility.md`).