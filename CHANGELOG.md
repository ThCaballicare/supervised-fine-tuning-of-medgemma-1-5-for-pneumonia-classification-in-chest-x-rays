# Changelog

## [0.2.0] - 2026-12-10

### Added

- Pasta top-level `benchmark/` com a validação técnica da Fase 1 (manifests, scripts reprodutíveis, 4 relatórios PDF + relatório técnico MD)
- `results/tables/table_fase1_overall_metrics_{q4_k_m,ud_q4_k_xl}.csv` e `table_fase1_paired_comparison.csv`
- `results/statistics/fase1_predictions_{q4_k_m,ud_q4_k_xl}.csv`
- `results/appendix/`: Relatorio Tecnico BRAX (movido de `screening/`) e zips `jetson_*.zip` (Git LFS)
- Capítulo 4 em `docs/docs_reproducibility.md` (reprodução do benchmark)
- Linha `benchmark/` no mapa de navegação do README raiz

### Changed

- Regime de energia padronizado em todo o repositório: **25 W (MAXN_SUPER) + `jetson_clocks`** (substitui menções de 15 W no escopo do projeto/sistema; menções de literatura preservadas como dados dos estudos)
- Tabela S2: amostra oficial BRAX de 241 exames (substitui o subset de literatura de 148 exames)
- Tabela S3: telemetria medida nas execuções reais (Q4_K_M e UD-Q4_K_XL, 25 W)
- Números de desempenho do sistema no README/síntese atualizados para os medidos (5,3–5,5 GB, ~20 tok/s decode, TTFT 8–10 s)
- `analysis/scripts/venv/` removido do versionamento (`.gitignore`)

## [0.1.0] - 2026-07-21

### Added

- Estrutura inicial do repositório
- Organização baseada no PRISMA 2020
- Templates para extração e triagem
- Estrutura para resultados
- Estrutura para protocolo
- Preparação para publicação e DOI via Zenodo
