# Changelog

## [0.4.8] - 2026-12-16

### Added

- **`SECURITY.md`** (pt-BR): política para repositório de pesquisa sem serviço hospedado — superfície = pipeline reproduzível; versões suportadas (`main`); escopo de segurança (segredos/credenciais pós-anonimização, dados sensíveis LGPD sem anexar radiografia, dependências do `venv_train` e dos scripts de análise, paridade sha256 repo↔árvore); canais (Security → Report a vulnerability / issue pública); tempos de resposta (~7 dias, identidade `Anonymous`); notas do ambiente (execução local, chaves de API de terceiros como configuração)
- **`CITATION.cff`** (v1.2.0, validado com PyYAML): título EN do manuscrito + título alternativo pt-BR, autor `Anonymous`, licença MIT, `version: 0.4.8`, `date-released: 2026-12-16`, 10 palavras-chave; message orienta citar o BRAX separadamente (Reis et al., 2022) e lembra a restrição das imagens aos manifestos — **sem URL com owner** (o widget do GitHub acrescenta o link do repositório automaticamente)
- README raiz §6: links de Segurança e de Citação; `.github/README.md` em paridade

## [0.4.7] - 2026-12-16

### Added

- **`CODE_OF_CONDUCT.md` preenchido** (estava com 0 bytes — placeholder do commit inicial): adaptação pt-BR do **Contributor Covenant v2.1** (compromisso, critérios de participação e de conduta inapta, escopo, escala de aplicação com identidade coletiva `Anonymous`, relato via issues) + seção **"Licenças, Dados e Reuso"** — escopo da MIT (código/scripts/docs), restrições do BRAX (acesso restrito no PhysioNet, imagens nunca distribuídas, manifestos de identificadores, termos do dataset), figuras do artigo (grade `fig_03` com radiografias BRAX), LGPD (execução local, sem nuvem comercial), autores terceiros como dados de corpus e citação ao reutilizar
- README raiz: link do Código de Conduta em **§6 Links e Referências Rápidas**; `.github/README.md` em paridade

## [0.4.6] - 2026-12-16

### Fixed

- **Diagrama ASCII do `README.md` raiz**: a caixa final ("Documentação & Bibliografia") tinha a borda direita uma coluna além das demais (col 63 × col 62) — conteúdo realinhado para a largura interna de 27 chars, no mesmo padrão da caixa "Processamento Estatístico"; `.github/README.md` restaurado em paridade
- **`CHANGELOG.md`**: BACKSPACE e TAB literais dentro da entrada 0.4.4 (escaping do heredoc expandiu `\t`/`\b` dentro das crases) revertidos às sequências de dois caracteres `\t` e `\b`

## [0.4.5] - 2026-12-16

### Added

- **`figures/` populated with the 18 figures of the paper** (`fig_01`–`fig_18`, 5.9 MB, PNGs ≥ 300 DPI), extracted from the manuscript's editing session media — identical images embedded in `results/appendix/MedGemma_SBC_14.12.2026.pdf`
- **`figures/README.md` rewritten**: current structure (flat, numbered by manuscript), technical standards with `fig_` naming, PRISMA v8 validation, **inventory of the 18 figures** (§5: content + key values + phase) and provenance (§6: OnlyOffice media, BRAX policy for the figure 03 grid, caption observations — "PRISMA v7" and "AWQ, Jetson 15W" in figure 01)

### Changed

- Root `README.md`: `figures/` tree updated (18 figures of the paper) and the table row now points to the real `README.md` (was referring to a nonexistent `figures_README.md`); `.github/README.md` in parity

## [0.4.4] - 2026-12-16

### Changed

- **`extraction/` atualizado em todos os arquivos** (alinhado ao artigo e à prática dos benchmarks):
  - `extracted_data.csv` — registros internos `REC054`/`REC055` sem AWQ e sem Unsloth como treinador: `quantization` → `Exportação GGUF Q4_K_M / UD-Q4_K_XL (4 bits)` e `GGUF Q4_K_M / UD-Q4_K_XL (4 bits)`; `fine_tuning` → `QLoRA (NF4 4-bit, r=32, alpha=64, lr=2e-4)`; `inference_framework` → `PyTorch/PEFT → GGUF (conversão local; UD via Unsloth)`; acentos restaurados em `Inferência`/`execuções`
  - `extraction_form.csv` — exemplo de `record_id` real (`REC001`, era `EXP-001`) e exemplos de `quantization` alinhados (`GGUF Q4_K_M`, `UD-Q4_K_XL`, `PTQ 4-bit NF4`)
  - `README.md` — diretório fantasma `scripts/` removido da árvore (nunca existiu no git) e §5 reescrito (validação na sessão de fechamento de 15/09/2026); exemplos de `quantization` alinhados
  - `extraction_log.md` — nome do projeto no cabeçalho atualizado para o título do artigo (era *MedGemma Optimization for Edge Computing Radiographic Diagnostics*); Discordância #3 (`REC002`) reescrita com a prática real (`GGUF Q4_K_M` conversão local + `UD-Q4_K_XL`, era "via AWQ")
- **Corrupção LaTeX reemendada em 10 arquivos do repo** — `\t` expandido a TAB (`_{\text{…}}` virou `_{` TAB `ext{…}`) e `\b` expandido a BACKSPACE (`\quad \blacksquare` virou `BS lacksquare`); bytes 0x09/0x08 revertidos a `\t`/`\b` em `extraction/`, `docs/`, `results/`, `analysis/`, `templates/` e `supplementary/`

### Kept

- AWQ como dado de corpus: `REC038` (Lin et al. 2024), surveys `REC047`/`REC050` (técnicas cobertas pelos estudos), cronograma e arbitragens sobre os artigos de quantização

## [0.4.3] - 2026-12-16

### Changed

- **`docs/docs_environment.md` sem AWQ** (removido do artigo e não utilizado nos benchmarks): técnica de quantização reescrita com a prática real — `Q4_K_M` (k-quants mistos, conversão local de pesos F16, média 5,12 bits/parâmetro) e `UD-Q4_K_XL` (Dynamic 2.0, origem Unsloth), conforme a Tabela 2 do artigo; seta do diagrama `Exportação GGUF / AWQ` → `Exportação GGUF (Q4_K_M / UD)`; autorreferência do H1 corrigida (`docs/environment.md` → `docs/docs_environment.md`)
- Menções a AWQ em dados de corpus (Lin et al. 2024 = `REC038`/`STD038`/`Lin2024AWQ`, buscas, extração, bibliografia, critérios de elegibilidade) preservadas como dados históricos

### Fixed

- Links da tabela em `docs/README.md` corrigidos — os 5 arquivos reais têm prefixo `docs_` (`docs_methodology.md`, `docs_inclusion_criteria.md`, `docs_exclusion_criteria.md`, `docs_environment.md`, `docs_reproducibility.md`)
- Critério de exclusão em `docs/docs_exclusion_criteria.md` sem AWQ: `quantização (GGUF/AWQ)` → `quantização (GGUF `Q4_K_M`/UD)`, alinhado à prática dos benchmarks
- Descrição da pasta `environment` na tabela de `docs/README.md` sem AWQ: `GGUF, AWQ` → `GGUF `Q4_K_M`/UD`

## [0.4.2] - 2026-12-16

### Changed

- **`analysis/scripts/README.md` preenchido** (estava com 0 bytes desde o commit inicial `7c74b6e`): micro-índice pt-BR dos 7 scripts (base/função + requisitos por script) e diagrama do fluxo busca → `juntar_csvs.py` → `combined_search_results.csv` → `gerar_identified.py` → `identified.csv`
- **Correção de `import os` deslocado** (herança da anonimização, inserido dentro/após docstrings): `gerar_identified.py`, `check_stage3_multimodal_path.py`, `merge_adapter.py`, `build_fase2_examples.py` e `derive_ud_recipe.py` (repo + cópias da árvore, paridade re-verificada por sha256) — os scripts usavam `os.path.expanduser` com o import fora de ordem (`NameError` em runtime); validados por AST (import antes do uso) e `py_compile`
- Observação: venv de `analysis/scripts/` com numpy sem `libz.so.1` vinculado (problema pré-existente de ambiente, venv untracked)

## [0.4.1] - 2026-12-15

### Changed

- **README principal revertido para pt-BR no corpo**: apenas o **título** (H1) permanece em inglês — o título do artigo em *"Supervised Fine-Tuning of MedGemma 1.5 …"*; corpo, cabeçalho e rodapé em pt-BR como antes; política de idioma redeclarada (título EN; corpo e textos secundários pt-BR)
- **Correções aplicadas**: resíduo quebrado `this repository(./)` eliminado; links de docs corrigidos para os nomes reais (`docs_methodology.md`, `docs_reproducibility.md`); árvore com `benchmark/` (15 diretórios); LaTeX reemendado (`\blacksquare`, `\text{…}`)
- **Alinhamento ao artigo SBC**: seção *"O Estudo Reportado no Manuscrito"* com os desfechos do manuscrito (macro-F1 46,98→49,88 Q4_K_M e 43,22→49,52 UD; sensibilidade ↑ / especificidade 30% e 15%; latência mediana −52,9% e −29,6%; 241 radiografias / 121 pacientes); pilar de treino reescrito com a stack do manuscrito (PyTorch 2.14.1 / Transformers 5.18.0 / PEFT 0.22.0 / bitsandbytes 0.51.0, NF4, 238 módulos textuais, perda só nos tokens da resposta em bf16, 3 épocas, seed 3407, 19.480 exemplos); Unsloth reclassificado como origem da conversão UD; energia por imagem (13,4–15,9 W; 154–170 kJ) adicionada ao pilar de borda
- `.github/README.md` mantido em paridade byte a byte com o README raiz

## [0.4.0] - 2026-12-15

### Changed

- **Repositório renomeado para o slug em inglês**: `supervised-fine-tuning-of-medgemma-1-5-for-pneumonia-classification-in-chest-x-rays` (84 chars, dentro do limite do GitHub); pasta local, `git remote` e referências internas atualizadas
- **Anonimização completa**: caminhos embutidos nos scripts viram `~`/`expanduser`/`$HOME`/`$USER` (repo + árvores, paridade tree↔repo re-verificada por sha256); alvos ssh `user@192.168.1.50`; artefatos (audits, `SHA256SUMS`, JSONL de exemplos, sumários, relatório técnico) limpos; 5 zips LFS reconstruídos com membros limpos; `LICENSE` sem nome; READMEs sem URLs com owner; menções históricas deste changelog suavizadas
- **Histórico git anonimizado**: `git-filter-repo` + mailmap (fora do repo) unificando as duas identidades históricas — nome/e-mail pessoais e a noreply da conta — em `Anonymous <anonymous@users.noreply.github.com>`; force-push para `origin/main`
- **Artigo (PDF)**: metadados limpos; link atualizado no corpo fica a cargo do autor

## [0.3.9] - 2026-12-15

### Changed

- **Repositório renomeado para o título do artigo**: `medgemma-prisma-review` → `supervised-fine-tuning-of-medgemma-1-5-for-pneumonia-classification-in-chest-x-rays` (cláusula principal do título pt-BR, 94 chars — o subtítulo não cabe no limite de 100 do GitHub); renomeado no GitHub (owner canônico mantido na conta GitHub; redirect da mesma repo), descrição em inglês definida e pasta local renomeada com `git remote` atualizado
- **24 referências ao nome antigo atualizadas** (READMEs, docs, scripts com caminho embutido) — paridade tree↔repo mantida nos 5 scripts afetados (`936bfdfb` · `f42fd613` · `a71ead28` · `8e389efa` · `9687ca51`) e `build_fase1_mcnemar_complementar.py` reexecutado com o caminho novo
- **`README.md` principal reescrito em inglês** com o título internacionalizado: *"Supervised Fine-Tuning of MedGemma 1.5 for Pneumonia Classification in Chest X-rays: Performance and Inference Cost on an Edge Device"*; política de idioma declarada no topo (documentos de primeiro nível em EN; relatórios/compêndios em pt-BR como textos secundários); `benchmark/` adicionado à árvore do mapa; links oficiais corrigidos

## [0.3.8] - 2026-12-15

### Changed

- **`benchmark/` somente texto**: 6 PDFs removidos de `benchmark/reports/` (`fase1_compendio_unificado`, `fase1_dataset_report`, `fase1_operational_report`, `fase1_final_report`, `fase2_final_report` e `relatorio_treinamento_fase2_sft` — este último já tinha o `.md` equivalente); `__pycache__/*.pyc` limpos do disco (já ignorados)
- Referências atualizadas: `README.md` (card `benchmark/`), `benchmark/README.md` (árvore + nota dos geradores), `docs/docs_reproducibility.md` (produtos consolidados) e o gerador do compêndio (`build_fase2_unified_report.py`, paridade `0b296f10…`) com compêndio regenerado

### Added

- **`.md` equivalentes criados** (conteúdo fiel dos PDFs, com cabeçalho de proveniência apontando para o PDF original e o gerador): `fase1_compendio_unificado.md` (12 seções), `fase1_dataset_report.md`, `fase1_operational_report.md`, `fase1_final_report.md`, `fase2_final_report.md`
- Estado final de `benchmark/`: **11 `.md` + 27 scripts** (`.py`/`.sh`) + csv/json/jsonl/txt + `fig_perda_lr_fase2.png` (curva de loss/LR) — nenhum PDF/binário de documento

> Os PDFs permanecem na árvore de trabalho (`~/benchmarks/medgemma_fase{1,2}_base/reports/`) e no histórico git — nada se perdeu; regeneráveis pelos scripts `build_*_report.py` / `build_compendio.py`.

## [0.3.7] - 2026-12-15

### Fixed

- Funil do dataset SFT nos dois geradores (`build_training_report.py`, `build_fase2_unified_report.py`): 40,967 − 1,370 − 2,523 = **37,074** candidatas → −17 ambíguas → **37,057** rótulos elegíveis (antes, 37,057 aparecia antes da subtração dos ambíguos); relatórios de treinamento (md+pdf) e compêndio unificado regenerados
- Relatório de treinamento: nº de pacientes de treino agora o do **manifesto final (11,787)**, com o campo `train_patients` do audit (15,398, pré-subamostragem) divulgado na mesma linha — alinhado ao compêndio e ao artigo

### Added

- `results/tables/table_fase1_mcnemar_complementar.csv` + `benchmark/scripts/build_fase1_mcnemar_complementar.py` — McNemar Q4×UD da Fase 1 recalculado das predições na repo: estrita 219 pares (b=26/c=27, p=1,000000; 22 pares com abstenção — Q4 acertou 9 · UD 4) e penalizada 241 pares (b=35/c=31, **p=0,712231**, a análise complementar do artigo §4.3); compêndio ganha §8.3

### Verified (auditoria do "Relatório Analítico Integral", 17 págs)

- Fase 1 reconstuída arquivo a arquivo: tags `<answer>` 723/723 e 180/723 ✅ · potência por imagem 15,91/13,44 W ✅ · prefill/geração **medianas** 182,43/174,83 e 20,53/20,13 tok/s ✅ · TTFT/latência medianas ✅ · PA n=42 spec 83,33% (acc 61,90/57,14) ✅ · JSON válido 97,10/93,78% ✅ · energia 438/294 kJ ✅ · E=3,6·P·t_h → 170,36/153,77 kJ (desvio <0,1%) ✅
- **Uso de GPU 68%/48%** = médias **por imagem** (67,83/48,36) — é a fonte do artigo e do compêndio da Fase 1; 66,1/53,5 do `fase1_summary_report.json` = agregado de sessão (nova cautela declarada)
- Bases de busca 14,250/18,420/9,150/19,820/3,238 ✅ · piloto 756 PNGs ✅ · L4T R39 (JetPack 7.x) ✅ · partição: 37,074→−17→37,057 · 28,519→14,610 neg retidos (13,909 descartados) ✅ · teste 15,398 na tabela do artigo = campo pré-subamostragem, dupla contagem já divulgada na repo ✅

## [0.3.6] - 2026-12-15

### Changed

- Política de imagens do BRAX (restrito) sem condicionais: menções a distribuição/redistribuição das imagens removidas — publicam-se apenas **manifestos de identificadores (CSV/JSON)** e metadados; `benchmark/README.md` §4 e `TODO.md` (item Zenodo) reescritos

## [0.3.4] - 2026-12-15

### Added

- Auditagem tipo a tipo (json/csv/pdf/scripts/doc/md/txt/jsonl) fechou as últimas lacunas:
  - `benchmark/manifests/`: `fase2_partition_disjointness.json` (val∩test=∅), `SHA256SUMS_fase2.txt` (gate de hashes dos GGUF), `ud_tensor_recipe_phase1.txt` e `ud_tensor_map_fase2_result.txt` (mapa de 444 tensores + remaps)
  - `benchmark/reports/`: `fase2_stage0_environment.md` e `fase2_example_inspection.md`
  - `results/appendix/genmini1_relatorio_fase1.pdf` — fonte externa citada na rastreabilidade do artigo

### Verified

- `relatorio_tecnico_benchmark_fase1.md` ≡ cópia local renomeada (hash idêntico); artigo SBC ≡ `MedGemma_SBC 14.12.2026.pdf` do workspace (`66d83376…`); 4+2+1 PDFs e 26 scripts conferem um a um; `Relatorio_Tecnico_Benchmark_BRAX_v1.1.0.docx` presente desde 0.2.0

## [0.3.3] - 2026-12-15

### Added

- **Pipeline completo da Fase 2 versionado** (13 scripts, paridade 13/13 por SHA-256 com a árvore de trabalho): `build_fase2_dataset.py`, `build_fase2_examples.py`, `train_fase2_sft.py` (+ `smoke_test_stage3.py`, `check_stage3_multimodal_path.py`), `confirm_checkpoint_f1.py` (+ `run_fase2_confirm_chain.sh`), `merge_adapter.py`, `derive_ud_recipe.py`, `export_fase2_gguf.sh`, `run_fase2_jetson_pair.sh`, `watch_progress_fase2.sh`, `build_training_report.py`
- Manifestos da Fase 2 em `benchmark/manifests/`: train/val CSV, audit JSON (gates), ambíguos e JSONL de exemplos (27,7 MB + 5,2 MB via Git LFS)
- `docs/docs_reproducibility.md` **§5 — Reprodutibilidade da Fase 2**: passo a passo de 7 etapas (amostra BRAX → dataset supervisionado → QLoRA → confirmação → exportação → reavaliação no edge → análise), com pré-requisitos, determinismo e nota de proveniência dos pesos

### Changed

- `benchmark/README.md`: árvore de `manifests/` e `scripts/` expandida para o pipeline completo Fase 1 + Fase 2
- `results/README.md`: parágrafo dos artefatos do benchmark (Fases 1 e 2) com pointer para o guia de reprodução §4–§5

## [0.3.2] - 2026-12-15

### Added

- **1ª versão do artigo** versionada: `results/appendix/MedGemma_SBC_14.12.2026.pdf` (32 págs — SBC 14.12.2026)
- `results/tables/table_fase2_reference_baselines.csv` + `benchmark/scripts/build_fase2_reference_baselines.py` — referência de regra constante (artigo §4.2.1): sempre-positiva 83,40% acc / 45,48% macro-F1; deltas das quatro configurações (+1,50 · −2,26 · +4,40 · +4,04) — conferência PASS vs artigo
- `benchmark/scripts/check_fase2_partition_disjoint.py` — verificação explícita patient-level train/val/test (fecha a lacuna de auditoria do §3 do artigo: **val ∩ test = ∅**, teste ⊂ reserva de 402, treino/val fora da reserva) — 6 checks PASS
- Compêndio unificado ampliado: §8.1 (regra constante), §8.2 (separação das partições), cautelas novas (Jaccard/alinhamento fora da análise quantitativa; pareamento por imagem ≠ por paciente; energia só do Jetson; contagem de decisões positivas) e correção do nº de pacientes de treino (11.787 no manifesto final vs 15.398 pré-subamostragem no audit)

### Verified

- Alinhamento artigo ↔ repo: métricas F1/F2, 3 McNemar (0,002654 / 4,3×10⁻⁶ / 0,002102), energia (170/154 kJ), telemetria e funil PRISMA (64.878 → 55.403 → 145 → 59 → 55 = 53+2) conferem etapa a etapa com `prisma/prisma_flow.csv` e as tabelas da repo

## [0.3.1] - 2026-12-14

### Added

- `benchmark/reports/relatorio_unificado_fase2.md` — **compêndio único da Fase 2** (Estágios 0–6 em um só documento): dataset supervisionado, treino QLoRA, confirmação por F1, exportação GGUF, benchmark Jetson pós-SFT (métricas oficiais F1-vs-F2 com IC 95%, telemetria, estratos por projeção), 3 McNemar, cautelas declaradas, mapa de artefatos e reprodução — papel do `fase1_compendio_unificado.pdf` na Fase 1
- `benchmark/scripts/build_fase2_unified_report.py` — gerador do compêndio (stdlib pura; lê apenas artefatos reais: audit JSON, training/confirm summaries, SHA256SUMS, summary metrics/tegrastats, McNemar CSV)

## [0.3.0] - 2026-12-14

### Added

- **Fase 2 — SFT/QLoRA + reavaliação pós-fine-tuning** (mesmo teste de 241 imagens, mesmo runner byte-idêntico, 1.446 runs, 0 erros): Q4_K_M 65,15% acurácia (sens 72,14%) e UD-equiv Q4_K_XL 72,61% (sens 84,08%); 0 abstenções, 100% unânime 3/3, 100% JSON válido, 100% alinhamento clínico; energia −61% (Q4) / −48% (UD) vs Fase 1
- `results/tables/table_fase2_overall_metrics_{q4_k_m,ud_q4_k_xl}.csv`, `table_fase2_paired_comparison.csv` e `table_fase2_mcnemar.csv` (3 McNemar exatos: zero-shot→SFT p = 0,0027 / 4,3×10⁻⁶; Q4 vs UD pós-SFT p = 0,0021)
- `results/statistics/fase2_predictions_{q4_k_m,ud_q4_k_xl}.csv`
- `benchmark/reports/fase2_final_report.pdf` e `benchmark/scripts/build_fase2_final_report.py` (gerador reprodutível)
- Relatório completo do treinamento SFT: `benchmark/reports/relatorio_treinamento_fase2_sft.md` + `.pdf` + `fig_perda_lr_fase2.png` (3.654 steps, 3h26m39s, eval_loss 0,0188→0,0181; confirmação por F1 em 500 imagens de validação)
- Zips Git LFS em `results/appendix/`: `jetson_q4_k_m_fase2.zip`, `jetson_ud_q4_k_xl_fase2.zip`, `fase2_sft_training.zip`

### Changed

- `benchmark/README.md`: seção "Fase 2 — o que foi executado", estrutura e Reprodução estendidas; linha `benchmark/` no README raiz atualizada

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
