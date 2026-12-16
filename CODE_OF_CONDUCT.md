# Código de Conduta (`CODE_OF_CONDUCT.md`)

Adaptação ao tom e à governança deste repositório do **Contributor Covenant v2.1** — aplicável a todas as pessoas que participam do projeto por meio de issues, pull requests, discussões, commits e qualquer outro espaço do repositório.

---

## 1. Nosso Compromisso

Como membros, colaboradores e maintainers, comprometemo-nos a tornar a participação uma experiência livre de assédio para todas as pessoas, independentemente de idade, tamanho corporal, deficiência visível ou invisível, etnia, características sexuais, experiência técnica, nacionalidade, aparência pessoal, raça, religião, identidade e orientação sexuais.

Comprometemo-nos com ambientes acolhedores, diversos, inclusivos e saudáveis — coerentes com a natureza do projeto: uma revisão sistemática auditável e um benchmark físico reproduzível, em que clareza e rastreabilidade valem mais do que a eloquência.

## 2. Critérios de uma Boa Participação

- Usar linguagem acolhedora e inclusiva.
- Receber críticas técnicas com abertura: discutir o artefato (script, tabela, métrica, log), nunca a pessoa.
- Dar e receber feedback construtivo; discordâncias metodológicas são bem-vindas quando ancoradas em evidência (`benchmark/`, `analysis/`, `prisma/`).
- Respeitar o estatuto de cada documento: dados brutos são imutáveis; conjecturas pertencem às seções de cautelas.
- Contribuir no que o repositório pratica: reprodutibilidade (seeds, manifestos, `SHA256SUMS`), números conferíveis e proveniência declarada.

## 3. Critérios Inaptos

- Comentários que reduzem pessoas a estereótipos (xenismo, sexismo, capacitismo, racismo, classismo).
- Piadas recorrentes, comentários fora do tópico desnecessários e insultos diretos ou implícitos.
- Dados apresentados como fato sem origem declarada; métricas herdadas de versões antigas do pipeline sem aviso.
- Assédio em qualquer espaço do repositório, inclusive nas descrições de issues e pull requests.

## 4. Escopo

Este Código de Conduta vale dentro de todos os espaços do repositório e quando uma pessoa representa o projeto em espaços públicos — por exemplo, ao citar o manuscrito, o _benchmark_ ou os artefatos em publicações e apresentações.

## 5. Aplicação e Responsáveis

Os maintainers (identidade coletiva `Anonymous`, visível em `git log`) podem remover, editar ou rejeitar contribuições que violem este Código, e podem suspender temporariamente ou permanentemente um colaborador por comportamentos antissociais reincidentes.

Escala de aplicação, do menor ao maior impacto:

1. **Correção privada** — apontar a violação e a expectativa.
2. **Esclarecimento público** — a resposta passa a ser visível na thread.
3. **Pausa temporária** — limitação de interação em issues/PRs por um período.
4. **Suspensão permanente** — remoção do acesso ao repositório.

## 6. Reportar Incidentes

Incidentes, violações e sugestões de melhoria podem ser registrados **abrindo uma issue** neste repositório (templates em `.github/ISSUE_TEMPLATE/`) ou por pull request com ajuste do texto. Relatos são tratados com confidencialidade pelos maintainers.

---

## 7. Licenças, Dados e Reuso

A licença **MIT** ([`LICENSE`](LICENSE)) cobre o **código, os scripts e a documentação** deste repositório. Os **dados** seguem escopos próprios — e as restrições abaixo valem para qualquer reuso:

- **BRAX v1.1.0 (Hospital Israelita Albert Einstein):** acesso **restrito** no PhysioNet; **as imagens nunca são distribuídas** neste repositório — a circulação oficial se dá por **manifestos de identificadores** (CSV/JSON em `benchmark/manifests/` e Tabela S2 em `supplementary/`). Qualquer redistribuição de imagens obedece aos termos do próprio dataset.
- **Figuras do artigo (`figures/`):** a grade da `fig_03` contém radiografias do BRAX e viaja como figura do manuscrito — as mesmas imagens já embutidas em [`results/appendix/MedGemma_SBC_14.12.2026.pdf`](results/appendix/MedGemma_SBC_14.12.2026.pdf).
- **LGPD:** radiografias são dados de saúde; a execução de referência é 100% local no Jetson Orin Nano (0% de tráfego para a nuvem) — contribuições não devem pressupor nuvem comercial.
- **Autores terceiros:** nomes e identificações nos dados de busca, triagem e extração (`search_results/`, `screening/`, `extraction/`, `bibliography/`) são **dados de corpus** e permanecem como estão, independentemente da anonimização do repositório.
- **Citação ao reutilizar:** referenciar o manuscrito deste repositório e o dataset BRAX (Reis et al., 2022), além das referências de `bibliography/references.bib`.

---

_Adaptado de [Contributor Covenant v2.1](https://www.contributor-covenant.org/version/2/1/code_of_conduct/) — [traduções oficiais](https://www.contributor-covenant.org/translations/). Para dúvidas metodológicas ou de reprodutibilidade, consulte `docs/docs_methodology.md` e `docs/docs_reproducibility.md`._