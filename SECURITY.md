# Segurança (`SECURITY.md`)

Política de segurança e integridade dos artefatos deste repositório. Por se tratar de um projeto de pesquisa (RSL + benchmark físico) **sem serviço hospedado**, a superfície de segurança é o **pipeline reproduzível** — scripts, dependências, dados e logs — e não uma API.

---

## 1. Versões Suportadas

| Componente | Estado |
| :--------- | :----- |
| Branch **`main`** (ativa; `VERSION` em `CHANGELOG.md`) | **Suportada** — correções chegam diretamente nela |
| Estados anteriores do histórico | Não mantidos; o `CHANGELOG.md` é o registro oficial de cada alteração |

## 2. O Que Reportar Como Segurança

- **Segredos e credenciais:** qualquer chave, e-mail, token ou alvo de acesso exposto em scripts, logs ou artefatos. O repositório passou por anonimização integral (0.4.0) e não deve carregar credenciais pessoais — reportar de imediato.
- **Dados sensíveis (LGPD):** exposição de imagens ou metadados clínicos além dos **manifestos de identificadores**; o relato deve descrever o artefato **sem anexar a radiografia**.
- **Dependências:** vulnerabilidades no ambiente de treino (`venv_train`, uv-managed: PyTorch, Transformers, PEFT, bitsandbytes, TRL) e nas bibliotecas dos scripts de análise (`requests`, `pandas`, `biopython`, `pypdf`).
- **Integridade reprodutível:** scripts que divergem entre repositório e árvore de execução (paridade por `sha256`) ou geradores que produzem números fora dos artefatos-fonte.
- **Não é segurança** (vai por issue normal): dúvidas metodológicas, métricas, PRISMA, legendas — use os templates em `.github/ISSUE_TEMPLATE/`.

## 3. Como Reportar

1. **Divulgação privada** — aba **Security → Report a vulnerability** (GitHub) — para segredos e dados sensíveis.
2. **Issue pública** — para dependências e integridade de scripts.

Inclua no relato: arquivo(s) afetado(s), comando executado, saída relevante (sem colar imagens do BRAX) e a versão em referência (`VERSION` / commit).

## 4. Tempos de Resposta

- **Reconhecimento alvo:** ~7 dias — manutenção por uma pessoa, sob a identidade coletiva `Anonymous` (ver `git log` e `CODE_OF_CONDUCT.md`).
- **Correção:** na próxima entrada do `CHANGELOG.md`; credenciais expostas são trocadas/revogadas antes de qualquer release.

## 5. Notas do Ambiente de Execução

- Execução de referência **100% local** (host RTX 4090 para treino; Jetson Orin Nano Super a 25 W + `jetson_clocks` para inferência) — nenhum tráfego de dados clínicos para a nuvem (LGPD, ver `docs/docs_environment.md`).
- Chaves de API de terceiros (ex.: IEEE Xplore em `analysis/scripts/ieee_search_export.py`) são **constantes editáveis** do script — trate-as como configuração do usuário, não como segredo do mantenedor.
- Artefatos de energia/telemetria e logs brutos são evidências de auditoria: alterações neles devem vir com a proveniência declarada (prática já consolidada nos relatórios do `benchmark/`).