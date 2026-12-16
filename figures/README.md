# Diretório de Figuras e Artefatos Visuais (`figures/`)

Este diretório armazena todas as figuras, diagramas de fluxo, gráficos de tendência e representações visuais produzidas a partir dos dados consolidados da Revisão Sistemática da Literatura (RSL) e dos experimentos de validação técnica do projeto — incluindo as **18 figuras do artigo** *"Ajuste supervisionado do MedGemma 1.5 para classificação de pneumonia em radiografias de tórax: desempenho e custo de inferência em dispositivo de borda"*.

As figuras aqui mantidas constituem os artefatos gráficos finais prontos para inclusão direta no artigo científico, dissertação e materiais de apresentação do projeto.

---

## 1. Arquitetura Lógica e Fluxo de Produção

A produção das figuras segue uma separação estrita de responsabilidades no repositório:

```text
       analysis/  +  benchmark/
 (Cálculo de métricas e scripts de geração em Python)
           │
           ▼
        figures/
 (Artefatos visuais finais renderizados em alta resolução)
           │
           ▼
Manuscrito / Dissertação / Artigo Científico
```

> ⚠️ **Regra de Governança Importante:**
> O diretório `figures/` **NÃO é o local onde os dados são calculados ou processados**. 
> - Todo o cálculo estatístico, consolidação de frequências e execução dos scripts gráficos (`matplotlib`, `reportlab`) pertence exclusivamente a `analysis/` e `benchmark/scripts/`.
> - O diretório **`figures/`** recebe e armazena **apenas as imagens finais renderizadas** (bitmaps de alta resolução, $\ge 300\,\text{DPI}$ em `.png`).

---

## 2. Estrutura Organizacional Atual

```text
figures/
├── README.md                   # Guia de governança e inventário do diretório
├── fig_01 … fig_18             # As 18 figuras do artigo (numeradas na ordem do manuscrito)
```

As figuras do artigo são mantidas **planas**, prefixadas pela numeração do manuscrito (`fig_01` a `fig_18`), conforme o inventário da §5. Subpastas temáticas (`prisma/`, `screening/`, etc.) permanecem como evolução possível caso novas figuras forem produzidas.

---

## 3. Padrões Técnicos e Formatos de Exportação

Para garantir qualidade de publicação acadêmica, todas as figuras armazenadas neste diretório devem respeitar os seguintes requisitos técnicos:

1. **Formatos Suportados:**
   * **Vetor (Preferencial):** `.svg` e `.pdf` (para inserção direta no LaTeX / Overleaf sem perda de resolução).
   * **Bitmap:** `.png` com resolução mínima de **300 DPI** e fundo transparente ou branco puro.
2. **Nomenclatura Padronizada:** uso de caixa baixa e hífens, prefixados pela numeração do artigo (ex.: `fig_01_prisma_flow_pt.png`, `fig_13_ttft_latencia.png`).
3. **Acessibilidade Visual:** paletas de cores amigáveis a daltonismo e tipografia legível.

---

## 4. Validação e Consistência com o PRISMA v8

As figuras que contêm contagens de estudos ou dados do fluxo refletem exatamente os parâmetros auditados pelas equações formais de controle:

$$
\mathbf{N_f} = \mathbf{N_i} - \mathbf{D} - \mathbf{T_1} - \mathbf{T_2} - \mathbf{A}
$$

$$
\mathbf{55} = \mathbf{64.878} - \mathbf{9.475} - \mathbf{55.258} - \mathbf{86} - \mathbf{4} \quad \blacksquare
$$

E a composição de Saída Dupla (*Dual-Output*):

$$
\mathbf{N_f} = \mathbf{N_{f1}} + \mathbf{N_{f2}} \implies \mathbf{55} = \mathbf{53}_{\text{(Dissertação)}} + \mathbf{2}_{\text{(Sistema)}} \quad \blacksquare
$$

---

## 5. Inventário das 18 Figuras do Artigo

| #    | Arquivo | Conteúdo | Valores-chave | Fase |
| :--- | :------ | :------- | :------------ | :--- |
| 01 | `fig_01_prisma_flow_pt.png` | Fluxograma PRISMA 2020 (pt-BR), Saída Dupla | $N_i = 64.878 \to N_f = 55 = 53 + 2$ | RSL |
| 02 | `fig_02_amostra_brax_v110.png` | Funil de amostragem do BRAX v1.1.0 (manifesto → verificação PNG → sorteio por paciente) | Amostra final = 29,53% do manifesto inicial | Dataset |
| 03 | `fig_03_grade_cxr_brax.png` | Grade de 8 exemplos (A–H): positiva/negativa × frontal/lateral | Amostras do BRAX (identificadores nos manifestos) | Dataset |
| 04 | `fig_04_jetson_orin_nano.png` | Foto da placa NVIDIA Jetson Orin Nano Super | Hardware de execução (25 W + `jetson_clocks`) | Edge |
| 05 | `fig_05_projecao_rotulos.png` | Projeção radiográfica × rótulo (frontais/laterais/sem projeção) | 73+/18−, 55+/15−, 73+/7− (total 241) | Dataset |
| 06 | `fig_06_metricas_fase1.png` | Métricas da Fase 1 por família | Macro-F1 46,98 (Q4) / 43,22 (UD); VPP 88,18 / 82,79 | Fase 1 |
| 07 | `fig_07_acuracia_sensibilidade_fase1.png` | Acurácia, sensibilidade e especificidade na Fase 1 | Acurácia 51,45 / 49,79; Especificidade 67,50 / 47,50 | Fase 1 |
| 08 | `fig_08_matriz_confusao_penalizada.png` | Matriz de confusão com decisão penalizada | Q4: 97/104/13/27; UD: 101/100/21/19 | Fase 1 |
| 09 | `fig_09_cenarios_decisao.png` | Cenários de decisão (penalizada / válidas / limite otimista) | 51,45 / 49,79 · 52,99 / 53,10 · 54,36 / 56,02 | Fase 1 |
| 10 | `fig_10_mcnemar_pares.png` | Pares de McNemar (válidos, excluídos, total de imagens) | 219 pares: 26/27; 241 imagens: 35/31 | Fase 1 |
| 11 | `fig_11_subgrupo_posicao.png` | Subgrupo por posição (PA, AP, L, RL, sem dado) | PA n=42: especificidade 83,3 (Q4 e UD) | Fase 1 |
| 12 | `fig_12_validade_respostas.png` | Validade das respostas (unaninimidade, JSON, etiqueta, truncamento) | JSON válido 97,10 / 93,78; truncamento 0 / 0 | Fase 1 |
| 13 | `fig_13_ttft_latencia.png` | TTFT e latência (ms), médias e medianas | TTFT mediano 8.165 / 8.631 ms; latência mediana 34.372 / 20.717 ms | Fase 1 |
| 14 | `fig_14_prefill_decodificacao.png` | Vazão de prefill (entrada) e decode (geração), tok/s | Entrada 182,43 / 174,83; Geração 20,53 / 20,13 | Fase 1 |
| 15 | `fig_15_potencia.png` | Potência média e pico na placa (W) | Média 15,91 / 13,44 W; Pico 20,40 / 20,20 W | Fase 1 |
| 16 | `fig_16_energia.png` | Energia registrada e por potência × duração (kJ) | Total 438,00 / 294,00 kJ no teste de 241 imagens | Fase 1 |
| 17 | `fig_17_sensibilidade_especificidade_fases.png` | Sensibilidade e especificidade por classe, Fase 1 → Fase 2 | Q4: 48,26→72,14 e 67,50→30,00; UD: 50,25→84,08 e 47,50→15,00 | Fases 1→2 |
| 18 | `fig_18_latencia_mediana_fases.png` | Latência mediana (s), Fase 1 → Fase 2 | Q4: 34,37→16,20 (−52,9%); UD: 20,72→14,58 (−29,6%) | Fases 1→2 |

> Colunas Q4/UD: `Q4_K_M` (conversão local) e `UD-Q4_K_XL` (origem Unsloth), conforme a Tabela 2 do artigo.

---

## 6. Proveniência e Observações

- **Proveniência:** as 18 figuras foram extraídas da mídia da sessão de edição do manuscrito (OnlyOffice) e são **as mesmas imagens embutidas em [`results/appendix/MedGemma_SBC_14.12.2026.pdf`](../results/appendix/MedGemma_SBC_14.12.2026.pdf)**.
- **Política do BRAX:** a grade da Figura 03 contém radiografias do BRAX; a distribuição de imagens do dataset permanece restrita aos **manifestos de identificadores** (CSV/JSON em `benchmark/manifests/` e Tabela S2 em `supplementary/`) — aqui viajam como figura do artigo, já presente no PDF do apêndice.
- **Observações nas legendas das imagens** (para regeneração futura, se desejado): a legenda da Figura 01 diz *"PRISMA v7"* (o protocolo do repositório e do funil é o **v8 — Saída Dupla**) e a caixa do referencial do sistema menciona *"AWQ, Jetson 15W"* (o texto do artigo não usa mais AWQ — ver CHANGELOG 0.4.3; os 15 W são da literatura, mantidos).