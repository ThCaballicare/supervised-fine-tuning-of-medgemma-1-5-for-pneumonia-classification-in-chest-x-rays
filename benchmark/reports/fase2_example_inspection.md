# Inspeção de exemplos — Fase 2, Estágio 2

Autoverificação (parser v2 da Fase 1): treino 19480/19480 OK · validação 3668/3668 OK · falhas: 0

## Contagens por cenário

| Cenário | Treino | Falhas |
|---|---|---|
| neg_clean | 12393 | 0 |
| neg_other | 2217 | 0 |
| pos_both | 303 | 0 |
| pos_single | 4567 | 0 |
| val | 3668 | 0 |

## Amostra (8 exemplos de treino)

### [neg_clean] paciente `id_0a96fc39-6c24b240-c6064f98-730f7f9a-068fc458` (linha 22900)

**user (PROMPT_TEMPLATE literal da Fase 1):**

```text
Analise esta radiografia de tórax e avalie a presença de pneumonia.
Primeiro, descreva objetivamente seus achados radiográficos dentro das tags <think> e </think>.
Em seguida, forneça exclusivamente o diagnóstico final em JSON dentro das tags <answer> e </answer>, seguindo exatamente este formato:
{"pneumonia": "presente" ou "ausente", "confianca": "alta", "media" ou "baixa", "achado_principal": "resumo curto"}
```

**assistant (alvo):**

```text
<think>
Avaliação sistemática da radiografia de tórax. Campos pulmonares limpos, sem consolidação focal e sem opacidades parenquimatosas. Seios costofrênicos sem derrame pleural ou pneumotórax. Silhueta cardiomediastinal e esqueleto torácico preservados. Ausência de achados sugestivos de pneumonia.
</think>
<answer>
{"pneumonia": "ausente", "confianca": "alta", "achado_principal": "campos pulmonares limpos"}
</answer>
```

### [neg_clean] paciente `id_0a9bd88b-690ca958-10326b4d-a898e49d-15ffc23a` (linha 21536)

**user (PROMPT_TEMPLATE literal da Fase 1):**

```text
Analise esta radiografia de tórax e avalie a presença de pneumonia.
Primeiro, descreva objetivamente seus achados radiográficos dentro das tags <think> e </think>.
Em seguida, forneça exclusivamente o diagnóstico final em JSON dentro das tags <answer> e </answer>, seguindo exatamente este formato:
{"pneumonia": "presente" ou "ausente", "confianca": "alta", "media" ou "baixa", "achado_principal": "resumo curto"}
```

**assistant (alvo):**

```text
<think>
Avaliação sistemática da radiografia de tórax. Campos pulmonares limpos, sem consolidação focal e sem opacidades parenquimatosas. Seios costofrênicos sem derrame pleural ou pneumotórax. Silhueta cardiomediastinal e esqueleto torácico preservados. Ausência de achados sugestivos de pneumonia.
</think>
<answer>
{"pneumonia": "ausente", "confianca": "alta", "achado_principal": "campos pulmonares limpos"}
</answer>
```

### [pos_single] paciente `id_0aa23cf1-d0bb5ea8-00861567-3e2eee47-a2da32c7` (linha 17627)

**user (PROMPT_TEMPLATE literal da Fase 1):**

```text
Analise esta radiografia de tórax e avalie a presença de pneumonia.
Primeiro, descreva objetivamente seus achados radiográficos dentro das tags <think> e </think>.
Em seguida, forneça exclusivamente o diagnóstico final em JSON dentro das tags <answer> e </answer>, seguindo exatamente este formato:
{"pneumonia": "presente" ou "ausente", "confianca": "alta", "media" ou "baixa", "achado_principal": "resumo curto"}
```

**assistant (alvo):**

```text
<think>
Avaliação sistemática da radiografia de tórax. Observam-se sinais de consolidação pulmonar, compatíveis com processo alveolar. O conjunto dos achados é compatível com pneumonia.
</think>
<answer>
{"pneumonia": "presente", "confianca": "media", "achado_principal": "consolidação pulmonar"}
</answer>
```

### [pos_single] paciente `id_0aa23cf1-d0bb5ea8-00861567-3e2eee47-a2da32c7` (linha 23023)

**user (PROMPT_TEMPLATE literal da Fase 1):**

```text
Analise esta radiografia de tórax e avalie a presença de pneumonia.
Primeiro, descreva objetivamente seus achados radiográficos dentro das tags <think> e </think>.
Em seguida, forneça exclusivamente o diagnóstico final em JSON dentro das tags <answer> e </answer>, seguindo exatamente este formato:
{"pneumonia": "presente" ou "ausente", "confianca": "alta", "media" ou "baixa", "achado_principal": "resumo curto"}
```

**assistant (alvo):**

```text
<think>
Avaliação sistemática da radiografia de tórax. Observam-se sinais de consolidação pulmonar, compatíveis com processo alveolar. O conjunto dos achados é compatível com pneumonia.
</think>
<answer>
{"pneumonia": "presente", "confianca": "media", "achado_principal": "consolidação pulmonar"}
</answer>
```

### [pos_single] paciente `id_0aa25c32-eda52537-4bba9c90-5910118c-8b6437b8` (linha 25799)

**user (PROMPT_TEMPLATE literal da Fase 1):**

```text
Analise esta radiografia de tórax e avalie a presença de pneumonia.
Primeiro, descreva objetivamente seus achados radiográficos dentro das tags <think> e </think>.
Em seguida, forneça exclusivamente o diagnóstico final em JSON dentro das tags <answer> e </answer>, seguindo exatamente este formato:
{"pneumonia": "presente" ou "ausente", "confianca": "alta", "media" ou "baixa", "achado_principal": "resumo curto"}
```

**assistant (alvo):**

```text
<think>
Avaliação sistemática da radiografia de tórax. Observam-se sinais de opacidade pulmonar, compatíveis com processo alveolar. Registram-se ainda: cardiomegalia. O conjunto dos achados é compatível com pneumonia.
</think>
<answer>
{"pneumonia": "presente", "confianca": "media", "achado_principal": "opacidade pulmonar"}
</answer>
```

### [pos_single] paciente `id_0aa25c32-eda52537-4bba9c90-5910118c-8b6437b8` (linha 33344)

**user (PROMPT_TEMPLATE literal da Fase 1):**

```text
Analise esta radiografia de tórax e avalie a presença de pneumonia.
Primeiro, descreva objetivamente seus achados radiográficos dentro das tags <think> e </think>.
Em seguida, forneça exclusivamente o diagnóstico final em JSON dentro das tags <answer> e </answer>, seguindo exatamente este formato:
{"pneumonia": "presente" ou "ausente", "confianca": "alta", "media" ou "baixa", "achado_principal": "resumo curto"}
```

**assistant (alvo):**

```text
<think>
Avaliação sistemática da radiografia de tórax. Observam-se sinais de opacidade pulmonar, compatíveis com processo alveolar. Registram-se ainda: cardiomegalia. O conjunto dos achados é compatível com pneumonia.
</think>
<answer>
{"pneumonia": "presente", "confianca": "media", "achado_principal": "opacidade pulmonar"}
</answer>
```

### [neg_clean] paciente `id_0aa348bc-d7a12998-e7e05381-3d351838-37c8b674` (linha 29041)

**user (PROMPT_TEMPLATE literal da Fase 1):**

```text
Analise esta radiografia de tórax e avalie a presença de pneumonia.
Primeiro, descreva objetivamente seus achados radiográficos dentro das tags <think> e </think>.
Em seguida, forneça exclusivamente o diagnóstico final em JSON dentro das tags <answer> e </answer>, seguindo exatamente este formato:
{"pneumonia": "presente" ou "ausente", "confianca": "alta", "media" ou "baixa", "achado_principal": "resumo curto"}
```

**assistant (alvo):**

```text
<think>
Avaliação sistemática da radiografia de tórax. Campos pulmonares limpos, sem consolidação focal e sem opacidades parenquimatosas. Seios costofrênicos sem derrame pleural ou pneumotórax. Silhueta cardiomediastinal e esqueleto torácico preservados. Ausência de achados sugestivos de pneumonia.
</think>
<answer>
{"pneumonia": "ausente", "confianca": "alta", "achado_principal": "campos pulmonares limpos"}
</answer>
```

### [neg_clean] paciente `id_0aa9fef6-52ded47c-dc7d67ee-c6c395ab-e534b8a8` (linha 7278)

**user (PROMPT_TEMPLATE literal da Fase 1):**

```text
Analise esta radiografia de tórax e avalie a presença de pneumonia.
Primeiro, descreva objetivamente seus achados radiográficos dentro das tags <think> e </think>.
Em seguida, forneça exclusivamente o diagnóstico final em JSON dentro das tags <answer> e </answer>, seguindo exatamente este formato:
{"pneumonia": "presente" ou "ausente", "confianca": "alta", "media" ou "baixa", "achado_principal": "resumo curto"}
```

**assistant (alvo):**

```text
<think>
Avaliação sistemática da radiografia de tórax. Campos pulmonares limpos, sem consolidação focal e sem opacidades parenquimatosas. Seios costofrênicos sem derrame pleural ou pneumotórax. Silhueta cardiomediastinal e esqueleto torácico preservados. Ausência de achados sugestivos de pneumonia.
</think>
<answer>
{"pneumonia": "ausente", "confianca": "alta", "achado_principal": "campos pulmonares limpos"}
</answer>
```
