
# Projeto Aurora Siger: Análise de Telemetria e Decisão de Lançamento

Este projeto demonstra um sistema de análise de telemetria para a nave espacial Aurora Siger. O objetivo é simular a geração de dados de telemetria, desenvolver um algoritmo de verificação para decidir sobre o lançamento, realizar uma análise energética e, por fim, utilizar a inteligéncia artificial para uma análise mais aprofundada dos dados e mitigação de riscos.

## Estrutura do Projeto

O projeto está dividido nas seguintes seções:

*   **1.1 Organização e Descrição da Telemetria**: Geração de um dataset sintético de telemetria com a possibilidade de inserção de anomalias.
*   **1.2 Algoritmo de Verificação**: Pseudocódigo do algoritmo de decisão de lançamento.
*   **1.3 Script em Python**: Implementação em Python do algoritmo de verificação.
*   **1.4 Análise Energética**: Geração de dados sintéticos para análise de energia, estatísticas descritivas e visualização gráfica.
*   **1.5 Análise Assistida por IA**: Utilização de um modelo de IA (Gemini) para classificar, identificar anomalias e sugerir mitigações de risco com base nos dados de telemetria.
*   **1.6 Reflexão Crítica**: Discussão sobre ética, responsabilidade, impacto social e sustentabilidade tecnológica na exploração espacial.

---

## 1.1: Organização e Descrição da Telemetria

Esta seção foca na criação de um dataset sintético de telemetria para a nave Aurora Siger. Ele inclui diversos parâmetros cruciais para o monitoramento da nave, como temperaturas interna e externa, status da bateria (voltagem, corrente, SoC, capacidade), carga de potância, perdas de energia, pressão do tanque, integridade estrutural, status de módulos críticos, link de telemetria e autonomia estimada.

Anomalias são inseridas aleatoriamente em 10% dos dados para simular cenários de falha, que serão detectados pelo algoritmo de verificação.

**Código de Geração de Dados:**

```python
# Comandos para importar as bibliotecas em Python
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import os

# Configurações
n_rows = 500
start_time = datetime.now()
anomaly_rate = 0.1

# Gerar timestamps sequenciais
timestamps = [start_time + timedelta(minutes=i) for i in range(n_rows)]

# Gerar dados normais dentro das faixas
data = {
    'timestamp': timestamps,
    'internal_temp_c': np.random.uniform(18, 35, n_rows),
    'external_temp_c': np.random.uniform(-5, 30, n_rows),
    'battery_voltage_v': np.random.uniform(46, 52, n_rows),
    'battery_current_a': np.random.uniform(20, 120, n_rows),
    'battery_soc_percent': np.random.uniform(60, 100, n_rows),
    'battery_capacity_ah': np.random.uniform(80, 120, n_rows),
    'power_load_kw': np.random.uniform(5, 25, n_rows),
    'energy_loss_percent': np.random.uniform(2, 8, n_rows),
    'tank_pressure_bar': np.random.uniform(95, 145, n_rows),
    'structural_integrity': [1] * n_rows,
    'critical_modules_status': [1] * n_rows,
    'telemetry_link_status': [1] * n_rows,
    'estimated_autonomy_min': np.random.uniform(45, 180, n_rows),
    'anomalia_inserida': ['nao'] * n_rows
}

df = pd.DataFrame(data)

# Inserir anomalias (3% das linhas)
n_anomalies = int(n_rows * anomaly_rate)
anomaly_indices = np.random.choice(df.index, n_anomalies, replace=False)

for idx in anomaly_indices:
    df.at[idx, 'anomalia_inserida'] = 'sim'
    anomaly_type = np.random.choice(['temp', 'battery', 'pressure', 'integrity', 'modules', 'link'])

    if anomaly_type == 'temp':
        df.at[idx, 'internal_temp_c'] = np.random.uniform(45, 70)
    elif anomaly_type == 'battery':
        df.at[idx, 'battery_soc_percent'] = np.random.uniform(5, 25)
    elif anomaly_type == 'pressure':
        if np.random.rand() > 0.5:
            df.at[idx, 'tank_pressure_bar'] = np.random.uniform(40, 80)
        else:
            df.at[idx, 'tank_pressure_bar'] = np.random.uniform(160, 220)
    elif anomaly_type == 'integrity':
        df.at[idx, 'structural_integrity'] = 0
    elif anomaly_type == 'modules':
        df.at[idx, 'critical_modules_status'] = 0
    elif anomaly_type == 'link':
        df.at[idx, 'telemetry_link_status'] = 0

# Recalcular energy_available_kwh
df['energy_available_kwh'] = (df['battery_voltage_v'] * df['battery_capacity_ah'] * (df['battery_soc_percent'] / 100)) / 1000

# Recalcular launch_decision
def decide_launch(row):
    safe = (
        18 <= row['internal_temp_c'] <= 35 and
        -5 <= row['external_temp_c'] <= 30 and
        46 <= row['battery_voltage_v'] <= 52 and
        20 <= row['battery_current_a'] <= 120 and
        60 <= row['battery_soc_percent'] <= 100 and
        80 <= row['battery_capacity_ah'] <= 120 and
        5 <= row['power_load_kw'] <= 25 and
        2 <= row['energy_loss_percent'] <= 8 and
        95 <= row['tank_pressure_bar'] <= 145 and
        45 <= row['estimated_autonomy_min'] <= 180 and
        row['structural_integrity'] == 1 and
        row['critical_modules_status'] == 1 and
        row['telemetry_link_status'] == 1
    )
    return 'READY' if safe else 'ABORT'

df['launch_decision'] = df.apply(decide_launch, axis=1)

# Criar a pasta 'telemetria' se não existir
output_dir = './telemetria'
os.makedirs(output_dir, exist_ok=True)

# Salvar CSV na pasta 'telemetria'
output_filepath = os.path.join(output_dir, 'telemetria_aurora_anomalias.csv')
df.to_csv(output_filepath, index=False)
print(f"Dataset gerado com {n_anomalies} anomalias e salvo em {output_filepath}.")
df = pd.read_csv(output_filepath)
display(df.head())
```

**Saída:**

```
Dataset gerado com 50 anomalias e salvo em ./telemetria/telemetria_aurora_anomalias.csv.
```

| timestamp | internal_temp_c | external_temp_c | battery_voltage_v | battery_current_a | battery_soc_percent | battery_capacity_ah | power_load_kw | energy_loss_percent | tank_pressure_bar | structural_integrity | critical_modules_status | telemetry_link_status | estimated_autonomy_min | anomalia_inserida | energy_available_kwh | launch_decision |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 2026-03-25 02:49:59.865246 | 19.287346 | 3.539443 | 49.336465 | 93.308259 | 73.064560 | 97.472714 | 15.659972 | 7.917154 | 108.683072 | 1 | 1 | 1 | 96.082531 | nao | 3.513366 | READY |
| 2026-03-25 02:50:59.865246 | 18.047543 | -0.671049 | 46.295244 | 77.291771 | 82.352458 | 86.840742 | 23.364239 | 7.551724 | 114.773531 | 1 | 1 | 1 | 148.973941 | nao | 3.309062 | READY |
| 2026-03-25 02:51:59.865246 | 28.553214 | 23.972808 | 51.522933 | 55.437798 | 85.590163 | 118.895393 | 16.711800 | 4.805213 | 134.698059 | 1 | 1 | 1 | 143.606132 | nao | 6.225576 | READY |
| 2026-03-25 02:52:59.865246 | 23.544284 | 5.824117 | 46.732997 | 64.912628 | 91.314646 | 97.108256 | 12.352825 | 7.039600 | 127.350868 | 1 | 1 | 1 | 79.467817 | nao | 4.148154 | READY |
| 2026-03-25 02:53:59.865246 | 25.055983 | 22.093357 | 47.935105 | 111.455479 | 63.856980 | 105.748366 | 18.232386 | 5.613395 | 118.428786 | 1 | 1 | 1 | 104.939886 | nao | 3.229410 | READY |

---

## 1.2: Algoritmo de Verificação (Pseudocódigo)

O algoritmo `VerificacaoDecolagemAuroraSiger` processa cada linha de telemetria, calcula a energia disponível e avalia móltiplos parâmetros contra faixas de segurança predefinidas. Se qualquer um dos parâmetros estiver fora dessas faixas ou se houver falhas em sistemas críticos (integridade estrutural, módulos críticos, link de telemetria), a decisão de lançamento será "ABORTAR MISSÃO"; caso contrário, será "PRONTO PARA DECOLAR".

```pseudocode
ALGORITMO VerificacaoDecolagemAuroraSiger

ENTRADA: Dataset de Telemetria (CSV)
SAÍDA: Decisão de Lançamento (PRONTO PARA DECOLAR ou DECOLAGEM ABORTADA) para cada linha de telemetria

FUNÇÃO Principal(dataset_telemetria):
  PARA CADA linha NO dataset_telemetria:
    // 1. Interpretar dados de telemetria
    timestamp = linha.timestamp
    internal_temp_c = linha.internal_temp_c
    external_temp_c = linha.external_temp_c
    battery_voltage_v = linha.battery_voltage_v
    battery_current_a = linha.battery_current_a
    battery_soc_percent = linha.battery_soc_percent
    battery_capacity_ah = linha.battery_capacity_ah
    power_load_kw = linha.power_load_kw
    energy_loss_percent = linha.energy_loss_percent
    tank_pressure_bar = linha.tank_pressure_bar
    structural_integrity = linha.structural_integrity
    critical_modules_status = linha.critical_modules_status
    telemetry_link_status = linha.telemetry_link_status
    estimated_autonomy_min = linha.estimated_autonomy_min

    // 2. Calcular energy_available_kwh
    energy_available_kwh = (battery_voltage_v * battery_capacity_ah * battery_soc_percent / 100) / 1000

    // 3. Construir algoritmo de verificação (Decisão: PRONTO PARA DECOLAR ou DECOLAGEM ABORTADA)
    eh_seguro = VERDADEIRO

    // Verificar faixas de temperatura
    SE NOT (18 <= internal_temp_c <= 35) OU NOT (-5 <= external_temp_c <= 30) ENTÃO
      eh_seguro = FALSO
    FIM SE

    // Verificar faixas da bateria
    SE NOT (46 <= battery_voltage_v <= 52) OU NOT (20 <= battery_current_a <= 120) OU NOT (60 <= battery_soc_percent <= 100) OU NOT (80 <= battery_capacity_ah <= 120) ENTÃO
      eh_seguro = FALSO
    FIM SE

    // Verificar faixas de carga e perda de energia
    SE NOT (5 <= power_load_kw <= 25) OU NOT (2 <= energy_loss_percent <= 8) ENTÃO
      eh_seguro = FALSO
    FIM SE

    // Verificar faixa de pressão do tanque
    SE NOT (95 <= tank_pressure_bar <= 145) ENTÃO
      eh_seguro = FALSO
    FIM SE

    // Verificar faixas de autonomia estimada
    SE NOT (45 <= estimated_autonomy_min <= 180) ENTÃO
      eh_seguro = FALSO
    FIM SE

    // Verificar estados de integridade e módulos críticos
    SE structural_integrity == 0 OU critical_modules_status == 0 OU telemetry_link_status == 0 ENTÃO
      eh_seguro = FALSO
    FIM SE

    // Atribuir decisão de lançamento
    SE eh_seguro É VERDADEIRO ENTÃO
      linha.launch_decision = "READY"
    SENÃO
      linha.launch_decision = "ABORT"
    FIM SE

    // Atualizar energy_available_kwh na linha
    linha.energy_available_kwh = energy_available_kwh

  FIM PARA

  RETORNAR dataset_telemetria_atualizado
FIM FUNÇÃO
```

---

## 1.3: Script em Python

A implementação em Python do algoritmo de verificação processa o dataset gerado na Seção 1.1 e atribui uma decisão de lançamento a cada registro de telemetria.

**Código Python:**

```python
def verificar_decolagem(df):
    # Recalcular energy_available_kwh
    df["energy_available_kwh"] = (df["battery_voltage_v"] * df["battery_capacity_ah"] * (df["battery_soc_percent"] / 100)) / 1000

    def decide_launch(row):
        safe = (
            (18 <= row["internal_temp_c"] <= 35) and
            (-5 <= row["external_temp_c"] <= 30) and
            (46 <= row["battery_voltage_v"] <= 52) and
            (20 <= row["battery_current_a"] <= 120) and
            (60 <= row["battery_soc_percent"] <= 100) and
            (80 <= row["battery_capacity_ah"] <= 120) and
            (5 <= row["power_load_kw"] <= 25) and
            (2 <= row["energy_loss_percent"] <= 8) and
            (95 <= row["tank_pressure_bar"] <= 145) and
            (45 <= row["estimated_autonomy_min"] <= 180) and
            (row["structural_integrity"] == 1) and
            (row["critical_modules_status"] == 1) and
            (row["telemetry_link_status"] == 1)
        )
        return "PRONTO PARA DECOLAR" if safe else "ABORTAR MISSÃO"

    df["launch_decision"] = df.apply(decide_launch, axis=1)
    return df

if __name__ == "__main__":
    # Carregar o dataset com anomalias
    df_telemetria = pd.read_csv("./telemetria/telemetria_aurora_anomalias.csv")

    # Executar a verificação
    df_resultado = verificar_decolagem(df_telemetria)

    # Imprimir apenas o resultado final (contagem de READY/ABORT)
    print("Resultado Final:")
    counts = df_resultado["launch_decision"].value_counts()
    for label, count in counts.items():
        print(f"{label}    {count}")

    # Opcional: Salvar o dataset com as decisões atualizadas
    df_resultado.to_csv("./telemetria/telemetria_aurora_decisoes.csv", index=False)
    print("Resultados salvos no arquivo 'telemetria_aurora_decisoes.csv'")
```

**Saída:**

```
Resultado Final:
PRONTO PARA DECOLAR    450
ABORTAR MISSÃO    50
Resultados salvos no arquivo 'telemetria_aurora_decisoes.csv'
```

A saída mostra que, das 500 entradas de telemetria, 450 foram consideradas "PRONTO PARA DECOLAR" e 50 foram classificadas como "ABORTAR MISSÃO", o que corresponde ao número de anomalias inseridas artificialmente.

---

## 1.4: Análise Energética

Esta seção se dedica à análise dos parâmetros energéticos da nave. Um novo dataset sintético é gerado, desta vez com todos os parâmetros dentro das faixas seguras para focar na dinâmica de energia. São exibidas as primeiras linhas do dataset, estatísticas descritivas para as variáveis de energia e gráficos de linha da energia disponível e da carga de potância ao longo do tempo.

**Código de Geração de Dados e Análise:**

```python
# Configurações
n_rows = 500
start_time = datetime.now()

# Gerar timestamps sequenciais (intervalo de 1 minuto)
timestamps = [start_time + timedelta(minutes=i) for i in range(n_rows)]

# Gerar dados aleatórios dentro das faixas especificadas
data = {
    'timestamp': timestamps,
    'internal_temp_c': np.random.uniform(18, 35, n_rows),
    'external_temp_c': np.random.uniform(-5, 30, n_rows),
    'battery_voltage_v': np.random.uniform(46, 52, n_rows),
    'battery_current_a': np.random.uniform(20, 120, n_rows),
    'battery_soc_percent': np.random.uniform(60, 100, n_rows),
    'battery_capacity_ah': np.random.uniform(80, 120, n_rows),
    'power_load_kw': np.random.uniform(5, 25, n_rows),
    'energy_loss_percent': np.random.uniform(2, 8, n_rows),
    'tank_pressure_bar': np.random.uniform(95, 145, n_rows),
    'estimated_autonomy_min': np.random.uniform(45, 180, n_rows),
    'structural_integrity': [1] * n_rows,
    'critical_modules_status': [1] * n_rows,
    'telemetry_link_status': [1] * n_rows
}

df = pd.DataFrame(data)

# Cálculo: energy_available_kwh = (battery_voltage_v * battery_capacity_ah * battery_soc_percent/100) / 1000
df['energy_available_kwh'] = (df['battery_voltage_v'] * df['battery_capacity_ah'] * (df['battery_soc_percent'] / 100)) / 1000

# Decisão: READY se todas condições seguras forem atendidas, senão ABORT
# Como os valores gerados estão dentro das faixas seguras e os estados são fixos em 1, a decisão será READY.
# No entanto, para garantir a lógica, vamos aplicar a regra.
def decide_launch(row):
    # Critérios de segurança baseados nas faixas fornecidas
    safe = (
        18 <= row['internal_temp_c'] <= 35 and
        -5 <= row['external_temp_c'] <= 30 and
        46 <= row['battery_voltage_v'] <= 52 and
        20 <= row['battery_current_a'] <= 120 and
        60 <= row['battery_soc_percent'] <= 100 and
        80 <= row['battery_capacity_ah'] <= 120 and
        5 <= row['power_load_kw'] <= 25 and
        2 <= row['energy_loss_percent'] <= 8 and
        95 <= row['tank_pressure_bar'] <= 145 and
        45 <= row['estimated_autonomy_min'] <= 180 and
        row['structural_integrity'] == 1 and
        row['critical_modules_status'] == 1 and
        row['telemetry_link_status'] == 1
    )
    return 'READY' if safe else 'ABORT'

df['launch_decision'] = df.apply(decide_launch, axis=1)

# Reordenar colunas conforme solicitado
cols = [
    'timestamp', 'internal_temp_c', 'external_temp_c', 'battery_voltage_v',
    'battery_current_a', 'battery_soc_percent', 'battery_capacity_ah',
    'energy_available_kwh', 'power_load_kw', 'energy_loss_percent',
    'tank_pressure_bar', 'structural_integrity', 'critical_modules_status',
    'telemetry_link_status', 'estimated_autonomy_min', 'launch_decision'
]
df = df[cols]

# Salvar para CSV
df.to_csv('./telemetria/telemetria_sintetica.csv', index=False)
print("Dataset gerado com sucesso: telemetria_sintetica.csv")

# Carregar o dataset gerado na seção 1.4
df_energia = pd.read_csv('./telemetria/telemetria_sintetica.csv')

print("Primeiras 5 linhas do dataset de análise energética:")
display(df_energia.head())

print("Estatísticas descritivas para as variáveis de energia:")
energy_cols = ['battery_voltage_v', 'battery_current_a', 'battery_soc_percent', 'battery_capacity_ah', 'energy_available_kwh', 'power_load_kw', 'energy_loss_percent', 'estimated_autonomy_min']
display(df_energia[energy_cols].describe())

import matplotlib.pyplot as plt
import seaborn as sns

df_energia['timestamp'] = pd.to_datetime(df_energia['timestamp'])

plt.figure(figsize=(14, 6))
sns.lineplot(x='timestamp', y='energy_available_kwh', data=df_energia)
plt.title('Energia Disponível (kWh) ao Longo do Tempo')
plt.xlabel('Timestamp')
plt.ylabel('Energia Disponível (kWh)')
plt.grid(True)
plt.xticks(rotation=45)
plt.tight_layout()
plt.show()

plt.figure(figsize=(14, 6))
sns.lineplot(x='timestamp', y='power_load_kw', data=df_energia, color='red')
plt.title('Carga de Potância (kW) ao Longo do Tempo')
plt.xlabel('Timestamp')
plt.ylabel('Carga de Potância (kW)')
plt.grid(True)
plt.xticks(rotation=45)
plt.tight_layout()
plt.show()
```

**Saída:**

```
Dataset gerado com sucesso: telemetria_sintetica.csv
Primeiras 5 linhas do dataset de análise energética:
```

| timestamp | internal_temp_c | external_temp_c | battery_voltage_v | battery_current_a | battery_soc_percent | battery_capacity_ah | energy_available_kwh | power_load_kw | energy_loss_percent | tank_pressure_bar | structural_integrity | critical_modules_status | telemetry_link_status | estimated_autonomy_min | launch_decision |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 2026-03-25 03:00:27.568461 | 24.364402 | 26.398007 | 49.378275 | 57.576203 | 75.312154 | 91.803761 | 3.414338 | 21.050720 | 3.090332 | 100.999652 | 1 | 1 | 1 | 165.722513 | READY |
| 2026-03-25 03:01:27.568461 | 27.279768 | 20.354124 | 49.497558 | 104.996150 | 95.748366 | 98.406981 | 4.659976 | 13.931758 | 2.505085 | 138.835154 | 1 | 1 | 1 | 129.623438 | READY |
| 2026-03-25 03:02:27.568461 | 28.563969 | 28.257500 | 48.069153 | 114.779770 | 83.916172 | 114.394142 | 4.619047 | 10.970364 | 4.685934 | 135.590130 | 1 | 1 | 1 | 101.428795 | READY |
| 2026-03-25 03:03:27.568461 | 29.845014 | 12.062831 | 51.995966 | 62.656514 | 74.965879 | 107.031526 | 4.180293 | 6.786598 | 6.471694 | 101.997232 | 1 | 1 | 1 | 130.643213 | READY |
| 2026-03-25 03:04:27.568461 | 34.614631 | 10.021115 | 48.650893 | 55.459990 | 90.043594 | 105.748530 | 4.622549 | 24.162085 | 3.513832 | 126.852277 | 1 | 1 | 1 | 71.936081 | READY |

```
Estatísticas descritivas para as variáveis de energia:
```

| | battery_voltage_v | battery_current_a | battery_soc_percent | battery_capacity_ah | energy_available_kwh | power_load_kw | energy_loss_percent | estimated_autonomy_min |
|---|---|---|---|---|---|---|---|---|
| count | 500.000000 | 500.000000 | 500.000000 | 500.000000 | 500.000000 | 500.000000 | 500.000000 | 500.000000 |
| mean | 48.883713 | 70.088195 | 79.948270 | 99.782061 | 3.886071 | 14.996024 | 5.044161 | 113.111863 |
| std | 1.725916 | 28.790518 | 11.666986 | 11.458925 | 0.697415 | 5.750587 | 1.708871 | 38.656360 |
| min | 46.002933 | 20.016335 | 60.005118 | 80.017589 | 2.502011 | 5.006932 | 2.000057 | 45.021021 |
| 25% | 47.378033 | 44.200194 | 69.805202 | 89.658249 | 3.284206 | 9.940562 | 3.560645 | 79.790924 |
| 50% | 48.874133 | 70.187310 | 79.786520 | 99.965406 | 3.868778 | 15.011880 | 5.056093 | 113.250550 |
| 75% | 50.404245 | 95.109033 | 90.316824 | 109.845892 | 4.457813 | 20.001912 | 6.505707 | 146.126487 |
| max | 51.995966 | 119.957589 | 99.997576 | 119.990263 | 5.485906 | 24.999677 | 7.996452 | 179.983995 |

---

### Análise da Energia Disponível e Carga de Potância

Os gráficos a seguir ilustram a variação da energia disponível (kWh) e da carga de potância (kW) ao longo do tempo. Esses gráficos são cruciais para entender o perfil de consumo e a capacidade energética da nave, auxiliando no planejamento de missões e na detecção de desvios.

**Gráfico 1: Energia Disponível (kWh) ao Longo do Tempo**

![Energia Disponível (kWh) ao Longo do Tempo](<placeholder_for_energy_available_plot>)

**Gráfico 2: Carga de Potância (kW) ao Longo do Tempo**

![Carga de Potância (kW) ao Longo do Tempo](<placeholder_for_power_load_plot>)

---

## 1.5: Análise Assistida por IA

Esta seção emprega o modelo Gemini (AI) para realizar uma análise aprofundada dos dados de telemetria gerados, focando na classificação técnica dos parâmetros, identificação de anomalias críticas e sugestões de mitigação de risco. Esta abordagem demonstra como a IA pode complementar a análise humana para sistemas complexos.

**Código de Análise com IA:**

```python
import google.generativeai as genai
import os

# ❤❧ Chave de API configurada
GEMINI_API_KEY = "YOUR_GEMINI_API_KEY" # Substitua pela sua chave de API real

try:
    genai.configure(api_key=GEMINI_API_KEY)

    # ❦❧ Busca dinâmica pelo modelo disponível
    print("Buscando modelos compatíveis...")
    available_models = [m.name for m in genai.list_models() if 'generateContent' in m.supported_generation_methods]

    if not available_models:
        print("Erro: Nenhum modelo de geração de conteúdo disponível para esta chave.")
    else:
        # Tenta priorizar modelos flash ou pro, senão pega o primeiro da lista
        model_name = next((m for m in available_models if "flash" in m), available_models[0])
        print(f"Modelo selecionado: {model_name}")

        path_df = "/content/telemetria/telemetria_aurora_anomalias.csv"
        if os.path.exists(path_df):
            df = pd.read_csv(path_df)

            resumo = {
                "colunas": list(df.columns),
                "estatisticas": df.describe(include='all').fillna("").to_dict(),
                "amostra": df.head(10).to_dict()
            }

            prompt = f'''Você é um analista de dados especialista em telemetria espacial.
Analise os dados da nave Aurora Siger:
1. Classificação técnica dos parâmetros.
2. Identificação de anomalias críticas.
3. Sugestões de mitigação de risco.

DADOS:
{resumo}
'''

            print(f"Solicitando análise ao {model_name}...
")
            response = model.generate_content(prompt)

            print("--- RESULTADO DA ANÁLISE (GEMINI) ---")
            print(response.text)
        else:
            print(f"Erro: Arquivo {path_df} não encontrado.")

except Exception as e:
    print(f"Ocorreu um erro: {e}")
```

**Saída da Análise de IA (Gemini):**

```
Buscando modelos compatíveis...
Modelo selecionado: models/gemini-2.5-flash
Solicitando análise ao models/gemini-2.5-flash...

--- RESULTADO DA ANÁLISE (GEMINI) ---
Como analista de dados especialista em telemetria espacial da nave Aurora Siger, apresento a seguinte análise detalhada dos parâmetros fornecidos:

---

### Análise de Telemetria da Nave Aurora Siger

**Contexto:** Os dados fornecem estatísticas descritivas (mínimo, máximo, média, desvio padrão) para 500 amostras de telemetria, além de uma pequena amostra bruta. As colunas `anomalia_inserida` e `launch_decision` sugerem que foram simuladas condições anômalas que levaram a decisões de aborto de lançamento.

#### 1. Classificação Técnica dos Parâmetros

Os parâmetros da telemetria podem ser classificados em diferentes domínios técnicos cruciais para a operação de uma nave espacial:

*   **Temporal:**
    *   `timestamp`: Registro do tempo da coleta dos dados.
*   **Ambiental/Térmico:**
    *   `internal_temp_c`: Temperatura interna dos sistemas/módulos (Celsius).
    *   `external_temp_c`: Temperatura externa da nave (Celsius), exposta ao ambiente espacial.
*   **Sistema de Energia/Propulsão:**
    *   `battery_voltage_v`: Tensão da bateria principal (Volts).
    *   `battery_current_a`: Corrente da bateria (Ampères).
    *   `battery_soc_percent`: Estado de carga da bateria (percentual).
    *   `battery_capacity_ah`: Capacidade nominal/disponível da bateria (Ampère-hora).
    *   `power_load_kw`: Carga de energia atual demandada pela nave (quilowatts).
    *   `energy_loss_percent`: Percentual de perda de energia no sistema de potância.
    *   `energy_available_kwh`: Energia total disponível nas baterias (quilowatt-hora).
    *   `estimated_autonomy_min`: Autonomia estimada da nave com a energia atual (minutos).
    *   `tank_pressure_bar`: Pressão nos tanques (bar), provavelmente de propelente ou oxidante.
*   **Integridade Estrutural e de Sistemas:**
    *   `structural_integrity`: Integridade estrutural da nave (binário: 1=OK, 0=Falha).
    *   `critical_modules_status`: Status dos módulos críticos (binário: 1=OK, 0=Falha).
*   **Comunicação e Operacional:**
    *   `telemetry_link_status`: Status do link de telemetria (binário: 1=OK, 0=Perdido/Degradado).
    *   `anomalia_inserida`: Indicador de anomalia deliberadamente inserida (categórico: 'sim'/'nao').
    *   `launch_decision`: Decisão operacional baseada nos dados (categórico: 'READY'/'ABORT').

---

#### 2. Identificação de Anomalias Críticas

A análise dos dados estatísticos e da amostra revela as seguintes anomalias críticas e pontos de atenção:

*   **Integridade Estrutural (`structural_integrity`):**
    *   **Anomalia Crítica:** O valor mínimo é `0.0`, indicando uma **perda completa da integridade estrutural**. Este é um evento catastrófico que comprometeria a missão e a segurança da nave.
    *   `count`: 500, `min`: 0.0, `mean`: 0.986. Isso significa que 0.0 é um valor registrado em alguns momentos (500 * (1-0.986) = 7 eventos de falha).

*   **Status dos Módulos Críticos (`critical_modules_status`):**
    *   **Anomalia Crítica:** O valor mínimo é `0.0`, indicando a **falha de um ou mais módulos críticos**. A perda de funcionalidade de sistemas essenciais pode levar à interrupção da missão ou à perda da nave.
    *   `count`: 500, `min`: 0.0, `mean`: 0.986. Similar à integridade estrutural, indicando cerca de 7 eventos de falha.

*   **Status do Link de Telemetria (`telemetry_link_status`):
    *   **Anomalia Crítica:** O valor mínimo é `0.0`, indicando **perda total do link de telemetria**. Sem telemetria, a nave fica incontrolável, impossibilitando monitoramento e comando.
    *   `count`: 500, `min`: 0.0, `mean`: 0.976. Isso indica 12 eventos de perda de link (500 * (1-0.976) = 12).

*   **Estado de Carga da Bateria (`battery_soc_percent`):
    *   **Anomalia Crítica:** O valor mínimo é `7.43%`. Um SoC tão baixo é **extremamente crítico**, indicando que as baterias estão quase esgotadas, com risco iminente de desligamento de sistemas ou falha da missão.
    *   `mean`: 79.47%, `std`: 13.31%. O mínimo está bem abaixo da 25ª percentil (69.91%), confirmando ser um outlier crítico.

*   **Pressão dos Tanques (`tank_pressure_bar`):
    *   **Anomalia Crítica (Baixa Pressão):** O valor mínimo é `44.11 bar`. Dependendo do projeto do sistema de propulsão, uma pressão tão baixa pode indicar esgotamento de propelente, vazamento severo ou falha no sistema de pressurização, inviabilizando manobras.
    *   **Anomalia Crítica (Alta Pressão):** O valor máximo é `215.17 bar`. Uma pressão excessivamente alta pode indicar superaquecimento, falha de válvula de alívio ou sobrecarga, com risco de ruptura do tanque ou danos aos componentes.
    *   `mean`: 119.67 bar, `std`: 16.60 bar. Ambos os extremos são significativamente distantes da média e das percentis.

*   **Temperatura Interna (`internal_temp_c`):
    *   **Anomalia Potencialmente Crítica:** O valor máximo é `64.93°C`. Embora não seja necessariamente uma falha imediata, essa temperatura é bastante elevada para eletrônicos e pode indicar um mau funcionamento do sistema de controle térmico, excesso de carga de processamento ou proximidade de um limite de dano para componentes sensíveis.
    *   `mean`: 27.04°C, `std`: 6.41°C. O máximo está significativamente acima do 75º percentil (31.35°C).

*   **Tensão da Bateria (`battery_voltage_v`):
    *   **Anomalia Potencialmente Crítica:** O valor mínimo é `46.02V`. Para um sistema que opera em torno de 48.9V (média), 46V pode estar se aproximando do limite inferior seguro para a descarga da bateria, correlacionando-se com o baixo SoC.
    *   `mean`: 48.90V, `std`: 1.72V. O mínimo está abaixo da 25ª percentil (47.34V).

*   **Autonomia Estimada (`estimated_autonomy_min`):
    *   **Anomalia Potencialmente Crítica:** O valor mínimo é `45.07 min`. Uma autonomia tão baixa, especialmente se combinada com o baixo SoC e tensão, indica uma situação de emergãncia onde a nave tem pouquíssimo tempo de operação restante.

*   **Indicadores de Anomalia (`anomalia_inserida` e `launch_decision`):
    *   Os dados mostram 50 ocorrèncias de `anomalia_inserida = 'sim'` e 50 ocorrèncias de `launch_decision = 'ABORT'`. Isso confirma que as anomalias detectadas acima são reais e suficientemente graves para justificar a interrupção da operação/lançamento da nave. A correlação direta entre esses dois indica que o sistema de detecção e decisão está funcionando conforme esperado para estas anomalias simuladas.

---

#### 3. Sugestões de Mitigação de Risco

Com base nas anomalias identificadas, as seguintes sugestões de mitigação de risco são propostas:

*   **Para Integridade Estrutural (0.0):**
    *   **Monitoramento:** Implementar uma rede de sensores de deformação (strain gauges) e acelerômetros para detecção precoce de estresse ou danos estruturais.
    *   **Redundância/Reforço:** Analisar pontos críticos na estrutura para possível redundância ou materiais mais resistentes.
    *   **Procedimentos:** Desenvolver procedimentos automatizados de "safing" que desativem sistemas não essenciais e orientem a nave para minimizar o estresse estrutural ao detectar degradação.
    *   **Simulações:** Realizar testes de vibração, acústicos e de estresse térmico mais rigorosos pré-lançamento.

*   **Para Falha de Módulos Críticos (0.0):**
    *   **Redundância Ativa/Passiva:** Garantir que todos os módulos verdadeiramente "críticos" possuam backups redundantes (hot-standby ou cold-standby) com capacidade de failover automático ou remoto.
    *   **FDIR (Fault Detection, Isolation, and Recovery):** Desenvolver lógicas de FDIR a bordo para isolar o módulo defeituoso e ativar o backup sem intervenção terrestre imediata.
    *   **Testes de Injeção de Falha:** Realizar testes exaustivos onde falhas são intencionalmente inseridas para verificar a resiliència do sistema e a eficácia das lógicas de FDIR.

*   **Para Perda de Link de Telemetria (0.0):**
    *   **Sistemas de Comunicação Redundantes:** Utilizar módulos transponders e antenas com diferentes padrões de feixe (direcional e omnidirecional).
    *   **Sequèncias Autônomas de Recuperação:** Programar a nave com sequèncias autônomas que tentem restabelecer o link (ex: ciclo de energia dos transponders, reorientação da antena, uso de frequèncias de emergència) após um período de perda de contato.
    *   **Beacon de Emergència:** Implementar um modo de beacon de baixa potència que transmita dados mínimos de status e localização em caso de falha de comunicação principal.
    *   **Rede de Estações Terrestres Diversificada:** Utilizar uma rede global de estações terrestres para maximizar janelas de comunicação e reduzir pontos ónicos de falha.

*   **Para Baixo SoC da Bateria (7.4%), Baixa Tensão (46.0V) e Baixa Autonomia (45.0 min):**
    *   **Gestão de Energia Dinâmica:** Implementar um sistema de gerenciamento de energia a bordo que priorize cargas essenciais e realize o deslastreamento de carga (load shedding) automático ou remoto quando os níveis de energia caem abaixo de limites pré-definidos.
    *   **Otimização de Carregamento:** Otimizar a orientação da nave em relação ao sol para maximizar a captação de energia solar.
    *   **Hibenização/Modo Seguro:** Desenvolver modos de operação de baixa energia (hibernação ou modo seguro) que conservem energia para estender a autonomia em situações críticas.
    *   **Avaliação de Missão:** Reavaliar a capacidade de bateria e geração de energia solar para garantir que sejam adequadas para os perfis de missão mais demandantes.

*   **Para Pressão Anômala nos Tanques (44.11 bar e 215.17 bar):**
    *   **Sensores Redundantes:** Instalar módulos sensores de pressão nos tanques para validação cruzada dos dados e detecção de falha de sensor.
    *   **Válvulas de Alívio/Reguladores:** Implementar sistemas redundantes de válvulas de alívio para prevenir sobrepressão e reguladores de pressão para manter a pressão ideal.
    *   **Monitoramento Térmico:** Monitorar ativamente a temperatura dos tanques para identificar variações que possam afetar a pressão e implementar sistemas de aquecimento/resfriamento conforme necessário.
    *   **Detecção de Vazamento:** Integrar sensores de vazamento ou lógica de balanço de massa/pressão para detecção precoce de vazamentos.
    *   **Procedimentos de Emergència:** Desenvolver protocolos para despressurização controlada em caso de alta pressão ou uso de propelente alternativo/reserva em caso de baixa pressão.

*   **Para Alta Temperatura Interna (64.93°C):**
    *   **Sistema de Controle Térmico Ativo:** Otimizar o sistema de controle térmico com radiadores, louvers, heat pipes e heaters para manter a temperatura dentro dos limites operacionais.
    *   **Sensores de Temperatura Distribuídos:** Aumentar o número e a localização dos sensores de temperatura em módulos críticos para identificar hotspots.
    *   **Otimização de Hardware:** Utilizar componentes com maior tolerância térmica ou projetar para dissipação de calor mais eficiente.
    *   **Gerenciamento de Carga de Trabalho:** Implementar gerenciamento de carga de trabalho para reduzir a atividade de componentes que geram muito calor quando as temperaturas se aproximam dos limites.
    *   **Testes Térmicos:** Realizar testes de vácuo térmico e ciclos térmicos exaustivos para simular condições extremas em terra.

---

**Conclusão:**
Os dados apresentados para a nave Aurora Siger demonstram a presença de anomalias sérias, particularmente em áreas como integridade estrutural, status de módulos críticos, comunicação e gerenciamento de energia/propulsão. A forte correlação entre `anomalia_inserida='sim'` e `launch_decision='ABORT'` indica que o sistema de detecção de anomalias está funcionando, mas as anomalias em si representam riscos significativos. A implementação das mitigações propostas é crucial para garantir a segurança da missão e a longevidade da nave.
```

---

## 1.6: Reflexão Crítica

A exploração espacial, exemplificada pela missão da nave Aurora Siger, transcende os limites da engenharia e da ciència, adentrando o campo das responsabilidades éticas e da sustentabilidade. A decisão de lançar uma nave ao espaço não é meramente um cálculo técnico de viabilidade, mas uma ponderação complexa de valores, riscos e impactos de longo prazo.

## Ética e Responsabilidade

A ética na exploração espacial exige um compromisso inabalável com a segurança e o bem-estar. Isso se manifesta em diversas frentes:

*   **Transparència e Prestação de Contas:** É fundamental que todas as etapas da missão, desde o planejamento até a execução e os resultados, sejam conduzidas com transparència. A comunicação clara e honesta com o póblico e as partes interessadas é crucial para construir confiança e garantir a responsabilidade. Erros e falhas devem ser analisados abertamente para aprendizado e melhoria contínua.

*   **Priorização da Segurança:** A segurança da tripulação (se houver), dos ativos e do ambiente espacial deve ser a prioridade máxima. Isso implica em testes rigorosos, protocolos de segurança robustos e um sistema de verificação como o implementado para a Aurora Siger, que prioriza a detecção de anomalias e a decisão de abortar o lançamento em caso de risco. A vida humana e o investimento em tecnologia são inestimáveis, e sua proteção deve guiar todas as decisões.

*   **Justiça e Acesso:** A exploração espacial, com seus vastos recursos e conhecimentos gerados, deve buscar a justiça em sua distribuição de benefícios. Isso inclui garantir que os avanços tecnológicos resultantes sejam acessíveis e úteis para toda a humanidade, e que os riscos associados não recaiam desproporcionalmente sobre comunidades ou nações menos privilegiadas. O espaço é um bem comum, e seu uso deve ser equitativo.

## Impacto Social da Exploração Espacial

O impacto social da exploração espacial é multifacetado e profundo:

*   **Inspiração e Avanço Tecnológico:** Missões como a da Aurora Siger tèm o poder de inspirar gerações, fomentando o interesse em ciència, tecnologia, engenharia e matemática (STEM). Os desafios da exploração espacial impulsionam a inovação, resultando em tecnologias que beneficiam a vida na Terra, desde avanços em medicina e materiais até sistemas de comunicação e monitoramento ambiental.

*   **Alocação de Recursos e Prioridades:** A exploração espacial demanda investimentos financeiros e intelectuais significativos. É uma discussão social importante ponderar se esses recursos estão sendo alocados de forma otimizada, considerando as necessidades urgentes na Terra, como a erradicação da pobreza, a saúde global e a proteção ambiental. Um equilíbrio deve ser buscado entre a busca pelo desconhecido e a resolução de problemas terrestres.

*   **Militarização e Geopolítica:** O espaço tem se tornado um domínio cada vez mais estratégico, levantando preocupações sobre a militarização e suas implicações geopolíticas. É essencial promover a cooperação internacional e o uso pacífico do espaço, evitando conflitos e garantindo que a exploração espacial sirva aos interesses de toda a humanidade, e não apenas de potèncias individuais.

## Sustentabilidade Tecnológica

A sustentabilidade na exploração espacial é um imperativo para garantir a viabilidade de futuras missões e a preservação do ambiente espacial:

*   **Redução do Lixo Espacial:** O crescente número de satélites e detritos em órbita representa uma ameaça significativa para futuras missões e para a infraestrutura espacial existente. É crucial desenvolver e implementar tecnologias para a remoção de lixo espacial, bem como projetar naves e satélites com capacidade de desorbitação ou reutilização ao final de sua vida ótil.

*   **Uso Eficiente de Recursos:** A busca por materiais mais leves, duráveis e eficientes em termos energéticos é fundamental. Isso inclui o desenvolvimento de sistemas de propulsão mais sustentáveis, a utilização de recursos in-situ (como a água em asteroides ou na Lua) e a minimização do consumo de recursos terrestres não renováveis.

*   **Energias Limpas e Autossuficiència:** A dependència de combustíveis fósseis para lançamentos e operações espaciais é um desafio. O investimento em energias limpas, como a solar e a nuclear (com segurança rigorosa), e o desenvolvimento de sistemas que permitam a autossuficiència energética no espaço são passos cruciais para uma exploração mais sustentável.

Em suma, a missão Aurora Siger, como qualquer empreendimento espacial, deve ser guiada por uma bússura ética e um compromisso com a sustentabilidade. A capacidade de explorar o cosmos vem acompanhada da responsabilidade de fazè-lo de forma consciente, justa e com respeito ao nosso planeta e ao universo que buscamos compreender.

---

## Como Executar o Código

Para executar este projeto em um ambiente Google Colab (ou Jupyter Notebook compatível), siga os passos abaixo:

1.  **Abra o Notebook:** Abra o arquivo `.ipynb` deste projeto no Google Colab.
2.  **Executar as Células:**
    *   **Seção 1.1 e 1.3 (Geração de Dados e Verificação):**
        *   Execute as células de código na seção `1.1: Organização e Descrição da Telemetria` para gerar o dataset `telemetria_aurora_anomalias.csv`.
        *   Execute as células de código na seção `1.3: Script em Python` para aplicar o algoritmo de verificação e gerar o `telemetria_aurora_decisoes.csv`, mostrando a contagem de decisões "PRONTO PARA DECOLAR" e "ABORTAR MISSÃO".
    *   **Seção 1.4 (Análise Energética):**
        *   Execute as células de código na seção `1.4: Análise energética`. Isso criará o arquivo `telemetria_sintetica.csv`, exibirá as primeiras linhas e estatísticas descritivas, e gerará os gráficos de "Energia Disponível" e "Carga de Potència" ao longo do tempo.
    *   **Seção 1.5 (Análise Assistida por IA):**
        *   **Obtenha sua Chave de API Gemini:** Acesse o [Google AI Studio](https://aistudio.google.com/app/apikey) para gerar uma chave de API para o Gemini.
        *   **Configure a Chave:** Substitua `"YOUR_GEMINI_API_KEY"` no código da célula por sua chave de API real.
        *   Execute a célula de código na seção `1.5: Análise Assistida por IA` para obter a análise gerada pelo modelo Gemini.
3.  **Visualizar os Resultados:** Os outputs das células, incluindo DataFrames, impressões no console e gráficos, serão exibidos diretamente no notebook. Os arquivos CSV gerados (`telemetria_aurora_anomalias.csv`, `telemetria_aurora_decisoes.csv`, `telemetria_sintetica.csv`) serão salvos na pasta `./telemetria` dentro do ambiente do Colab.
