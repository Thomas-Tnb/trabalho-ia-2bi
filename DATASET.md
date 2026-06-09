# 📊 Documentação do Dataset: Heart Disease (Cleveland)

### 1. Dataset Utilizado e Origem dos Dados

O conjunto de dados utilizado neste projeto é o **Heart Disease Dataset**, uma base bem popular na comunidade de aprendizado de máquina, hospedado originalmente pelo repositório de IA da **UCI (University of California, Irvine)**.

Embora o banco de dados original reúna registros de quatro instituições globais (Cleveland, Hungria, Suíça e Long Beach),optamos estrategicamente por utilizar **apenas o subconjunto da Cleveland Clinic Foundation (Ohio, EUA)**, sob a supervisão do Dr. Robert Detrano.

### 2. Por que decidimos usar apenas os dados de Cleveland ?

As bases da Suíça e de Long Beach apresentam mais de 90% de dados faltantes (_missing values_) em atributos preditivos cruciais, como o resultado da talassemia e o número de vasos principais. A inclusão desses dados internacionais exigiria técnicas agressivas de imputação artificial, o que introduziria ruído estatístico, prejudicando o hiperplano de separação do SVM e a pureza dos nós da Árvore de Decisão. Portanto, focamos na base de Cleveland por sua alta integridade e confiabilidade clínica.

### 📥 Instruções para Obtenção do Dataset

O dataset é consumido diretamente de forma automatizada no código-fonte do projeto através da URL oficial pública:
`https://archive.ics.uci.edu/ml/machine-learning-databases/heart-disease/processed.cleveland.data`

Link para saber mais sobre o dataset no site da UCI :
`https://archive.ics.uci.edu/dataset/45/heart+disease`

---

### 3. Quantidade de Registros ou Amostras

- **Total de amostras originais:** 303 pacientes.
- **Amostras após tratamento de valores nulos:** 297 pacientes.

---

### 4. Principais Atributos ou Características

O dataset original contém 76 colunas, porém muitas das colunas contém dados administrativos do hospital ou exames redundantes, os próprios pesquisadores originais do estudo publicaram que, embora tenham coletado 76 variáveis clínicas dos pacientes, a esmagadora maioria dos artigos científicos e experimentos práticos de IA utiliza apenas esses 13 atributos específicos por serem os fatores de risco clínicos mais consolidados pela medicina. Portanto o próprio instituto já nos disponibiliza um dataset mais compacto com as colunas mais relevantes. Os dados originais foram traduzidos para o Português para melhorar a legibilidade no código e nas visualizações gráficas. Os 13 atributos preditivos utilizados são:

| Atributo em PT-BR           | Tipo       | Descrição                                                                        |
| :-------------------------- | :--------- | :------------------------------------------------------------------------------- |
| `idade`                     | Numérico   | Idade do paciente em anos.                                                       |
| `sexo`                      | Categórico | Sexo do paciente (1 = Masculino; 0 = Feminino).                                  |
| `tipo_dor_peito`            | Categórico | Tipo de dor torácica (valores de 1 a 4, onde 4 é assintomático).                 |
| `pressao_arterial_repouso`  | Numérico   | Pressão arterial em repouso (em mm Hg na admissão hospitalar).                   |
| `colesterol_serico`         | Numérico   | Colesterol sérico medido em mg/dl.                                               |
| `acucar_sangue_jejum`       | Categórico | Açúcar no sangue em jejum > 120 mg/dl (1 = Verdadeiro; 0 = Falso).               |
| `eletrocardiograma_repouso` | Categórico | Resultados do eletrocardiograma em repouso (valores 0, 1 ou 2).                  |
| `frequencia_cardiaca_max`   | Numérico   | Frequência cardíaca máxima atingida durante o teste de esforço.                  |
| `angina_por_exercicio`      | Categórico | Angina induzida pelo exercício físico (1 = Sim; 0 = Não).                        |
| `depressao_st_exame`        | Numérico   | Depressão do segmento ST induzida por exercício em relação ao repouso.           |
| `inclinacao_segmento_st`    | Categórico | A inclinação do segmento ST de pico do exercício (valores 1, 2 ou 3).            |
| `numero_vasos_principais`   | Numérico   | Número de vasos principais (0-3) coloridos por fluoroscopia.                     |
| `resultado_talassemia`      | Categórico | Exame de Talassemia (3 = Normal; 6 = Defeito corrigido; 7 = Defeito reversível). |

---

### 5. Variável Alvo (Target)

- **Nome original:** `num`
- **Nome mapeado:** `target`
- **Descrição:** Indica a presença de doença cardíaca no paciente.
- **Mapeamento Binário:** A variável original continha valores de 0 (saudável) a 4 (estágios da doença). Para viabilizar uma classificação binária robusta usando SVM e Árvore de Decisão, os dados foram mapeados em:
  - **0:** Paciente Saudável (Ausência de doença).
  - **1:** Paciente Doente (Presença de doença cardíaca detectada).

---

### 6. Tratamento ou Preparação Realizada nos Dados

1. **Limpeza de Dados Faltantes:** Identificação e remoção de 6 registros que continham interrogações (`?`) nas colunas `numero_vasos_principais` e `resultado_talassemia`. Por representarem menos de 2% do dataset, a remoção direta foi preferida para não enviesar os modelos.
2. **Binarização do Alvo:** Conversão da escala multiclasse (0 a 4) para formato binário (0 e 1).
3. **Codificação Categórica (One-Hot Encoding):** Transformação das variáveis categóricas (`tipo_dor_peito`, `eletrocardiograma_repouso`, `inclinacao_segmento_st` e `resultado_talassemia`) em colunas binárias (_dummies_) para impedir que os modelos interpretem os números de identificação como grandezas matemáticas ordinais.
4. **Padronização de Escala (Apenas para SVM):** Aplicação do método `StandardScaler` do Scikit-Learn para reescalar os atributos numéricos (como colesterol e idade) para média 0 e variância 1. Este passo impede que atributos com valores numéricos altos dominem o cálculo do hiperplano do SVM.

---

### 7. Divisão entre Treino e Teste

O dataset tratado foi dividido utilizando uma amostragem estratificada baseada na proporção da variável alvo (`stratify=y`), garantindo que tanto o conjunto de treinamento quanto o de testes possuam a mesma proporção de pacientes saudáveis e doentes:

- **Proporção:** 80% para Treinamento e 20% para Teste.
- **Quantidade de Amostras de Treino:** 237 registros.
- **Quantidade de Amostras de Teste:** 60 registros.
