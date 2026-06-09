import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.svm import SVC
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score

# ==========================================
# Carregando o dataset ( baixando direto do site da UCI )
# ==========================================
url = "https://archive.ics.uci.edu/ml/machine-learning-databases/heart-disease/processed.cleveland.data"

# O arquivo original não tem cabeçalho, então definimos os nomes das colunas
colunas_originais = ['age', 'sex', 'cp', 'trestbps', 'chol', 'fbs', 'restecg', 
           'thalach', 'exang', 'oldpeak', 'slope', 'ca', 'thal', 'num']

df = pd.read_csv(url, names=colunas_originais, na_values="?")

#nomes mais amigáveis
traducao_colunas = {
    'age': 'idade',
    'sex': 'sexo',
    'cp': 'tipo_dor_peito',
    'trestbps': 'pressao_arterial_repouso',
    'chol': 'colesterol_serico',
    'fbs': 'acucar_sangue_jejum',
    'restecg': 'eletrocardiograma_repouso',
    'thalach': 'frequencia_cardiaca_max',
    'exang': 'angina_por_exercicio',
    'oldpeak': 'depressao_st_exame',
    'slope': 'inclinacao_segmento_st',
    'ca': 'numero_vasos_principais',
    'thal': 'resultado_talassemia'
}
df = df.rename(columns=traducao_colunas)

# Tratando valores ausentes
df = df.dropna()

colunas_categoricas = ['tipo_dor_peito', 'eletrocardiograma_repouso', 'resultado_talassemia', 'inclinacao_segmento_st']

# Transforma categorias em colunas 0 e 1 separadas
df = pd.get_dummies(df, columns=colunas_categoricas, drop_first=True)

# Na coluna 'num', 0 significa saudável e valores de 1 a 4 indicam problemas cardíacos.
# Transformando 0 ou 1 para facilitar (saudável ou não)
df['target'] = df['num'].apply(lambda x: 1 if x > 0 else 0)
df = df.drop(columns=['num'])

print("--- Primeiras linhas do Dataset ---")
print(df.head())

# Separando atributos e variável alvo
X = df.drop(columns=['target'])
y = df['target']

# Divisão entre Treino (80%) e Teste (20%)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

# O SVM exige dados padronizados (média 0, variância 1)
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)


# ==========================================
# ÁRVORE DE DECISÃO
# ==========================================
modelo_tree = DecisionTreeClassifier(
    criterion='entropy', # usa entropia para decidir ordem das "perguntas"        
    max_depth=3,        
    random_state=42
)

modelo_tree.fit(X_train, y_train) # Árvores não dependem obrigatoriamente de escala, usamos X_train normal

y_pred_tree = modelo_tree.predict(X_test)

# ==========================================
# SVM
# ==========================================
modelo_svm = SVC(kernel='linear', random_state=42)
modelo_svm.fit(X_train_scaled, y_train) # IMPORTANTE: Usando os dados padronizados!

y_pred_svm = modelo_svm.predict(X_test_scaled)



# ==========================================
#   AVALIAÇÃO E GRÁFICOS
# ==========================================
print("\n================ ACURÁCIA DOS MODELOS ================")
print(f"Árvore de Decisão: {accuracy_score(y_test, y_pred_tree):.4f}")
print(f"SVM:               {accuracy_score(y_test, y_pred_svm):.4f}")

# Gerando as matrizes de confusão gráficas
fig, ax = plt.subplots(1, 2, figsize=(12, 5))

# Matriz Árvore
cm_tree = confusion_matrix(y_test, y_pred_tree)
sns.heatmap(cm_tree, annot=True, fmt='d', cmap='Blues', ax=ax[0],
            xticklabels=['Saudável', 'Doente'], yticklabels=['Saudável', 'Doente'])
ax[0].set_title('Matriz de Confusão - Árvore de Decisão')
ax[0].set_xlabel('Predito')
ax[0].set_ylabel('Real')

# Matriz SVM
cm_svm = confusion_matrix(y_test, y_pred_svm)
sns.heatmap(cm_svm, annot=True, fmt='d', cmap='Greens', ax=ax[1],
            xticklabels=['Saudável', 'Doente'], yticklabels=['Saudável', 'Doente'])
ax[1].set_title('Matriz de Confusão - SVM')
ax[1].set_xlabel('Predito')
ax[1].set_ylabel('Real')

plt.tight_layout()
plt.savefig('matrizes_confusao.png')
plt.show()

# Gerando relatório detalhado de métricas (Acurácia, Precisão, Recall, F1)
print("\n--- Relatório Árvore de Decisão ---")
print(classification_report(y_test, y_pred_tree))

print("\n--- Relatório SVM ---")
print(classification_report(y_test, y_pred_svm))

# Gerando a árvore visualmente
plt.figure(figsize=(20,10))
plot_tree(modelo_tree, feature_names=X.columns, class_names=['Saudável', 'Doente'], filled=True, rounded=True)
plt.savefig('estrutura_arvore.png')
plt.show()