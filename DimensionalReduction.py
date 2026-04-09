from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
import pandas as pd
import matplotlib.pyplot as plt

# Dados de exemplo
dados = {
    'Característica 1': [2.5, 0.5, 2.2, 1.9, 3.1],
    'Característica 2': [1.0, 2.0, 1.5, 2.5, 1.8],
    'Característica 3': [3.0, 2.5, 2.0, 1.5, 2.8]
}

df = pd.DataFrame(dados)

# Padronizando os dados
scaler = StandardScaler()
df_scaled = scaler.fit_transform(df)

# Aplicando PCA
pca = PCA(n_components=2)
principalComponents = pca.fit_transform(df_scaled)

# Criando um DataFrame com os componentes principais
df_pca = pd.DataFrame(data=principalComponents, columns=['Componente Principal 1', 'Componente Principal 2'])

# Visualizando os componentes principais
plt.scatter(df_pca['Componente Principal 1'], df_pca['Componente Principal 2'])
plt.xlabel('Componente Principal 1')
plt.ylabel('Componente Principal 2')
plt.title('PCA dos Dados')
plt.savefig('meu_grafico_de_pca.png')
print("Gráfico salvo como 'meu_grafico_de_pca.png'")

# Exibindo a variância explicada por cada componente
print(f"Variância explicada por cada componente: {pca.explained_variance_ratio_}")