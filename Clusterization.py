import pandas as pd
from sklearn.cluster import KMeans
import matplotlib.pyplot as plt

# Dados de exemplo
dados = {
    'Idade': [25, 30, 35, 40, 45],
    'Renda Anual (milhares)': [40, 30, 35, 60, 55],
    'Pontuação de Gastos': [30, 40, 50, 20, 30]
}

df = pd.DataFrame(dados)
print(df)

# Utilizando o método Elbow para determinar o número ideal de clusters
wcss = []
for i in range(1, 6):
    kmeans = KMeans(n_clusters = i, init = 'k-means++', n_init = 10, random_state = 42)
    kmeans.fit(df)
    wcss.append(kmeans.inertia_)

# Plotando o gráfico do método Elbow
plt.plot(range(1, 6), wcss)
plt.title('Método Elbow')
plt.xlabel('Número de Clusters')
plt.ylabel('WCSS')
plt.savefig('meu_grafico_de_clusters.png')
print("Gráfico salvo como 'meu_grafico_de_clusters.png'")

# Treinando o modelo KMeans
kmeans = KMeans(n_clusters = 3, init = 'k-means++', n_init = 'auto', random_state = 42)
y_kmeans = kmeans.fit_predict(df)

# Adicionando a coluna de clusters ao DataFrame
df['Cluster'] = y_kmeans

print(df)