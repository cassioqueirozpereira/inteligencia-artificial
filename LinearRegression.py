import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
# import matplotlib.pyplot as plt

# Dados de exemplo
dados = {
    'Área (m²)': [100, 150, 90, 120, 110],
    'Quartos': [3, 4, 2, 3, 2],
    'Distância até o centro (km)': [5, 3, 7, 2, 6],
    'Idade (Anos)': [10, 5, 12, 8, 6],
    'Valor de Venda (milhares)': [500, 700, 400, 550, 450]
}

# Convertendo em DataFrame
df = pd.DataFrame(dados)
print(df)

# Dividindo os dados em variáveis independentes (x) e dependentes (y)
x = df[['Área (m²)', 'Quartos', 'Distância até o centro (km)', 'Idade (Anos)']]
y = df['Valor de Venda (milhares)']

# Dividindo os dados em conjunto de treino e teste
x_train, x_teste, y_train, y_test = train_test_split(x, y, test_size=0.2, random_state=42)

# Criando o modelo de regrassão linear
modelo = LinearRegression()

# Treinando o modelo
modelo.fit(x_train, y_train)

# Previsão de valor de venda para uma casa específica
casa_para_prever = pd.DataFrame({
    'Área (m²)': [130],
    'Quartos': [3],
    'Distância até o centro (km)': [4],
    'Idade (Anos)': [7]
})
valor_previsto = modelo.predict(casa_para_prever)

print(f"Valor previsto para a casa: {valor_previsto[0]:.2f} mil reais")