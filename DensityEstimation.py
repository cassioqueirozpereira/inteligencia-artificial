import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt

# Dados de exemplo
dados = {
    'Altura': [170, 180, 175, 160, 165],
    'Peso': [65, 80, 75, 60, 55]
}

df = pd.DataFrame(dados)

# Aplicando KDE
sns.kdeplot(x=df['Altura'], y=df['Peso'], cmap='Reds', bw_adjust=0.5)
plt.title('Estimativa de Densidade de Altura e Peso')
plt.xlabel('Altura (cm)')
plt.ylabel('Peso (kg)')
plt.savefig('meu_grafico_de_densidade.png')
print("Gráfico salvo como 'meu_grafico_de_densidade.png'")