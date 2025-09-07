import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
import numpy as np

# 1: Import the data from medical_examination.csv 
df =  df = pd.read_csv('medical_examination.csv')

# 2: Add an overweight column to the data. To determine if a person is overweight
# 2.1: First calculate their BMI by dividing their weight in kilograms 
# 2.2: By dividing their weight in kilograms 
# 2.3: If that value is > 25 then the person is overweight. Use the value 0(false) and 1 (true)
# BMI: Weight(kg)/height(m) ^ 2 
df['overweight'] = (df['weight'] / (df['height'] / 100)**2 > 25).astype(int)  #Retorna dados do tipo int

# 3: Normalize data by making 0 always good and 1 always bad
# 3.1: If the value of cholesterol or gluc is 1, set the value to 0. If the value is more than 1, set the value to 1.
df['gluc'] = (df['gluc'] > 1).astype(int) 
df['cholesterol'] = (df['cholesterol'] > 1).astype(int) 

# 4: Draw the Categorical Plot in the draw_cat_plot function.
def draw_cat_plot():
    # 5: Create a DataFrame for the cat plot using pd.melt with values 
    # Reestrutura o DataFrame
    df_cat = pd.melt(df, id_vars=['cardio'], value_vars=['cholesterol', 'gluc', 'smoke', 'alco', 'active', 'overweight'])
    # 6: Group and reformat the data in df_cat to split it by cardio. 
    # Show the counts of each feature. 
    # You will have to rename one of the columns for the catplot to work correctly.
    # .groupby(): criado para agrupar valores 
    # .size(): número de elementos do conjunto
    # Agrupa os dados
    df_cat = df_cat.groupby(['cardio', 'variable', 'value']).size().reset_index(name='total') 
    # 7: Convert the data into long format and create a 
    # 7.1: Create a chart that shows the value counts of the categorical features using the following method provided by the seaborn library import: sns.catplot().
    #  Usa a função catplot do seaborn para criar o gráfico.
    # 'variable' fica no eixo x, 'total' (contagem) no eixo y.
    # 'hue' separa as barras por valor (0 ou 1).
    # 'col' cria subgráficos separados para cada valor de 'cardio' (0 e 1).
    # 'kind='bar'' especifica que queremos um gráfico de barras.
    plot_object = sns.catplot(x='variable', y='total', hue='value', col='cardio', data=df_cat, kind='bar')
    # 8: Get the figure for the output and store it in the fig variable.
    # Salva a figura gerada em um arquivo PNG.
    fig = plot_object.fig
    return fig

    # 9: Do not modify the next two lines.
    fig.savefig('catplot.png')
    return fig


# 10: Draw the Heat Map in the draw_heat_map function.
def draw_heat_map():
    # 11: Clean the data in the df_heat variable by filtering out the following patient segments that represent incorrect data:
    # 11.1: Diastolic pressure is higher than systolic (Keep the correct data with (df['ap_lo'] <= df['ap_hi']))
    # 11.2: height is less than the 2.5th percentile (Keep the correct data with (df['height'] >= df['height'].quantile(0.025)))
    # 11.3: height is more than the 97.5th percentile
    # 11.4: weight is less than the 2.5th percentile
    # 11.5: weight is more than the 97.5th percentile   
    df_heat = df[
        (df['ap_lo'] <= df['ap_hi']) &
        (df['height'] >= df['height'].quantile(0.025)) &
        (df['height'] <= df['height'].quantile(0.975)) &
        (df['weight'] >= df['weight'].quantile(0.025)) &
        (df['weight'] <= df['weight'].quantile(0.975))
    ]

    # 12: Calculate the correlation matrix and store it in the corr variable.
    corr = df_heat.corr()

    # 13: Generate a mask for the upper triangle and store it in the mask variable.
    mask = np.triu(np.ones_like(corr, dtype=bool))

    # 14: Set up the matplotlib figure.
    fig, ax = plt.subplots(figsize=(12, 12))

    # 15: Plot the correlation matrix using the method provided by the seaborn library import: sns.heatmap()
    sns.heatmap(corr, mask=mask, annot=True, fmt='.1f', linewidths=.5, ax=ax, cbar_kws={"shrink": .5})

    # 16: Do not modify the next two lines.
    fig.savefig('heatmap.png')
    return fig
