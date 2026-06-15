import pandas as pd 
import numpy as np 
import networkx as nx

import igraph as ig
import leidenalg as la 

def Preprocesamiento(dirname, formato = 'csv'):
    if formato == 'csv':
        df = pd.read_csv(dirname)
    elif formato == 'parquet':
        df = pd.read_parquet(dirname)
    #description
    print("Cantidad de indicadores:")
    print(len(df.Indicador.tolist()))
    print("cantidad de años registrados:",len(df.columns.tolist()) -1 )

    #filtracion de años
    df_filtrado = df[['Indicador', '2000', '2001', '2002', '2003', '2004', '2005', '2006',
       '2007', '2008', '2009', '2010', '2011', '2012', '2013', '2014', '2015',
       '2016', '2017', '2018', '2019', '2020', '2021'
    #    , '2022'
       ]]
    
    if formato == 'parquet':
        df_filtrado = df[['Indicador', '2000', '2001', '2002', '2003', '2004', '2005', '2006',
       '2007', '2008', '2009', '2010', '2011', '2012', '2013', '2014', '2015',
       '2016', '2017', '2018', '2019', '2020', '2021','Embedding'
        #    , '2022'
        ]]
    df_filtrado2 = df_filtrado[df_filtrado.isnull().sum(axis=1) <20]
    columnas_ = df_filtrado2.columns.tolist()[1:]
    
    for col in columnas_:
      if col != 'Embedding':
        df_filtrado2[col] = df_filtrado2[col].str.replace(",", "", regex=False)
        df_filtrado2[col] = df_filtrado2[col].str.replace(" ", "", regex=False)
        # df_filtrado2[col] = df_filtrado2[col].str.replace("n.d.", "0", regex=False)
    df_filtrado2.reset_index(drop=True,inplace=True)

    #Working with float
    df_filtrado3 = df_filtrado2[~df_filtrado2.isin(["n.d.",""]).any(axis=1)]
    df_filtrado3.reset_index(drop=True,inplace=True)
    for column in df_filtrado3.columns.tolist()[1:]:
      if column != 'Embedding':

          df_filtrado3[column] = df_filtrado3[column].astype(float)

    return df_filtrado3 


def get_components(df_filtrado3, threshold=0.95):
    corr = np.corrcoef(df_filtrado3.iloc[:,1:])
    matriz_adyacencia = pd.DataFrame(
        corr,
        index=df_filtrado3["Indicador"],
        columns=df_filtrado3["Indicador"]
    )

    # G = nx.from_pandas_adjacency(matriz_adyacencia)
    A = matriz_adyacencia.copy()
    A = A.fillna(0)
    A[A.abs() < threshold] = 0

    np.fill_diagonal(A.values, 0)

    G = nx.from_pandas_adjacency(A)


    metricas = {
    "nodos": G.number_of_nodes(),
    "aristas": G.number_of_edges(),
    "densidad": nx.density(G),
    "componentes_conectadas": nx.number_connected_components(G)
    }

    componentes = sorted(
    nx.connected_components(G),
    key=len,
    reverse=True
    )

    tamanhos = [len(c) for c in componentes[:20]]

    return G, metricas, componentes, tamanhos, matriz_adyacencia

def get_components_matrix(matriz_adyacencia,threshold = 0.95):
    # G = nx.from_pandas_adjacency(matriz_adyacencia)
    # threshold = 0.95
    A = matriz_adyacencia.copy()
    A = A.fillna(0)
    A[A.abs() < threshold] = 0

    np.fill_diagonal(A.values, 0)

    G = nx.from_pandas_adjacency(A)


    metricas = {
    "nodos": G.number_of_nodes(),
    "aristas": G.number_of_edges(),
    "densidad": nx.density(G),
    "componentes_conectadas": nx.number_connected_components(G)
    }

    componentes = sorted(
    nx.connected_components(G),
    key=len,
    reverse=True
    )

    tamanhos = [len(c) for c in componentes[:20]]

    return G, metricas, componentes, tamanhos

    
def divide_net(Gc):
    G_positivo = nx.Graph()
    G_negativo = nx.Graph()
    G_positivo.add_nodes_from(Gc.nodes(data=True))
    G_negativo.add_nodes_from(Gc.nodes(data=True))

    for u, v, data in Gc.edges(data=True):

        peso = data['weight']

        # Red positiva
        if peso > 0:
            G_positivo.add_edge(u, v, weight=peso)

        # Red negativa (cambiando signo)
        elif peso < 0:
            G_negativo.add_edge(u, v, weight=-peso)

    return G_positivo, G_negativo
    

def get_comunnities(G_positivo):
    ig_pos = ig.Graph.from_networkx(G_positivo)

    part_pos = la.find_partition(
        ig_pos,
        la.ModularityVertexPartition,
        weights='weight'
    )

    D  = {}
    for i, community in enumerate(part_pos):

        nodes = [ig_pos.vs[v]["_nx_name"] for v in community]
        D[i] = nodes 
    return D



