# scripts/sorting_algorithms.py
import pandas as pd

def quick_sort_dataframe(df, sort_keys):
    """
    Implementa o algoritmo Quick Sort para ordenar um DataFrame por múltiplas colunas.
    
    Args:
        df (pd.DataFrame): O DataFrame a ser ordenado.
        sort_keys (list): Uma lista de nomes de colunas para usar na ordenação.
                          A ordenação será feita em ordem crescente para cada chave.

    Returns:
        pd.DataFrame: Um novo DataFrame ordenado.
    """
    if df.empty:
        return df

    def _quick_sort(arr):
        if len(arr) <= 1:
            return arr
        
        pivot_index = len(arr) // 2
        pivot = arr.iloc[pivot_index]
        
        less = []
        equal = []
        greater = []

        for i in range(len(arr)):
            row = arr.iloc[i]
            comparison_result = 0 
            for key in sort_keys:
                if row[key] < pivot[key]:
                    comparison_result = -1
                    break
                elif row[key] > pivot[key]:
                    comparison_result = 1
                    break
            
            if comparison_result == -1:
                less.append(row)
            elif comparison_result == 0:
                equal.append(row)
            else:
                greater.append(row)
        
        less_df = pd.DataFrame(less, columns=df.columns) if less else pd.DataFrame(columns=df.columns)
        equal_df = pd.DataFrame(equal, columns=df.columns) if equal else pd.DataFrame(columns=df.columns)
        greater_df = pd.DataFrame(greater, columns=df.columns) if greater else pd.DataFrame(columns=df.columns)

        return pd.concat([_quick_sort(less_df), equal_df, _quick_sort(greater_df)], ignore_index=True)

    return _quick_sort(df)

def merge_sort_dataframe(df, sort_keys):
    """
    Implementa o algoritmo Merge Sort para ordenar um DataFrame por múltiplas colunas.

    Args:
        df (pd.DataFrame): O DataFrame a ser ordenado.
        sort_keys (list): Uma lista de nomes de colunas para usar na ordenação.
                          A ordenação será feita em ordem crescente para cada chave.

    Returns:
        pd.DataFrame: Um novo DataFrame ordenado.
    """
    if df.empty or len(df) <= 1:
        return df

    mid = len(df) // 2
    left_half = df.iloc[:mid]
    right_half = df.iloc[mid:]

    left_half = merge_sort_dataframe(left_half, sort_keys)
    right_half = merge_sort_dataframe(right_half, sort_keys)

    return _merge(left_half, right_half, sort_keys)

def _merge(left, right, sort_keys):
    """
    Função auxiliar para o Merge Sort que mescla dois DataFrames ordenados.

    Args:
        left (pd.DataFrame): O DataFrame da metade esquerda, já ordenado.
        right (pd.DataFrame): O DataFrame da metade direita, já ordenado.
        sort_keys (list): As chaves de ordenação.

    Returns:
        pd.DataFrame: Um novo DataFrame resultante da mesclagem dos dois DataFrames de entrada.
    """
    merged = []
    left_idx, right_idx = 0, 0

    while left_idx < len(left) and right_idx < len(right):
        left_row = left.iloc[left_idx]
        right_row = right.iloc[right_idx]

        comparison_result = 0 
        for key in sort_keys:
            if left_row[key] < right_row[key]:
                comparison_result = -1
                break
            elif left_row[key] > right_row[key]:
                comparison_result = 1
                break
        
        if comparison_result == -1:
            merged.append(left_row)
            left_idx += 1
        else: 
            merged.append(right_row)
            right_idx += 1

    while left_idx < len(left):
        merged.append(left.iloc[left_idx])
        left_idx += 1

    while right_idx < len(right):
        merged.append(right.iloc[right_idx])
        right_idx += 1
    
    return pd.DataFrame(merged, columns=left.columns)