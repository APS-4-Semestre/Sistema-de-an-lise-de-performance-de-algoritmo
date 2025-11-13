# ml_utils.py
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, r2_score
import numpy as np
import joblib

def prepare_data_for_ml(df):
    """
    Prepara o DataFrame para treinamento de modelos de ML.
    Cria features como 'Ano', 'Mês' e lags de área impactada.
    """

    df['Time_Index'] = (df['Ano'] - df['Ano'].min()) * 12 + (df['Mês'] - df['Mês'].min())

    features_df = df[['Ano', 'Mês', 'Time_Index']].copy()

    features_df['Total_Impacted_Area_Lag1'] = df['Área Total Impactada (km²)'].shift(1)
    features_df['Average_Feature_Area_Lag1'] = df['Área Média da Feição (km²)'].shift(1)
    
    features_df = features_df.fillna(0)

    return features_df, df['Área Total Impactada (km²)'], df['Longitude do Centroide (WGS84)'], df['Latitude do Centroide (WGS84)']

def train_and_evaluate_model(X, y, model_name="RandomForestRegressor", model_params=None):
    """
    Treina e avalia um modelo de regressão.
    Retorna o modelo treinado e as métricas de avaliação.
    """
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    if model_name == "RandomForestRegressor":
        model = RandomForestRegressor(random_state=42, **(model_params if model_params else {}))
    else:
        raise ValueError(f"Modelo '{model_name}' não suportado.")

    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)

    mse = mean_squared_error(y_test, y_pred)
    r2 = r2_score(y_test, y_pred)

    print(f"  - Métricas do {model_name}:")
    print(f"    - Erro Quadrático Médio (MSE): {mse:.2f}")
    print(f"    - R-quadrado (R2): {r2:.2f}")

    return model, {'mse': mse, 'r2': r2}

def predict_future_values(model, last_known_data, future_years_months):
    """
    Faz previsões para meses/anos futuros.
    """
    predictions = []
    
    current_total_area_lag1 = last_known_data['Total_Impacted_Area_Lag1'].iloc[-1]
    current_avg_feature_area_lag1 = last_known_data['Average_Feature_Area_Lag1'].iloc[-1]

    min_year_for_time_index = last_known_data['Ano'].min() - (last_known_data['Time_Index'].min() // 12)
    min_month_for_time_index = last_known_data['Mês'].min() - (last_known_data['Time_Index'].min() % 12)
    if min_month_for_time_index <= 0:
         min_month_for_time_index += 12
         min_year_for_time_index -= 1

    for year, month in future_years_months:
        future_time_index = (year - min_year_for_time_index) * 12 + (month - min_month_for_time_index)

        future_X = pd.DataFrame([{
            'Ano': year,
            'Mês': month,
            'Time_Index': future_time_index,
            'Total_Impacted_Area_Lag1': current_total_area_lag1,
            'Average_Feature_Area_Lag1': current_avg_feature_area_lag1
        }])
        
        predicted_total_area = model['area'].predict(future_X[['Ano', 'Mês', 'Time_Index', 'Total_Impacted_Area_Lag1', 'Average_Feature_Area_Lag1']])[0]
        predicted_lon = model['lon'].predict(future_X[['Ano', 'Mês', 'Time_Index', 'Total_Impacted_Area_Lag1', 'Average_Feature_Area_Lag1']])[0]
        predicted_lat = model['lat'].predict(future_X[['Ano', 'Mês', 'Time_Index', 'Total_Impacted_Area_Lag1', 'Average_Feature_Area_Lag1']])[0]
        
        current_total_area_lag1 = predicted_total_area
        
        predictions.append({
            'Ano': year,
            'Mês': month,
            'Área Total Prevista': max(0, predicted_total_area),
            'Longitude Prevista': predicted_lon,
            'Latitude Prevista': predicted_lat
        })
    return pd.DataFrame(predictions)

def save_ml_model(model, path):
    """Salva o modelo treinado em disco."""
    joblib.dump(model, path)
    print(f"Modelo salvo em: {path}")

def load_ml_model(path):
    """Carrega um modelo treinado de disco."""
    return joblib.load(path)