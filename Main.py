# Main.py
import os
import numpy as np
import pandas as pd
import geopandas as gpd
from pyproj import CRS
import re 
import joblib
import time

from scripts.data_utils import load_all_shapefiles, save_results_to_csv, load_single_shapefile
from scripts.ml_utils import prepare_data_for_ml, train_and_evaluate_model, predict_future_values, save_ml_model, load_ml_model
from scripts.sorting_algorithms import quick_sort_dataframe, merge_sort_dataframe

IMAGE_DIRECTORY = 'data/'
RESULTS_DIR = 'results/'
MODELS_DIR = 'models/'
OUTPUT_CSV_PATH = os.path.join(RESULTS_DIR, 'deforestation_area_analysis_legal_amazon.csv')
LEGAL_AMAZON_SHP_PATH = os.path.join(IMAGE_DIRECTORY, 'amazonia_legal.shp')
ML_MODEL_PATH_AREA = os.path.join(MODELS_DIR, 'deforestation_area_predictor_model.pkl')
ML_MODEL_PATH_LON = os.path.join(MODELS_DIR, 'deforestation_lon_predictor_model.pkl')
ML_MODEL_PATH_LAT = os.path.join(MODELS_DIR, 'deforestation_lat_predictor_model.pkl')
PREDICTIONS_CSV_PATH = os.path.join(RESULTS_DIR, 'deforestation_predictions.csv')
SORTING_PERFORMANCE_CSV_PATH = os.path.join(RESULTS_DIR, 'sorting_performance.csv')
PROCESSED_DATA_FOR_ML_PATH = os.path.join(RESULTS_DIR, 'processed_data_for_ml.csv')

os.makedirs(IMAGE_DIRECTORY, exist_ok=True)
os.makedirs(RESULTS_DIR, exist_ok=True)
os.makedirs(MODELS_DIR, exist_ok=True)


if __name__ == "__main__":
    print("--- Iniciando Projeto de Análise de Área de Desmatamento (Filtro Amazônia Legal) ---")

    print("\n--- Etapa de Carregamento e Pré-processamento de Dados Brutos ---")
    reprocess_data = input("Deseja reprocessar os dados brutos dos shapefiles? (s/n): ").lower()
    
    if reprocess_data == 's':
        print(f"\n--- Carregando limite da Amazônia Legal de {LEGAL_AMAZON_SHP_PATH} ---")
        legal_amazon_gdf = load_single_shapefile(LEGAL_AMAZON_SHP_PATH)
        
        if legal_amazon_gdf is None or legal_amazon_gdf.empty:
            print("Erro: Não foi possível carregar o limite da Amazônia Legal. Certifique-se de que 'amazonia_legal.shp' e seus componentes estão no diretório 'data/'.")
            exit()
        
        if len(legal_amazon_gdf) > 1:
            print("  - Dissolvendo feições da Amazônia Legal em uma única geometria para recorte eficiente.")
            legal_amazon_gdf = legal_amazon_gdf.dissolve()
        
        if not legal_amazon_gdf.crs.is_projected:
            print(f"  - Reprojetando GDF da Amazônia Legal de {legal_amazon_gdf.crs.name} para EPSG:6933 para consistência.")
            legal_amazon_gdf_projected = legal_amazon_gdf.to_crs(epsg=6933)
        else:
            legal_amazon_gdf_projected = legal_amazon_gdf
        
        print(f"  - Limite da Amazônia Legal carregado com sucesso (CRS: {legal_amazon_gdf_projected.crs.name}).")


        all_loaded_data = load_all_shapefiles(IMAGE_DIRECTORY)
        
        loaded_shapefiles_data = []
        legal_amazon_filename = os.path.basename(LEGAL_AMAZON_SHP_PATH).lower()
        for gdf, metadata in all_loaded_data:
            if metadata['filename'].lower() != legal_amazon_filename:
                loaded_shapefiles_data.append((gdf, metadata))

        if not loaded_shapefiles_data:
            print("Nenhum shapefile de desmatamento/incêndio carregado (ou apenas o limite da Amazônia Legal encontrado). Saindo.")
            exit()
        print(f"--- {len(loaded_shapefiles_data)} shapefile(s) de desmatamento/incêndio prontos para análise ---")


        print("\n--- Analisando Áreas de Shapefile dentro da Amazônia Legal ---")
        analysis_results = []

        for gdf, metadata in loaded_shapefiles_data:
            filename = metadata['filename']
            print(f"Analisando {filename}...")
            
            match = re.match(r'(\d{4})_(\d{2})_aq1km\.shp', filename.lower())
            year = int(match.group(1)) if match else None
            month = int(match.group(2)) if match else None
            
            total_impacted_area_sq_km = 0.0
            avg_feature_area_sq_km = 0.0
            max_feature_area_sq_km = 0.0
            min_feature_area_sq_km = 0.0
            std_dev_feature_area_sq_km = 0.0
            centroid_lon = None
            centroid_lat = None
            bbox_minx = None
            bbox_miny = None
            bbox_maxx = None
            bbox_maxy = None
            crs_used = str(metadata['crs'])

            if gdf.crs != legal_amazon_gdf_projected.crs:
                print(f"  - Reprojetando {filename} para {legal_amazon_gdf_projected.crs.name} para recorte espacial.")
                gdf_for_clip = gdf.to_crs(legal_amazon_gdf_projected.crs)
            else:
                gdf_for_clip = gdf
            
            gdf_clipped = gpd.clip(gdf_for_clip, legal_amazon_gdf_projected)
            
            if gdf_clipped.empty:
                print(f"  - Nenhuma feição de {filename} encontrada dentro da Amazônia Legal. Área total impactada: 0 km².")
                analysis_results.append({
                    'Ano': year,
                    'Mês': month,
                    'Nome do Arquivo': filename,
                    'Número de Feições': 0,
                    'Área Total Impactada (km²)': 0.0,
                    'Área Média da Feição (km²)': 0.0,
                    'Área Máxima da Feição (km²)': 0.0,
                    'Área Mínima da Feição (km²)': 0.0,
                    'Desvio Padrão da Área da Feição (km²)': 0.0,
                    'Longitude do Centroide (WGS84)': None,
                    'Latitude do Centroide (WGS84)': None,
                    'Caixa Delimitadora MinX (CRS Projetado)': None,
                    'Caixa Delimitadora MinY (CRS Projetado)': None,
                    'Caixa Delimitadora MaxX (CRS Projetado)': None,
                    'Caixa Delimitadora MaxY (CRS Projetado)': None,
                    'CRS Usado para Cálculo de Área': crs_used
                })
                continue

            gdf_projected_for_analysis = gdf_clipped 
            crs_used = str(gdf_projected_for_analysis.crs.name)

            feature_areas_sq_m = gdf_projected_for_analysis.geometry.area
            total_impacted_area_sq_m = feature_areas_sq_m.sum()
            total_impacted_area_sq_km = total_impacted_area_sq_m / 1_000_000

            if not feature_areas_sq_m.empty:
                feature_areas_sq_km = feature_areas_sq_m / 1_000_000
                avg_feature_area_sq_km = feature_areas_sq_km.mean()
                max_feature_area_sq_km = feature_areas_sq_km.max()
                min_feature_area_sq_km = feature_areas_sq_km.min()
                std_dev_feature_area_sq_km = feature_areas_sq_km.std() if len(feature_areas_sq_km) > 1 else 0.0
            
            merged_geometry = gdf_projected_for_analysis.geometry.union_all()
            
            if not merged_geometry.is_empty:
                try:
                    centroid_projected = merged_geometry.centroid
                    centroid_reprojected = gpd.GeoSeries([centroid_projected], crs=gdf_projected_for_analysis.crs).to_crs(epsg=4326).iloc[0]
                    centroid_lon = centroid_reprojected.x
                    centroid_lat = centroid_reprojected.y
                except Exception as e:
                    print(f"  - Erro ao calcular o centroide para {filename} após o recorte: {e}. Definindo como None.")
            
            if not merged_geometry.is_empty:
                bbox = merged_geometry.bounds
                bbox_minx = bbox[0]
                bbox_miny = bbox[1]
                bbox_maxx = bbox[2]
                bbox_maxy = bbox[3]


            analysis_results.append({
                'Ano': year,
                'Mês': month,
                'Nome do Arquivo': filename,
                'Número de Feições': len(gdf_clipped),
                'Área Total Impactada (km²)': total_impacted_area_sq_km,
                'Área Média da Feição (km²)': avg_feature_area_sq_km,
                'Área Máxima da Feição (km²)': max_feature_area_sq_km,
                'Área Mínima da Feição (km²)': min_feature_area_sq_km,
                'Desvio Padrão da Área da Feição (km²)': std_dev_feature_area_sq_km,
                'Longitude do Centroide (WGS84)': centroid_lon,
                'Latitude do Centroide (WGS84)': centroid_lat,
                'Caixa Delimitadora MinX (CRS Projetado)': bbox_minx,
                'Caixa Delimitadora MinY (CRS Projetado)': bbox_miny,
                'Caixa Delimitadora MaxX (CRS Projetado)': bbox_maxx,
                'Caixa Delimitadora MaxY (CRS Projetado)': bbox_maxy,
                'CRS Usado para Cálculo de Área': crs_used
            })

        results_df = pd.DataFrame(analysis_results)

        if not results_df.empty and 'Ano' in results_df.columns and 'Mês' in results_df.columns:
            print("\n--- Comparando Algoritmos de Ordenação ---")
            
            start_time = time.perf_counter()
            results_df_quick_sorted = quick_sort_dataframe(results_df.copy(), ['Ano', 'Mês'])
            end_time = time.perf_counter()
            quick_sort_time = end_time - start_time
            print(f"Tempo de execução do Quick Sort: {quick_sort_time:.6f} segundos")

            start_time = time.perf_counter()
            results_df_merge_sorted = merge_sort_dataframe(results_df.copy(), ['Ano', 'Mês'])
            end_time = time.perf_counter()
            merge_sort_time = end_time - start_time
            print(f"Tempo de execução do Merge Sort: {merge_sort_time:.6f} segundos")

            sorting_performance_df = pd.DataFrame({
                'Algoritmo': ['Quick Sort', 'Merge Sort'],
                'Tempo de Execução (segundos)': [quick_sort_time, merge_sort_time]
            })
            sorting_performance_df.to_csv(SORTING_PERFORMANCE_CSV_PATH, index=False)
            print(f"Tempos de execução dos algoritmos de ordenação salvos em {SORTING_PERFORMANCE_CSV_PATH}")

            if quick_sort_time < merge_sort_time:
                print("Quick Sort foi mais rápido. Usando Quick Sort para os resultados finais.")
                results_df = results_df_quick_sorted.reset_index(drop=True)
            else:
                print("Merge Sort foi mais rápido. Usando Merge Sort para os resultados finais.")
                results_df = results_df_merge_sorted.reset_index(drop=True)
            
            results_df['Área Impactada Cumulativa (km²)'] = results_df['Área Total Impactada (km²)'].cumsum()
        else:
            print("Aviso: Não há dados válidos para ordenar ou calcular a área cumulativa. A coluna cumulativa estará vazia/zero.")
            results_df['Área Impactada Cumulativa (km²)'] = 0.0 

        save_results_to_csv(results_df, OUTPUT_CSV_PATH)
        
        results_df.to_csv(PROCESSED_DATA_FOR_ML_PATH, index=False)
        print(f"Dados processados salvos em {PROCESSED_DATA_FOR_ML_PATH} para uso futuro.")

    else: 
        print(f"\n--- Carregando dados processados de {PROCESSED_DATA_FOR_ML_PATH} ---")
        if os.path.exists(PROCESSED_DATA_FOR_ML_PATH):
            results_df = pd.read_csv(PROCESSED_DATA_FOR_ML_PATH)
            print(f"Dados processados carregados com sucesso. {len(results_df)} registros.")
        else:
            print(f"Erro: O arquivo de dados processados '{PROCESSED_DATA_FOR_ML_PATH}' não foi encontrado.")
            print("Por favor, execute o script com a opção 's' para reprocessar os dados brutos primeiro.")
            exit()


    print("\n--- Iniciando Previsões de Machine Learning ---")

    if len(results_df) < 5:
        print("Dados históricos insuficientes para treinar modelos de ML. São necessários pelo menos 5 pontos de dados.")
    else:
        print("1. Preparando dados para modelos de ML...")
        X, y_area, y_lon, y_lat = prepare_data_for_ml(results_df)
        
        combined_df = pd.concat([X, y_area.rename('y_area'), y_lon.rename('y_lon'), y_lat.rename('y_lat')], axis=1).dropna()
        X_clean = combined_df[['Ano', 'Mês', 'Time_Index', 'Total_Impacted_Area_Lag1', 'Average_Feature_Area_Lag1']]
        y_area_clean = combined_df['y_area']
        y_lon_clean = combined_df['y_lon']
        y_lat_clean = combined_df['y_lat']

        if X_clean.empty:
            print("Erro: Não há dados limpos suficientes após a preparação para ML. Saindo da seção de ML.")
        else:
            print("\n2. Treinando e avaliando modelos...")
            
            print("  - Treinando modelo para Área Total Impactada...")
            model_area, metrics_area = train_and_evaluate_model(X_clean, y_area_clean, "RandomForestRegressor")
            save_ml_model(model_area, ML_MODEL_PATH_AREA)

            print("  - Treinando modelo para Longitude do Centroide...")
            model_lon, metrics_lon = train_and_evaluate_model(X_clean, y_lon_clean, "RandomForestRegressor")
            save_ml_model(model_lon, ML_MODEL_PATH_LON)

            print("  - Treinando modelo para Latitude do Centroide...")
            model_lat, metrics_lat = train_and_evaluate_model(X_clean, y_lat_clean, "RandomForestRegressor")
            save_ml_model(model_lat, ML_MODEL_PATH_LAT)
            
            trained_models = {
                'area': model_area,
                'lon': model_lon,
                'lat': model_lat
            }

            print("\n3. Fazendo previsões futuras...")
            
            last_year = results_df['Ano'].max()
            last_month = results_df['Mês'].max()
            
            future_periods = []
            current_year = last_year
            current_month = last_month
            for _ in range(3):
                current_month += 1
                if current_month > 12:
                    current_month = 1
                    current_year += 1
                future_periods.append((current_year, current_month))
            
            print(f"  - Prevendo para: {future_periods}")

            last_known_data_for_prediction = X_clean.iloc[-1:].copy()
            last_known_data_for_prediction['Total_Impacted_Area_Lag1'] = y_area_clean.iloc[-1]
            last_known_data_for_prediction['Average_Feature_Area_Lag1'] = results_df['Área Média da Feição (km²)'].iloc[-1]


            future_predictions_df = predict_future_values(trained_models, last_known_data_for_prediction, future_periods)
            print("\nPrevisões Futuras:")
            print(future_predictions_df)
            
            future_predictions_df.to_csv(PREDICTIONS_CSV_PATH, index=False)
            print(f"Previsões futuras salvas em {PREDICTIONS_CSV_PATH}")

    print("\n--- Análise Concluída! ---")