# data_utils.py
import os
import fiona    
from shapely.geometry import shape
import pyproj 
import pandas as pd
import geopandas as gpd

def load_single_shapefile(shp_file_path):
    """
    Carrega um único Shapefile em um GeoDataFrame.
    """
    if not os.path.exists(shp_file_path):
        print(f"Erro: Shapefile não encontrado em '{shp_file_path}'")
        return None
    
    try:
        gdf = gpd.read_file(shp_file_path)
        print(f"  - Carregado {len(gdf)} feições de {os.path.basename(shp_file_path)}")
        return gdf
    except fiona.errors.DriverError as e:
        print(f"Erro ao ler {os.path.basename(shp_file_path)}: {e}")
        print("Certifique-se de que todos os componentes do shapefile (.shp, .shx, .dbf, .prj) estão presentes e válidos.")
        return None
    except Exception as e:
        print(f"Ocorreu um erro inesperado ao carregar {os.path.basename(shp_file_path)}: {e}")
        return None

def load_and_preprocess_shapefile(shp_file_path):
    """
    Carrega um único Shapefile, extrai feições e prepara metadados.
    """
    print(f"  - Lendo {os.path.basename(shp_file_path)}")
    
    try:
        gdf = gpd.read_file(shp_file_path)
        
        if gdf.empty:
            print(f"  - Aviso: Shapefile {os.path.basename(shp_file_path)} não contém feições.")
            
        metadata = {
            'filename': os.path.basename(shp_file_path),
            'crs': gdf.crs,
            'geometry_type': gdf.geometry.geom_type.iloc[0] if not gdf.empty else 'Unknown',
            'feature_count': len(gdf),
            'original_crs_is_projected': gdf.crs.is_projected if gdf.crs else False
        }
        
        print(f"  - Carregado {metadata['feature_count']} feições (Tipo: {metadata['geometry_type']}) de {os.path.basename(shp_file_path)}")
        
        return gdf, metadata
        
    except fiona.errors.DriverError as e:
        print(f"Erro ao ler {os.path.basename(shp_file_path)}: {e}")
        print("Certifique-se de que todos os componentes do shapefile (.shp, .shx, .dbf, .prj) estão presentes e válidos.")
        return None, None
    except Exception as e:
        print(f"Ocorreu um erro inesperado ao carregar {os.path.basename(shp_file_path)}: {e}")
        return None, None

def load_all_shapefiles(directory_path):
    """
    Carrega e pré-processa todos os arquivos .shp encontrados no diretório especificado.
    """
    all_data = []
    print(f"--- Procurando arquivos .shp em '{directory_path}' ---")
    file_found = False
    
    if not os.path.exists(directory_path):
        print(f"Erro: Diretório '{directory_path}' não encontrado.")
        return []

    for filename in os.listdir(directory_path):
        if filename.lower().endswith('.shp'):
            file_path = os.path.join(directory_path, filename)
            file_found = True
            gdf, metadata = load_and_preprocess_shapefile(file_path)
            if gdf is not None:
                all_data.append((gdf, metadata))
                
    if not file_found:
        print(f"Nenhum arquivo .shp encontrado em '{directory_path}'. Por favor, certifique-se de que seus shapefiles estão neste diretório.")
        
    print(f"--- Carregamento de {len(all_data)} shapefile(s) concluído ---\n")
    return all_data

def save_results_to_csv(results_df, output_csv_path):
    """
    Salva um DataFrame de resultados de análise em um arquivo CSV.
    """
    os.makedirs(os.path.dirname(output_csv_path), exist_ok=True)
    results_df.to_csv(output_csv_path, index=False)
    print(f"\nResultados da análise salvos em {output_csv_path}")

if __name__ == "__main__":
    test_dir = 'test_data_shp/'
    os.makedirs(test_dir, exist_ok=True)

    from shapely.geometry import Polygon
    poly1 = Polygon([(0, 0), (0, 1000), (1000, 1000), (1000, 0), (0, 0)])
    poly2 = Polygon([(1000, 1000), (1000, 2000), (2000, 2000), (2000, 1000), (1000, 1000)])
    
    gdf_dummy = gpd.GeoDataFrame(
        {'id': [1, 2], 'name': ['Area A', 'Area B']}, 
        geometry=[poly1, poly2], 
        crs="EPSG:32723"
    )
    
    dummy_shp_path = os.path.join(test_dir, 'dummy_fires.shp')
    gdf_dummy.to_file(dummy_shp_path)
    print(f"Criado dummy_fires.shp em {test_dir}")

    loaded_data = load_all_shapefiles(test_dir)

    for gdf, metadata in loaded_data:
        print(f"\n--- Análise para: {metadata['filename']} ---")
        print(f"CRS: {metadata['crs']}")
        print(f"Tipo de Geometria: {metadata['geometry_type']}")
        print(f"Número de Feições: {metadata['feature_count']}")
        
        if metadata['crs'].is_projected:
            total_area = gdf.geometry.area.sum()
            print(f"Área Total (em unidades CRS, ex: metros quadrados): {total_area:.2f}")
        else:
            print("CRS não é projetado, o cálculo da área pode ser impreciso sem re-projeção.")