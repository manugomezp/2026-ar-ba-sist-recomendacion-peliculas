import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity

def normalizar_minmax(matriz):
    return (matriz - matriz.min().min()) / (matriz.max().max() - matriz.min().min())

def obtener_recomendaciones(user_id, score_df,peliculas_vistas, top_n=10):
    scores_usuario = score_df.loc[user_id]
    vistas = peliculas_vistas.get(user_id, set())

    candidatas = scores_usuario.drop(labels=vistas, errors='ignore')

    return candidatas.sort_values(ascending=False).head(top_n)

def item_based_main(csv):
    data_frame = convertir_csv_a_df(csv)
    matriz_freq_norm = obt_matriz_frecuencia_norm(data_frame)
    matriz_rat_norm = obt_matriz_rating_norm(data_frame)

    return obt_score_item_based(matriz_freq_norm, matriz_rat_norm, csv)

def convertir_csv_a_df(csv):
    ## 'C:\\Users\\manuy\\untitled\\data\\ratings_w_genre.csv'
    original_df = pd.read_csv(csv)
    df = original_df.assign(genres=original_df['genres'].str.split('|')).explode('genres')

    return df

def obt_matriz_frecuencia_norm(assgined_data_frame):
    total_peliculas_usuario = assgined_data_frame.groupby('userId')['movieId'].nunique()

    conteo = (
        assgined_data_frame.groupby(['userId', 'genres'])['movieId']
        .nunique()
        .unstack(fill_value=0)
    )

    matriz_frecuencia = conteo.div(total_peliculas_usuario, axis=0)
    return normalizar_minmax(matriz_frecuencia)

def obt_matriz_rating_norm(assgined_data_frame):
    rating_medio_usuario = assgined_data_frame.groupby('userId')['rating'].mean()
    assgined_data_frame['rating_centrado'] = (
            assgined_data_frame['rating'] - assgined_data_frame['userId'].map(rating_medio_usuario))

    matriz_rating = (
        assgined_data_frame.pivot_table(
            index='userId',
            columns='genres',
            values='rating_centrado',
            aggfunc='mean'
        ).fillna(0)
    )
    return normalizar_minmax(matriz_rating)

def obt_score_item_based(mat_rating_norm, mat_freq_norm, csv, coeficiente_peso_r = 0.4, coeficiente_peso_f = 0.6):
    original_df = pd.read_csv(csv)
    perfil_usuario = mat_rating_norm*coeficiente_peso_r + mat_freq_norm*coeficiente_peso_f

    peliculas = original_df[['movieId', 'title', 'genres']].drop_duplicates(subset='movieId')

    ### Vectorización
    # una columna por género, 1 si la película pertenece a ese género
    generos_pelicula = peliculas['genres'].str.get_dummies(sep='|')
    generos_pelicula.index = peliculas['movieId']

    perfil_usuario, generos_pelicula = perfil_usuario.align(
        generos_pelicula, join='outer', axis=1, fill_value=0
    )

    ### scikit-learn para similitud del coseno
    score_contenido = cosine_similarity(perfil_usuario, generos_pelicula)

    score_contenido_df = pd.DataFrame(
        score_contenido,
        index=perfil_usuario.index,      # userId
        columns=generos_pelicula.index   # movieId
    )

    score_contenido_df = score_contenido_df.reindex(sorted(score_contenido_df.columns), axis=1)

    score_contenido_df.to_csv('score_contenido.csv')

    return score_contenido_df


