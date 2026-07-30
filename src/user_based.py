import pandas as pd

def user_based_main(csv):
    matriz_de_similitud = obt_matriz_de_similitud(csv)

    return matriz_predictiva_normalizada(pd.read_csv(csv),matriz_de_similitud)

def obt_matriz_de_similitud(csv):
    #C:\\Users\\manuy\\untitled\\data\\ratings.csv
    df = pd.read_csv(csv)
    df.drop('timestamp', axis=1, inplace=True)

    matriz = df.pivot_table(index='userId', columns='movieId', values='rating')
    #  Para esta comparación se necesita que cada película haya sido calificada por al menos 5 usuarios distintos.
    # El objetivo entonces es averiguar que tan similares son dos películas a partir de los gustos del usuario.
    return matriz.corr(method='pearson', min_periods=10)


def predict_rating(movieId, userId, matriz_similitud_peliculas, matriz_rating, k=20):
    if movieId not in matriz_similitud_peliculas.columns:
        return None

    ## quedan solo las filas que coinciden con el userId --> userId movieId rating
    pelis_calificadas_por_usuario = matriz_rating.loc[userId].dropna()
    if pelis_calificadas_por_usuario.empty:
        return None

    ## Toma la matriz de similitud y deja solo la columna de movieId.
    ## Luego, elimina todas las filas de las películas no calificadas por el usuario.
    ## Quedan todas las calificadas y su correlación con la movieId ingresada para ser comparada.
    peliculas_similares = matriz_similitud_peliculas[movieId].reindex(pelis_calificadas_por_usuario.index).dropna()
    if peliculas_similares.empty:
        return None

    # KNN: deja solo con las k películas más similares
    top_k_similares = peliculas_similares.sort_values(ascending=False).head(k)
    ratings_relevantes = pelis_calificadas_por_usuario.loc[top_k_similares.index]

    ## Corrección para las calificaciones del usuario
    media_usuario = pelis_calificadas_por_usuario.mean()
    ratings_centrados = ratings_relevantes - media_usuario

    denominador = top_k_similares.abs().sum()
    if denominador == 0:
        return media_usuario  # fallback: no hay señal, devolver su propio promedio

    predicction = media_usuario + (top_k_similares * ratings_centrados).sum() / denominador
    predicction = max(0.5, min(5, predicction))
    # devuelve la predicción del rating que el usuario elegiría para esta película
    # según sus calificaciones históricas y la similitud de la película con su historial
    return predicction

def predict_ratings(userId, matriz_similitud_peliculas, matriz_ratings, k=20):
    ## para el userId, dame las columnas que no tienen valor númerico
    peliculas_no_vistas = matriz_ratings.columns[matriz_ratings.loc[userId].isna()]

    predicciones = {}
    for movieId in peliculas_no_vistas:
        predicciones[movieId] = predict_rating(movieId, userId, matriz_similitud_peliculas, matriz_ratings, k=k)

    return pd.Series(predicciones).dropna()

def matriz_predictiva_normalizada(matriz_ratings, matriz_similitud_peliculas, k=20):
    filas = {}
    for userId in matriz_ratings.index:
        prediccion = predict_ratings(userId, matriz_similitud_peliculas, matriz_ratings, k)

        if prediccion.empty:
            filas[userId] = prediccion
            continue

        p_min, p_max = prediccion.min(), prediccion.max()
        if p_max == p_min:
            # todas las predicciones del usuario son iguales, no hay forma de normalizar en rango
            prediccion_norm = prediccion * 0  # o pd.Series(0.5, index=prediccion.index), según el criterio que prefieras
        else:
            prediccion_norm = (prediccion - p_min) / (p_max - p_min)

        filas[userId] = prediccion_norm

    rating_matrix_norm = pd.DataFrame(filas).T
    rating_matrix_norm = rating_matrix_norm.reindex(columns=matriz_ratings.columns)
    return rating_matrix_norm