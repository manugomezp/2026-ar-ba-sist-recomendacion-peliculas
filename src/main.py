import item_based
import user_based
from pathlib import Path

def main():
    peso_score_item, peso_score_user = 0.5, 0.5
    base_dir = Path(__file__).parent.parent

    ratings_csv = base_dir/"data"/"ratings.csv"
    rating_w_genre_csv = base_dir/"data"/"ratings_w_genre.csv"

    matriz_user_based = user_based.user_based_main(ratings_csv)
    matriz_item_based = item_based.item_based_main(rating_w_genre_csv)


    score_matrix = (peso_score_user * matriz_user_based.fillna(0) + (1 - peso_score_item) * matriz_item_based.fillna(0))
    score_matrix.to_csv(base_dir/"data"/"score_matrix.csv")



if __name__ == "__main__":
    main()


