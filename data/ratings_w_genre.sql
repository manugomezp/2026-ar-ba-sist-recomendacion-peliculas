SELECT r.movieId, r.userId, r.rating, m.title, m.genres
FROM movielens.default.ratings r
JOIN movielens.default.movies m ON r.movieId = m.movieId