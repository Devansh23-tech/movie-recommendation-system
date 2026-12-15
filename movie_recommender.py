
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# Movie dataset
movies = [
    {"title": "Inception", "genre": "Sci-Fi Action Thriller",
     "description": "A thief enters dreams to steal secrets."},
    {"title": "Interstellar", "genre": "Sci-Fi Drama Adventure",
     "description": "Astronauts travel through space to save humanity."},
    {"title": "The Dark Knight", "genre": "Action Crime Thriller",
     "description": "Batman fights crime and protects Gotham."},
    {"title": "Titanic", "genre": "Romance Drama",
     "description": "A love story aboard a famous ship."},
    {"title": "The Matrix", "genre": "Sci-Fi Action",
     "description": "A hacker discovers a simulated reality."},
    {"title": "Avengers Endgame", "genre": "Action Sci-Fi Adventure",
     "description": "Superheroes unite to save the universe."},
    {"title": "The Notebook", "genre": "Romance Drama",
     "description": "Two people experience a lifelong love story."},
    {"title": "Joker", "genre": "Crime Drama Thriller",
     "description": "A struggling comedian transforms into a criminal."},
    {"title": "The Martian", "genre": "Sci-Fi Adventure Drama",
     "description": "An astronaut struggles to survive on Mars."},
    {"title": "John Wick", "genre": "Action Thriller Crime",
     "description": "A retired assassin seeks revenge."}
]

# Combine movie information
movie_features = [
    movie["genre"] + " " + movie["description"]
    for movie in movies
]

# Convert text into numerical TF-IDF vectors
vectorizer = TfidfVectorizer(stop_words="english")
feature_matrix = vectorizer.fit_transform(movie_features)

# Calculate similarity between movies
similarity = cosine_similarity(feature_matrix)

def recommend_movies(movie_name, top_n=5):
    titles = [movie["title"] for movie in movies]

    if movie_name not in titles:
        print("Movie not found in the dataset.")
        return

    movie_index = titles.index(movie_name)

    scores = list(enumerate(similarity[movie_index]))
    scores = sorted(scores, key=lambda x: x[1], reverse=True)

    print("\nRecommended movies for:", movie_name)
    count = 0

    for index, score in scores:
        if index != movie_index:
            print(
                f"{movies[index]['title']} "
                f"(Similarity: {score:.2f})"
            )
            count += 1
            if count == top_n:
                break

# Run the recommendation system
if __name__ == "__main__":
    print("Available movies:")
    for movie in movies:
        print("-", movie["title"])

    selected_movie = input("\nEnter a movie name: ")
    recommend_movies(selected_movie)
