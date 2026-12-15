
# Movie Recommendation System

## Project Overview
A content-based movie recommendation system developed using Python and Machine Learning.

The system recommends movies based on their genres and descriptions.

## Technologies Used
- Python
- Scikit-learn
- TF-IDF Vectorization
- Cosine Similarity
- Natural Language Processing

## How It Works
1. Collect movie information.
2. Combine movie genres and descriptions.
3. Convert text into numerical vectors using TF-IDF.
4. Calculate similarity using Cosine Similarity.
5. Recommend movies with the highest similarity scores.

## How to Run

Install dependencies:

pip install -r requirements.txt

Run the program:

python movie_recommender.py

## Machine Learning Approach
This project uses Content-Based Filtering.

TF-IDF converts text into numerical features, while Cosine Similarity measures how closely two movies are related.

## Future Improvements
- Integrate a larger movie dataset.
- Develop a web interface using Streamlit.
- Add movie posters and ratings.
- Improve recommendations using user preferences.

## Author
Devansh Patel
