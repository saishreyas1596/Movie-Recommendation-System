import streamlit as st
import pickle
from scipy.sparse import load_npz
from sklearn.metrics.pairwise import cosine_similarity

movies = pickle.load(open('movies.pkl', 'rb'))
vectors = load_npz('vectors.npz')

st.title("Movie Recommendation System")

selected_movie = st.selectbox(
    "Select a movie",
    movies['title'].values
)

def recommend(movie):
    movie_index = movies[
        movies['title'] == movie
    ].index[0]

    distances = cosine_similarity(
        vectors[movie_index], vectors
    ).flatten()

    movie_indices = distances.argsort()[::-1][1:11]

    for i in movie_indices:
        st.write(movies.iloc[i].title)

if st.button("Recommend"):
    recommend(selected_movie)