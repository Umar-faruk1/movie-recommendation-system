import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import pickle

movies = pd.read_csv('dataset.csv')

# print(movies.columns)

movies = movies[['id', 'title', 'genre', 'overview']]
# print(movies.head())

movies['tag'] = movies['overview'] + ' ' + movies['genre']


new_data = movies.drop(columns=['overview', 'genre'])
print(new_data)

cv = CountVectorizer(max_features=10000, stop_words='english')
print(cv)

vectors = cv.fit_transform(new_data['tag'].values.astype('U')).toarray()
vectors.shape
similarity = cosine_similarity(vectors)

new_data[new_data['title']=="The Godfather"].index[0]
distance = sorted(list(enumerate(similarity[2])), reverse=True, key=lambda vector:vector[1])
for i in distance[0:5]:
    print(new_data.iloc[i[0]].title)

def recommand(movies):
    index=new_data[new_data['title']==movies].index[0]
    distance = sorted(list(enumerate(similarity[index])), reverse=True, key=lambda vector:vector[1])
    for i in distance[0:5]:
        print(new_data.iloc[i[0]].title)

recommand("Iron Man")
pickle.dump(new_data, open('movies_list.pkl', 'wb'))
pickle.dump(similarity, open('similarity.pkl', 'wb'))
pickle.load(open('movies_list.pkl', 'rb'))