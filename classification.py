import streamlit as st
import pandas as pd 
import numpy as np
from sklearn.datasets import load_iris
from sklearn.ensemble import RandomForestClassifier

# in trminal: pip install scikit-learn 

@st.cache_data  # it will create a cache that will store the data so that it will create temporary memory.
def load_data():
    iris = load_iris()
    df = pd.DataFrame(data=iris.data, columns=iris.feature_names)
    df['species'] = iris.target
    return df, iris.target_names

df, target_names = load_data()

model = RandomForestClassifier()
model.fit(df.iloc[:, :-1], df['species']) # [: ,:-1] means all rows and all columns except the last column
st.sidebar.title("Input Features")
sepal_length = st.sidebar.slider("Sepal Length", float(df['sepal length (cm)'].min()), float(df['sepal length (cm)'].max()), float(df['sepal length (cm)'].mean())) 
# this will create a slider in the sidebar with min, max and mean values of sepal length 


sepal_width = st.sidebar.slider("Sepal Width", float(df['sepal width (cm)'].min()), float(df['sepal width (cm)'].max()), float(df['sepal width (cm)'].mean()))
petal_length = st.sidebar.slider("Petal Length", float(df['petal length (cm)'].min()), float(df['petal length (cm)'].max()), float(df['petal length (cm)'].mean()))
petal_width = st.sidebar.slider("Petal Width", float(df['petal width (cm)'].min()), float(df['petal width (cm)'].max()), float(df['petal width (cm)'].mean()))


input_data = [sepal_length, sepal_width, petal_length, petal_width]
# predict the species
prediction = model.predict([input_data])
predicted_species = target_names[prediction][0]
st.write("prediction")
st.write(f"The predicted species is: {predicted_species}")



