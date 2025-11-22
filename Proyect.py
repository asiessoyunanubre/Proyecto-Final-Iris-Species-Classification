# Proyect.py
import streamlit as st
import joblib
import numpy as np
import pandas as pd
import plotly.express as px
from sklearn import datasets

iris = datasets.load_iris()
X = pd.DataFrame(iris.data, columns=["sepal_length","sepal_width","petal_length","petal_width"]) 
y = pd.Categorical.from_codes(iris.target, iris.target_names)

st.set_page_config(page_title="Clasificador de Especies - Iris", layout="wide")
st.title("Clasificador de Especies de Iris 🌸")

with st.sidebar:
    st.header("Equipo")
    st.write("Carlos Correa")
    st.write("Melany Jimenez")
    st.markdown("---")

@st.cache_resource
def cargar_modelo(ruta='modelo_flores.pkl'):
    try:
        return joblib.load(ruta)
    except:
        return None

model = cargar_modelo()

col1, col2 = st.columns([1,1])

with col1:
    st.subheader("Ingresar características")
    sl = st.number_input("Largo del sépalo (cm)", min_value=0.0, value=5.1)
    sw = st.number_input("Ancho del sépalo (cm)", min_value=0.0, value=3.5)
    pl = st.number_input("Largo del pétalo (cm)", min_value=0.0, value=1.4)
    pw = st.number_input("Ancho del pétalo (cm)", min_value=0.0, value=0.2)

    if st.button("Predecir especie"):
        if model is not None:
            entrada = np.array([[sl, sw, pl, pw]])
            pred = model.predict(entrada)[0]
            especies = ["setosa", "versicolor", "virginica"]
            st.success(f"Especie predicha: **{especies[pred].title()}**")
            probs = model.predict_proba(entrada)[0]
            dfp = pd.DataFrame({"especie": especies, "prob": probs})
            st.bar_chart(dfp.set_index('especie'))

with col2:
    st.subheader("Visualizaciones del dataset")
    fig = px.scatter_3d(X, x='sepal_length', y='sepal_width', z='petal_length', color=y)
    st.plotly_chart(fig, use_container_width=True)

