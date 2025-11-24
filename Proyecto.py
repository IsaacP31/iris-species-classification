
import streamlit as st
import pandas as pd
import numpy as np
from sklearn.datasets import load_iris
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, classification_report
import plotly.express as px
import pickle
import os

st.set_page_config(page_title="Iris Species Classification", layout="wide")

@st.cache_data
def load_data():
    iris = load_iris(as_frame=True)
    df = iris.frame.copy()
    df['target_name'] = df['target'].map(lambda x: iris.target_names[x])
    return df, iris

@st.cache_data
def train_model(random_state=42, n_estimators=100):
    df, iris = load_data()
    X = df[iris.feature_names]
    y = df['target']
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=random_state, stratify=y)
    clf = RandomForestClassifier(n_estimators=n_estimators, random_state=random_state)
    clf.fit(X_train, y_train)
    y_pred = clf.predict(X_test)
    metrics = {
        'accuracy': float(accuracy_score(y_test, y_pred)),
        'precision_macro': float(precision_score(y_test, y_pred, average='macro')),
        'recall_macro': float(recall_score(y_test, y_pred, average='macro')),
        'f1_macro': float(f1_score(y_test, y_pred, average='macro')),
        'classification_report': classification_report(y_test, y_pred, target_names=iris.target_names)
    }
    # Save a small model file so users can reuse it
    model_path = os.path.join(os.getcwd(), 'aux_model.pkl')
    with open(model_path, 'wb') as f:
        pickle.dump(clf, f)
    return clf, metrics, X, y

st.title("Iris Species Classification — Proyecto Streamlit")
st.write("App para entrenar un clasificador sobre el dataset Iris y predecir la especie a partir de medidas.")

# Sidebar: model controls
st.sidebar.header("Configuración del modelo")
n_estimators = st.sidebar.slider("Número de árboles (n_estimators)", 10, 300, 100, step=10)
random_state = st.sidebar.number_input("Random state", min_value=0, max_value=9999, value=42, step=1)

clf, metrics, X_all, y_all = train_model(random_state=int(random_state), n_estimators=int(n_estimators))

# Show metrics
st.subheader("Métricas del modelo (evaluación en test 25%)")
cols = st.columns(4)
cols[0].metric("Accuracy", f"{metrics['accuracy']:.3f}")
cols[1].metric("Precision (macro)", f"{metrics['precision_macro']:.3f}")
cols[2].metric("Recall (macro)", f"{metrics['recall_macro']:.3f}")
cols[3].metric("F1 (macro)", f"{metrics['f1_macro']:.3f}")
with st.expander("Reporte de clasificación (texto)"):
    st.text(metrics['classification_report'])

# Data visualizations
st.subheader("Visualizaciones de los datos")
df, iris = load_data()
st.markdown("### 3D scatter plot — selecciona los ejes")
x_axis = st.selectbox("Eje X", iris.feature_names, index=0)
y_axis = st.selectbox("Eje Y", iris.feature_names, index=1)
z_axis = st.selectbox("Eje Z", iris.feature_names, index=2)

fig3d = px.scatter_3d(df, x=x_axis, y=y_axis, z=z_axis, color='target_name',
                     symbol='target_name', hover_data=iris.feature_names)
st.plotly_chart(fig3d, use_container_width=True)

# Additional plots
st.markdown('### Histogramas')
hist_feature = st.selectbox("Selecciona característica para histograma", iris.feature_names, index=2)
fig_hist = px.histogram(df, x=hist_feature, color='target_name', nbins=20, marginal='box')
st.plotly_chart(fig_hist, use_container_width=True)

st.markdown('### Scatter matrix (pairplot interactivo)')
fig_scatter = px.scatter_matrix(df, dimensions=iris.feature_names, color='target_name')
fig_scatter.update_layout(height=700)
st.plotly_chart(fig_scatter, use_container_width=True)

# Prediction panel
st.subheader("Predicción interactiva — ingresa las medidas de una flor")
col1, col2 = st.columns(2)
with col1:
    sepal_length = st.number_input("Sepal length (cm)", min_value=0.0, max_value=10.0, value=5.1, step=0.1)
    sepal_width  = st.number_input("Sepal width (cm)", min_value=0.0, max_value=10.0, value=3.5, step=0.1)
with col2:
    petal_length = st.number_input("Petal length (cm)", min_value=0.0, max_value=10.0, value=1.4, step=0.1)
    petal_width  = st.number_input("Petal width (cm)", min_value=0.0, max_value=10.0, value=0.2, step=0.1)

new_sample = np.array([[sepal_length, sepal_width, petal_length, petal_width]])
predict_button = st.button("Predecir especie")
if predict_button:
    pred = clf.predict(new_sample)[0]
    pred_name = iris.target_names[pred]
    st.success(f"Especie predicha: {pred_name}")
    # Show where the point lies in the 3D scatter by adding the point
    df_point = pd.DataFrame(new_sample, columns=iris.feature_names)
    df_point['target_name'] = 'New sample'
    fig3d_point = px.scatter_3d(pd.concat([df, df_point], ignore_index=True),
                               x=x_axis, y=y_axis, z=z_axis, color='target_name', symbol='target_name',
                               hover_data=iris.feature_names)
    st.plotly_chart(fig3d_point, use_container_width=True)

st.markdown('---')
st.write('Archivo del enunciado incluido en el repositorio:')
st.write('- IRIS_SPECIES_CLASSIFICATION_PROJECT.pdf (copiado desde la entrega)')

st.markdown('---')
st.write('**Instrucciones de uso**:')
st.write('1. Instalar dependencias: `pip install -r requirements.txt`')
st.write('2. Ejecutar: `streamlit run Proyecto.py`')
st.write('3. Ajustar parámetros y probar predicciones.')
