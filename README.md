
# Iris Species Classification — Proyecto

Presentado por: Isaac Pumarejo, Alejandro Echeverria, Edwin Carvajal, Karolaith Orozco

**Resumen**
Este repositorio contiene una aplicación en Streamlit que entrena un clasificador (Random Forest)
sobre el dataset Iris y permite hacer predicciones interactivas.

**Contenido**
- `Proyecto.py` — App principal en Streamlit.
- `requirements.txt` — Dependencias necesarias.
- `IRIS_SPECIES_CLASSIFICATION_PROJECT.pdf` — Copia del enunciado entregado.
- `aux_model.pkl` — Modelo entrenado (se genera al correr la app).
- `.gitignore`

**Cómo ejecutarla**
1. Clona o descarga este repositorio.
2. Crea un entorno virtual (recomendado).
3. Instala dependencias:

   pip install -r requirements.txt

4. Ejecuta la app:

   streamlit run Proyecto.py
   

**Lo que incluye la app**
- Entrenamiento automático de un Random Forest (puedes cambiar parámetros desde la barra lateral).
- Métricas: Accuracy, Precision, Recall y F1 (macro).
- Visualizaciones interactivas (3D scatter, histogramas, scatter matrix).
- Panel para ingresar medidas y predecir la especie; la nueva muestra se muestra en el gráfico 3D.
- Copia del enunciado en PDF.

**Notas**
- El dataset Iris se carga usando `sklearn.datasets.load_iris`.
- El proyecto está pensado para entregarse en GitHub con todos los miembros del equipo.
- Ruta del enunciado original incluida en el proyecto: `/mnt/data/IRIS_SPECIES_CLASSIFICATION PROYECT.pdf` (archivo copiado a este repositorio).

