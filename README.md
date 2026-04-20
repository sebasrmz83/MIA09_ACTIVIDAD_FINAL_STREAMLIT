# 🏠 Airbnb Seattle — Dashboard Analítico Interactivo

**Maestría en Inteligencia Artificial y Ciencia de Datos**  
MIA09 · Sistemas de Soporte a la Decisión · Actividad Final  
**Autor:** Sebastián Vicente Ramírez Pérez  
**Institución:** Global Open Campus University  
**Fecha:** Abril 2026

---

## 📋 Descripción

Dashboard analítico interactivo desarrollado en Python con Streamlit para el análisis del mercado de alojamientos Airbnb en Seattle, WA, EE. UU. 
La aplicación integra análisis exploratorio de datos, visualizaciones geoespaciales, modelos de Machine Learning y capacidades de exportación de resultados.

---

## ⚙️ Requisitos Previos

Asegúrate de tener instalado lo siguiente antes de ejecutar la aplicación:

- **Python 3.10 o superior** → [https://www.python.org/downloads/](https://www.python.org/downloads/)
- **Visual Studio Code** → [https://code.visualstudio.com/](https://code.visualstudio.com/)

### Instalación de dependencias

Abre una terminal y ejecuta:

```bash
pip install streamlit, pandas, numpy, plotly, matplotlib, seaborn, scikit-learn
```

---

## 🚀 Cómo ejecutar la aplicación paso a paso

### 1. Abrir el proyecto en VS Code

1. Abre **Visual Studio Code**.
2. Ve al menú **Archivo → Abrir carpeta...** y selecciona la carpeta donde guardaste el archivo `MIA09_AF_AIRBNB_SEATTLE_APP_SVRP.py`.

---

### 2. Abrir la terminal integrada

Desde VS Code abre la terminal:

- **Menú superior:** `Terminal → Nueva terminal`


Se abrirá un panel de terminal en la parte inferior de VS Code.

---

### 3. Cambiar de PowerShell a Terminal (CMD o Bash)

Si la terminal abierta dice **PowerShell** en la esquina superior derecha del panel, cámbiala así:

1. Haz clic en la flecha `˅` que aparece junto al nombre **powershell** en la barra del panel de terminal.
2. Selecciona **Command Prompt** (CMD) o **Git Bash** de la lista desplegable.
3. Se abrirá una nueva pestaña de terminal con el tipo seleccionado.

> 💡 También puedes cambiar el shell predeterminado en `Archivo → Preferencias → Configuración`, buscando `terminal.integrated.defaultProfile`.

---

### 4. Navegar a la carpeta del proyecto

Si la terminal no apunta ya a la carpeta del proyecto, usa el comando `cd` para ir a la carpeta:

```bash
cd ruta/a/tu/carpeta
```

**Ejemplo en Windows:**
```bash
cd C:\Users\TuUsuario\Documentos\MIA09_Actividad_Final
```

**Ejemplo en Mac/Linux:**
```bash
cd ~/Documentos/MIA09_Actividad_Final
```

---

### 5. Ejecutar la aplicación Streamlit

Copia y pega el siguiente comando en la terminal y presiona **Enter**:

```bash
streamlit run MIA09_AF_AIRBNB_SEATTLE_APP_SVRP.py
```

Streamlit iniciará un servidor local y abrirá automáticamente el navegador en:

```
http://localhost:8501
```

> Si el navegador no abre automáticamente, copia esa dirección y pégala en tu navegador manualmente.

---

### 6. Detener la aplicación

Para detener el servidor de Streamlit, regresa a la terminal y presiona:

```
Ctrl + C
```

Verás un mensaje de confirmación y el servidor se cerrará.

---

## 📂 Datasets (Opcionales)

La aplicación funciona **sin necesidad de cargar archivos** gracias a su modo de datos de demostración activado por defecto. 
Si deseas trabajar con los datos reales de Kaggle, descarga los tres archivos CSV del dataset:

🔗 [https://www.kaggle.com/datasets/airbnb/seattle](https://www.kaggle.com/datasets/airbnb/seattle)

| Archivo | Descripción | Registros |
|---|---|---|
| `listings.csv` | Información de cada propiedad | 3,818 |
| `calendar.csv` | Disponibilidad y precios diarios | 1,393,570 |
| `reviews.csv` | Reseñas de huéspedes | 84,849 |

Una vez descargados, cárgalos desde el **panel lateral izquierdo** de la aplicación.

---

## 🗂️ Pestañas de la Aplicación

La aplicación está organizada en **6 pestañas** accesibles desde la barra de navegación superior:

---

### 📊 Pestaña 1 — Resumen

Panel principal con los indicadores clave del mercado:

- **KPIs principales:** número de alojamientos filtrados, precio promedio y mediana por noche, rating promedio y total de reseñas.
- **Gráfico de dona:** distribución de alojamientos por tipo de habitación (Entire home, Private room, Shared room).
- **Gráfico de barras horizontal:** Top 10 vecindarios con más alojamientos.
- **Histograma de precios:** distribución de precios por noche con líneas de media y mediana.

---

### 📅 Pestaña 2 — Calendario & Precios

Análisis temporal de precios y disponibilidad:

- **Gráfico de barras + línea:** evolución mensual del precio promedio y la mediana a lo largo del año (se observa el pico en junio–agosto y el valle en diciembre–febrero).
- **Gráfico de barras de calor:** porcentaje de ocupación por día de la semana.
- **Gráfico de área:** ingresos diarios del listing con mayor facturación del dataset.

---

### 🗺️ Pestaña 3 — Mapa Geográfico

Visualización geoespacial de los alojamientos en Seattle:

- **Modo Dispersión:** mapa interactivo con hasta 2,000 alojamientos representados por puntos coloreados según el precio.
- **Modo Mapa de Calor:** densidad geográfica de concentración de alojamientos.
- Ambos modos permiten hacer zoom, pan y ver información detallada al pasar el cursor.

---

### 🔬 Pestaña 4 — EDA Avanzado

Exploración estadística profunda con cinco análisis seleccionables:

- **Matriz de Correlación:** heatmap de Pearson entre variables numéricas, con tabla de correlaciones ordenada por fuerza respecto al precio.
- **Precio por Tipo de Propiedad:** comparativa del precio promedio entre los 8 tipos de propiedad más frecuentes.
- **Distribución de Review Scores:** histogramas de los 7 índices de puntuación (rating, precisión, limpieza, check-in, comunicación, ubicación y valor).
- **Boxplot por Tipo de Habitación:** distribución de precios con detección visual de outliers por categoría.
- **Análisis de Outliers:** detección por método IQR y scatter plot de precio vs. capacidad con límite estadístico marcado.

---

### 🤖 Pestaña 5 — Modelos ML

Módulo de Machine Learning con tres modos de análisis:

- **📈 Regresión — Predicción de Precio:**
  Entrena hasta 5 modelos (Linear Regression, Ridge, Lasso, Random Forest, Gradient Boosting) para predecir el precio por noche. Muestra métricas comparativas (RMSE, MAE, R²) e importancia de variables del Random Forest.

- **🏅 Clasificación — Predicción Superhost:**
  Clasifica si un anfitrión es Superhost mediante un Random Forest Classifier. Muestra accuracy, reporte de clasificación por clase e importancia de variables.

- **🔵 Clustering — Segmentación:**
  Aplica K-Means con el rango de K elegido por el usuario. Incluye gráfico del Codo (inercia) y Silhouette Score para seleccionar K óptimo, perfiles de clusters y scatter de segmentación.

---

### 📥 Pestaña 6 — Exportar

Descarga de resultados en formato CSV:

- **Estadísticas descriptivas** del dataset filtrado.
- **Dataset de listings filtrado** con las columnas principales.
- **Resumen del análisis exploratorio** con métricas clave del proyecto.

---

## 🔧 Filtros Globales (Panel Lateral)

Todos los análisis responden en tiempo real a los filtros del panel lateral izquierdo:

| Filtro | Descripción |
|---|---|
| Tipo de habitación | Filtra por Entire home/apt, Private room, Shared room |
| Vecindario | Selección múltiple de los top vecindarios |
| Rango de precio | Slider de precio mínimo a máximo por noche (USD) |

---

## 🛠️ Stack Tecnológico

| Librería | Rol |
|---|---|
| Streamlit ≥ 1.32 | Framework web interactivo |
| Pandas ≥ 2.0 | Manipulación de datos |
| NumPy ≥ 1.26 | Operaciones vectorizadas |
| Plotly ≥ 5.20 | Visualizaciones interactivas y mapas |
| Matplotlib ≥ 3.8 | Gráficos auxiliares |
| Seaborn ≥ 0.13 | Heatmap de correlación |
| Scikit-learn ≥ 1.4 | Modelos ML, métricas y clustering |

---

## 📌 Notas

- La aplicación incluye **modo de demostración** con datos sintéticos estadísticamente representativos, activado por defecto. No es necesario cargar archivos para explorar todas las funcionalidades.
- El caché de datos (`@st.cache_data`) garantiza que los datos se procesen una sola vez, mejorando el rendimiento de la aplicación.
- En la pestaña ML, los modelos se entrenan al presionar el botón correspondiente; el entrenamiento puede tardar unos segundos dependiendo del tamaño del dataset y la capacidad del equipo.
