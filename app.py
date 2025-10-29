import os
import pandas as pd
import numpy as np
from flask import Flask, render_template, request, redirect, url_for, session, flash
from werkzeug.utils import secure_filename

# --- Modelos de Scikit-learn ---
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.cluster import KMeans
from sklearn.metrics import mean_squared_error, r2_score, accuracy_score, precision_score, recall_score, f1_score, confusion_matrix

# --- Necesarios para graficar ---
import matplotlib
matplotlib.use('Agg')  # Para que funcione en servidor web
import matplotlib.pyplot as plt
import io, uuid
import base64

# --- Configuración de la App ---
app = Flask(__name__)
# Debes cambiar esto por una clave secreta real
app.config['SECRET_KEY'] = 'mysecretkey-change-it-later'
app.config['UPLOAD_FOLDER'] = 'uploads'
os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)

# --- Funciones de Ayuda ---

def allowed_file(filename):
    """Verifica si la extensión del archivo es permitida."""
    return '.' in filename and \
           filename.rsplit('.', 1)[1].lower() in {'csv', 'xlsx'}

def load_data(filepath):
    """Carga datos desde CSV o Excel."""
    try:
        if filepath.endswith('.csv'):
            return pd.read_csv(filepath)
        elif filepath.endswith('.xlsx'):
            return pd.read_excel(filepath)
    except Exception as e:
        flash(f"Error al leer el archivo: {e}", "error")
        return None
    return None

def preprocess_data(df):
    """Limpia los datos (ej. elimina NaNs)."""
    # Para este proyecto, simplemente eliminamos filas con NaNs
    # En una app más avanzada, podrías ofrecer imputación.
    original_rows = len(df)
    df_cleaned = df.dropna()
    rows_dropped = original_rows - len(df_cleaned)
    if rows_dropped > 0:
        flash(f"Se eliminaron {rows_dropped} filas con valores nulos.", "info")
    return df_cleaned

# --- Rutas Principales ---

@app.route('/')
def index():
    """Página principal: muestra carga de archivos y vista previa."""
    table_html = None
    if 'dataframe' in session:
        try:
            df = pd.read_json(session['dataframe'])
            # RF-03: Mostrar las primeras 100 filas
            table_html = df.head(100).to_html(
                classes='min-w-full divide-y divide-gray-200 border border-gray-300',
                border=0,
                justify='left'
            )
        except Exception as e:
            flash(f"Error al cargar datos de la sesión: {e}", "error")
            session.pop('dataframe', None)

    return render_template('index.html', table_html=table_html)

@app.route('/upload', methods=['POST'])
def upload_file():
    """Maneja la carga del archivo."""
    if 'file' not in request.files:
        flash('No se encontró el archivo.', 'error')
        return redirect(url_for('index'))

    file = request.files['file']
    if file.filename == '':
        flash('No se seleccionó ningún archivo.', 'error')
        return redirect(url_for('index'))

    if file and allowed_file(file.filename):
        filename = secure_filename(file.filename)
        filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
        file.save(filepath)

        df = load_data(filepath)

        # RF-02: Validación básica
        if df is None or df.empty:
            flash('El archivo está vacío o tiene un formato incorrecto.', 'error')
            return redirect(url_for('index'))

        if df.select_dtypes(include=np.number).shape[1] == 0:
            flash('El archivo no contiene columnas numéricas.', 'error')
            return redirect(url_for('index'))

        df_cleaned = preprocess_data(df)

        # Guardamos el dataframe procesado en la sesión (como JSON)
        session['dataframe'] = df_cleaned.to_json()
        flash('Archivo cargado y procesado exitosamente.', 'success')
    else:
        flash('Extensión de archivo no permitida. Usar CSV o XLSX.', 'error')

    return redirect(url_for('index'))

@app.route('/reset')
def reset_session():
    """RF-08: Reinicia la sesión."""
    session.clear()
    flash('Sesión reiniciada. Puede cargar un nuevo archivo.', 'info')
    return redirect(url_for('index'))

# --- Rutas de Algoritmos (Páginas) Dany---

def get_session_data():
    """Función de ayuda para obtener datos de sesión."""
    if 'dataframe' not in session:
        flash('Por favor, cargue un archivo de datos primero.', 'error')
        return None, None

    try:
        df = pd.read_json(session['dataframe'])
        # Filtramos columnas para los selectores
        all_columns = df.columns.tolist()
        numeric_columns = df.select_dtypes(include=np.number).columns.tolist()
        # Para regresión logística, buscamos columnas binarias
        binary_columns = [col for col in all_columns if df[col].nunique() == 2]

        return df, {'all': all_columns, 'numeric': numeric_columns, 'binary': binary_columns}
    except Exception as e:
        flash(f"Error al leer datos de sesión: {e}", "error")
        return None, None

#-- Convertidor graficas Valdo

def generate_plots(y_test, predictions, model_type, plot_dir='static/plots'):
    """Genera gráficas y las guarda como archivos temporales"""
    try:
        cleanup_old_plots(plot_dir)
        # Crear directorio si no existe
        os.makedirs(plot_dir, exist_ok=True)
        
        # Generar nombre único para el archivo
        plot_id = str(uuid.uuid4())[:8]
        filename = f"{plot_id}_{model_type}.png"
        filepath = os.path.join(plot_dir, filename)
        
        plt.figure(figsize=(12, 5))
        
        if model_type == 'regression':
            plt.subplot(1, 2, 1)
            plt.scatter(range(len(y_test)), y_test, color='blue', alpha=0.6, label='Valores Reales')
            plt.title('Valores Reales')
            plt.xlabel('Índice de Muestra')
            plt.ylabel('Valor')
            plt.legend()
            
            plt.subplot(1, 2, 2)
            plt.scatter(range(len(predictions)), predictions, color='red', alpha=0.6, label='Predicciones')
            plt.title('Predicciones KNN')
            plt.xlabel('Índice de Muestra')
            plt.ylabel('Valor')
            plt.legend()
            
        else:  # classification
            plt.subplot(1, 2, 1)
            unique_real = list(set(y_test))
            real_counts = [list(y_test).count(val) for val in unique_real]
            plt.bar([str(x) for x in unique_real], real_counts, color='blue', alpha=0.6, label='Reales')
            plt.title('Distribución de Clases Reales')
            plt.xlabel('Clase')
            plt.ylabel('Frecuencia')
            plt.legend()
            
            plt.subplot(1, 2, 2)
            unique_pred = list(set(predictions))
            pred_counts = [list(predictions).count(val) for val in unique_pred]
            plt.bar([str(x) for x in unique_pred], pred_counts, color='red', alpha=0.6, label='Predicciones')
            plt.title('Distribución de Clases Predichas')
            plt.xlabel('Clase')
            plt.ylabel('Frecuencia')
            plt.legend()
        
        plt.tight_layout()
        
        plt.savefig(filepath, format='png', dpi=100, bbox_inches='tight')
        plt.close()
        
        return filename  # Devolver solo el nombre del archivo
        
    except Exception as e:
        print(f"❌ ERROR")
        return None

def cleanup_old_plots(plot_dir='static/plots', max_files=10):
    """Elimina archivos de gráficas antiguos para evitar acumulación"""
    try:
        if os.path.exists(plot_dir):
            files = [os.path.join(plot_dir, f) for f in os.listdir(plot_dir) if f.endswith('.png')]
            files.sort(key=os.path.getmtime)
            
            # Mantener solo los últimos max_files archivos
            for file_to_delete in files[:-max_files]:
                os.remove(file_to_delete)
    except Exception as e:
        print(f"⚠️ Error ")

# --- Fin graficas knn ---

@app.route('/linear-regression')
def linear_regression_page():
    df, columns = get_session_data()
    if df is None:
        return redirect(url_for('index'))

    results = session.pop('results', None) # Obtiene y limpia resultados
    return render_template('linear_regression.html', columns=columns, results=results)

@app.route('/logistic-regression')
def logistic_regression_page():
    df, columns = get_session_data()
    if df is None:
        return redirect(url_for('index'))

    results = session.pop('results', None)
    return render_template('logistic_regression.html', columns=columns, results=results)

@app.route('/kmeans')
def kmeans_page():
    df, columns = get_session_data()
    if df is None:
        return redirect(url_for('index'))

    results = session.pop('results', None)
    return render_template('kmeans.html', columns=columns, results=results)

# --- Rutas de Algoritmos (Ejecución) ---

@app.route('/run/linear-regression', methods=['POST'])
def run_linear_regression():
    df, columns = get_session_data()
    if df is None:
        return redirect(url_for('index'))

    features = request.form.getlist('features')
    target = request.form.get('target')

    if not features or not target:
        flash('Debe seleccionar al menos una variable independiente y una dependiente.', 'error')
        return redirect(url_for('linear_regression_page'))

    try:
        # RF-04: Selección de variables (ya filtradas a numéricas en el HTML)
        X = df[features]
        y = df[target]

        # Dividir datos
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)

        # RF-06: Ejecutar modelo
        model = LinearRegression()
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)

        # RF-07: Mostrar resultados
        results = {
            'type': 'linear_regression',
            'intercept': model.intercept_,
            'coefficients': dict(zip(features, model.coef_)),
            'r2': r2_score(y_test, y_pred),
            'rmse': np.sqrt(mean_squared_error(y_test, y_pred))
        }
        session['results'] = results

    except Exception as e:
        flash(f"Error al ejecutar el modelo: {e}", "error")

    return redirect(url_for('linear_regression_page'))

@app.route('/run/logistic-regression', methods=['POST'])
def run_logistic_regression():
    df, columns = get_session_data()
    if df is None:
        return redirect(url_for('index'))

    features = request.form.getlist('features')
    target = request.form.get('target')

    if not features or not target:
        flash('Debe seleccionar variables y una variable objetivo.', 'error')
        return redirect(url_for('logistic_regression_page'))

    try:
        X = df[features]
        y = df[target]

        # Manejar variables categóricas en features (si las hubiera)
        X = pd.get_dummies(X, drop_first=True)
        # Re-obtener nombres de features por si se crearon dummies
        feature_names = X.columns.tolist()

        # Escalar features numéricas (importante para logística)
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X)

        X_train, X_test, y_train, y_test = train_test_split(X_scaled, y, test_size=0.3, random_state=42, stratify=y)

        model = LogisticRegression(random_state=42)
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)

        # RF-07: Resultados
        cm = confusion_matrix(y_test, y_pred)
        cm_df = pd.DataFrame(cm,
                             index=[f"Real: {c}" for c in model.classes_],
                             columns=[f"Pred: {c}" for c in model.classes_])

        results = {
            'type': 'logistic_regression',
            'accuracy': accuracy_score(y_test, y_pred),
            'precision': precision_score(y_test, y_pred, average='binary', pos_label=model.classes_[1]),
            'recall': recall_score(y_test, y_pred, average='binary', pos_label=model.classes_[1]),
            'f1': f1_score(y_test, y_pred, average='binary', pos_label=model.classes_[1]),
            'confusion_matrix_html': cm_df.to_html(classes='table-auto border border-gray-300', border=0)
        }
        session['results'] = results

    except Exception as e:
        flash(f"Error al ejecutar el modelo: {e}. Asegúrese que la variable objetivo sea binaria.", "error")

    return redirect(url_for('logistic_regression_page'))

@app.route('/run/kmeans', methods=['POST'])
def run_kmeans():
    df, columns = get_session_data()
    if df is None:
        return redirect(url_for('index'))

    features = request.form.getlist('features')
    try:
        # RF-05: Parámetro k configurable
        k = int(request.form.get('k_clusters', 3))
        if k < 2:
            k = 2
    except ValueError:
        k = 3

    if not features:
        flash('Debe seleccionar al menos una variable.', 'error')
        return redirect(url_for('kmeans_page'))

    try:
        X = df[features]

        # Manejar categóricas si se seleccionaron por error
        X = pd.get_dummies(X, drop_first=True)

        # Es crucial escalar los datos para K-Means
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X)

        model = KMeans(n_clusters=k, random_state=42, n_init=10)
        model.fit(X_scaled)

        labels = model.labels_
        inertia = model.inertia_
        cluster_sizes_raw = pd.Series(labels).value_counts()

        # --- INICIO DE LA CORRECCIÓN ---
        # Convertimos tipos de Numpy (int64, float64) a tipos nativos de Python (int, float)
        # para que sean serializables en la sesión JSON.

        # model.inertia_ es numpy.float64
        inertia_py = float(inertia)

        # cluster_sizes_raw.items() puede tener llaves y/o valores numpy.int64
        cluster_sizes_py = {int(key): int(value) for key, value in cluster_sizes_raw.items()}
        # --- FIN DE LA CORRECCIÓN ---

        results = {
            'type': 'kmeans',
            'k': k, # 'k' ya es un int de Python, así que está bien
            'inertia': inertia_py,
            'cluster_sizes': cluster_sizes_py,
        }
        session['results'] = results

    except Exception as e:
        flash(f"Error al ejecutar el modelo: {e}", "error")

    return redirect(url_for('kmeans_page'))

# --- Rutas de Algoritmos (Páginas) Valdo---

@app.route('/knn-classification')
def knn_classification_page():
    df, columns = get_session_data()
    if df is None:
        return redirect(url_for('index'))
    results = session.pop('results', None)
    return render_template('knn_classification.html', columns=columns, results=results)

@app.route('/knn-regression')
def knn_regression_page():
    df, columns = get_session_data()
    if df is None:
        return redirect(url_for('index'))
    results = session.pop('results', None)
    return render_template('knn_regression.html', columns=columns, results=results)

# --- Ejecución de KNN Classification ---
@app.route('/run/knn-classification', methods=['POST'])
def run_knn_classification():
    
    df, columns = get_session_data()
    if df is None:
        return redirect(url_for('index'))

    features = request.form.getlist('features')
    target = request.form.get('target')
    k_neighbors = int(request.form.get('k_neighbors', 5))

    if not features or not target:
        flash('Debe seleccionar variables predictoras y una variable objetivo.', 'error')
        return redirect(url_for('knn_classification_page'))

    try:
        X = df[features]
        y = df[target]

        # Escalar features (IMPORTANTE para KNN)
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X)

        X_train, X_test, y_train, y_test = train_test_split(
            X_scaled, y, test_size=0.3, random_state=42, stratify=y
        )

        # RF-06: Ejecutar modelo KNN
        from sklearn.neighbors import KNeighborsClassifier
        model = KNeighborsClassifier(n_neighbors=k_neighbors)
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)

        plot_filename = generate_plots(y_test, y_pred, 'classification')

        # RF-07: Resultados
        cm = confusion_matrix(y_test, y_pred)
        cm_df = pd.DataFrame(cm,
                           index=[f"Real: {c}" for c in model.classes_],
                           columns=[f"Pred: {c}" for c in model.classes_])

        results = {
            'type': 'knn_classification',
            'k': k_neighbors,
            'accuracy': accuracy_score(y_test, y_pred),
            'precision': precision_score(y_test, y_pred, average='weighted', zero_division=0),
            'recall': recall_score(y_test, y_pred, average='weighted', zero_division=0),
            'f1': f1_score(y_test, y_pred, average='weighted', zero_division=0),
            'confusion_matrix_html': cm_df.to_html(classes='table-auto border border-gray-300', border=0),
            'plot_filename': plot_filename
        }
        session['results'] = results

    except Exception as e:
        flash(f"Error al ejecutar KNN Clasificación: {e}", "error")

    return redirect(url_for('knn_classification_page'))

# --- Ejecución de KNN Regression ---
@app.route('/run/knn-regression', methods=['POST'])
def run_knn_regression():
    df, columns = get_session_data()
    if df is None:
        return redirect(url_for('index'))

    features = request.form.getlist('features')
    target = request.form.get('target')
    k_neighbors = int(request.form.get('k_neighbors', 5))

    if not features or not target:
        flash('Debe seleccionar variables predictoras y una variable objetivo.', 'error')
        return redirect(url_for('knn_regression_page'))

    try:
        X = df[features]
        y = df[target]

        # Escalar features
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X)

        X_train, X_test, y_train, y_test = train_test_split(
            X_scaled, y, test_size=0.3, random_state=42
        )

        # RF-06: Ejecutar modelo KNN Regression
        from sklearn.neighbors import KNeighborsRegressor
        from sklearn.metrics import mean_absolute_error

        model = KNeighborsRegressor(n_neighbors=k_neighbors)
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)

        plot_filename = generate_plots(y_test, y_pred, 'regression')

        # RF-07: Resultados
        results = {
            'type': 'knn_regression',
            'k': k_neighbors,
            'r2': r2_score(y_test, y_pred),
            'mse': mean_squared_error(y_test, y_pred),
            'rmse': np.sqrt(mean_squared_error(y_test, y_pred)),
            'mae': mean_absolute_error(y_test, y_pred),
            'plot_filename': plot_filename
        }
        session['results'] = results

        print(f"🔍 Results dict: {list(results.keys())}")

    except Exception as e:
        flash(f"Error al ejecutar KNN Regresión: {e}", "error")

    return redirect(url_for('knn_regression_page'))

# --- Iniciar la App ---

if __name__ == '__main__':
    app.run(debug=True)

