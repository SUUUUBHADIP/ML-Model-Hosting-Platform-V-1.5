#basic imports

import json
import os
import sqlite3
from datetime import datetime
import re
import traceback
import numpy as np
import pandas as pd
import joblib

#flask related imports

from flask import (
    Flask, flash, g, redirect, 
    render_template, request, session, url_for, send_from_directory
)
from flask_login import (
    LoginManager, UserMixin, current_user, 
    login_required, login_user, logout_user
)

#ml learning 

from sklearn.ensemble import (
    GradientBoostingClassifier, GradientBoostingRegressor,
    RandomForestClassifier, RandomForestRegressor
)
from sklearn.linear_model import LinearRegression, LogisticRegression

from sklearn.metrics import (
    accuracy_score, f1_score, mean_absolute_error,
    mean_squared_error, precision_score, r2_score, recall_score
)
from sklearn.model_selection import train_test_split

from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder

#security

from werkzeug.security import check_password_hash, generate_password_hash
from werkzeug.utils import secure_filename
from werkzeug.exceptions import RequestEntityTooLarge

#random

import scipy.stats as stats


# =========================================================
# App Initialization & Security Config
# =========================================================

app = Flask(__name__)
app.secret_key = 'super-secret-lab-notebook-key-have-to-change-in-production'

# Payload & Security Settings
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024  # i.e 16 MB limit
app.config.update(
    SESSION_COOKIE_HTTPONLY=True,
    SESSION_COOKIE_SAMESITE='Lax',
    SESSION_COOKIE_SECURE=not app.debug
)

ALLOWED_EXTENSIONS = {'csv'}

UPLOAD_FOLDER = os.path.join(app.root_path, 'uploads')
MODEL_FOLDER = os.path.join(app.root_path, 'models')
DATABASE = os.path.join(app.root_path, 'users.db')

app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER
app.config['MODEL_FOLDER'] = MODEL_FOLDER
app.config['DATABASE'] = DATABASE

os.makedirs(UPLOAD_FOLDER, exist_ok=True)
os.makedirs(MODEL_FOLDER, exist_ok=True)

#def to check the extention of allowed files
def allowed_file(filename):
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS

#if the uploaded file is greator than MAX_CONTENT_LENGTH
@app.errorhandler(RequestEntityTooLarge)
def handle_file_size_error(e):
    flash('File size exceeds the maximum upload limit (16 MB).')
    return redirect(url_for('index'))

# =========================================================
# Flask-Login Setup
# =========================================================

login_manager = LoginManager()
login_manager.init_app(app)
login_manager.login_view = 'login'

class User(UserMixin):
    def __init__(self, id, username, password_hash):
        self.id = id
        self.username = username
        self.password_hash = password_hash

@login_manager.user_loader
def load_user(user_id):
    db = get_db()
    user = db.execute('SELECT * FROM users WHERE id = ?', (user_id,)).fetchone()
    if user:
        return User(id=user['id'], username=user['username'], password_hash=user['password_hash'])
    return None

# =========================================================
# Database Helpers
# =========================================================

#_# SQL SUCKS!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!

@app.teardown_appcontext
def close_db(error):
    db = g.pop('db', None)
    if db is not None:
        db.close()

def get_db():
    if 'db' not in g:
        g.db = sqlite3.connect(app.config['DATABASE'])
        g.db.row_factory = sqlite3.Row
    return g.db

def init_db():
    with app.app_context():
        db = get_db()
        cursor = db.cursor()
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS users (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                username TEXT UNIQUE NOT NULL,
                password_hash TEXT NOT NULL
            )
        ''')
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS history (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id INTEGER NOT NULL,
                filename TEXT NOT NULL,
                model_type TEXT NOT NULL,
                target_column TEXT NOT NULL,
                metric_name TEXT NOT NULL,
                metric_value REAL NOT NULL,
                model_file_path TEXT,
                dataset_file_path TEXT,
                created_at TEXT NOT NULL,
                FOREIGN KEY (user_id) REFERENCES users (id)
            )
        ''')
        db.commit()

with app.app_context():
    init_db()

# =========================================================
# Isolated Storage Helpers
# =========================================================

def get_user_upload_dir():
    path = os.path.join(app.config['UPLOAD_FOLDER'], f"user_{current_user.id}")
    os.makedirs(path, exist_ok=True)
    return path

def get_user_model_dir():
    path = os.path.join(app.config['MODEL_FOLDER'], f"user_{current_user.id}")
    os.makedirs(path, exist_ok=True)
    return path

# =========================================================
# Authentication Routes
# =========================================================

@app.route('/register', methods=['GET', 'POST'])
def register():
    if current_user.is_authenticated:
        return redirect(url_for('index'))

    if request.method == 'POST':
        username = request.form.get('username', '').strip()
        password = request.form.get('password', '').strip()

        if not username or not password:
            flash('Both username and password are required.')
            return render_template('register.html')

        db = get_db()
        existing = db.execute('SELECT id FROM users WHERE username = ?', (username,)).fetchone()
        if existing:
            flash('Username is already taken.')
            return render_template('register.html')

        hashed_pw = generate_password_hash(password)
        db.execute('INSERT INTO users (username, password_hash) VALUES (?, ?)', (username, hashed_pw))
        db.commit()

        flash('Account created successfully! Please log in.')
        return redirect(url_for('login'))

    return render_template('register.html')


@app.route('/login', methods=['GET', 'POST'])
def login():
    if current_user.is_authenticated:
        return redirect(url_for('index'))

    if request.method == 'POST':
        username = request.form.get('username', '').strip()
        password = request.form.get('password', '').strip()

        db = get_db()
        user_row = db.execute('SELECT * FROM users WHERE username = ?', (username,)).fetchone()

        if user_row and check_password_hash(user_row['password_hash'], password):
            user = User(id=user_row['id'], username=user_row['username'], password_hash=user_row['password_hash'])
            login_user(user)
            return redirect(url_for('index'))

        flash('Invalid username or password.')

    return render_template('login.html')


@app.route('/logout')
@login_required
def logout():
    logout_user()
    session.clear()
    flash('You have been logged out.')
    return redirect(url_for('login'))

# =========================================================
# Pipeline Routes (Protected)
# =========================================================

@app.route('/')
def index():
    if not current_user.is_authenticated:
        return redirect(url_for('login'))

    user_upload_dir = get_user_upload_dir()
    dataset_exists = 'active_dataset' in session and os.path.exists(
        os.path.join(user_upload_dir, session.get('active_dataset', ''))
    )
    model_trained = os.path.exists(os.path.join(get_user_model_dir(), 'model.pkl'))

    return render_template(
        'index.html', 
        dataset_exists=dataset_exists, 
        model_trained=model_trained
    )


@app.route('/upload', methods=['POST'])
@login_required
def upload():
    if 'file' not in request.files:
        flash('No file provided.')
        return redirect(url_for('index'))
    
    file = request.files['file']
    if file.filename == '':
        flash('No file selected.')
        return redirect(url_for('index'))

    if file and allowed_file(file.filename):
        filename = secure_filename(file.filename)
        user_upload_dir = get_user_upload_dir()
        file_path = os.path.join(user_upload_dir, filename)
        file.save(file_path)
        
        session['active_dataset'] = filename
        flash(f'Dataset "{filename}" uploaded successfully.')

        #debating weather to redirect after uploading the csv... meh lets just redirect them as a quality of life.
        return redirect(url_for('analyze'))
    
    else:
        flash('Please upload a valid CSV file.')
        return redirect(url_for('index'))


@app.route('/analyze')
@login_required
def analyze():
    active_dataset = session.get('active_dataset')
    user_upload_dir = get_user_upload_dir()

    if not active_dataset or not os.path.exists(os.path.join(user_upload_dir, active_dataset)):
        flash('Please upload a dataset first.')
        return redirect(url_for('index'))

    file_path = os.path.join(user_upload_dir, active_dataset)
    df = pd.read_csv(file_path)

    rows = df.shape[0]
    columns = df.shape[1]
    
    for col in df.columns:
        if df[col].dtype == 'object':
            try:
                df[col] = pd.to_numeric(df[col])
            except (ValueError, TypeError):
                pass

    num_df = df.select_dtypes(include=[np.number])
    cat_df = df.select_dtypes(exclude=[np.number])

    numeric_columns = list(num_df.columns)
    categorical_columns = list(cat_df.columns)

    missing_series = df.isnull().sum()
    total_missing = int(missing_series.sum())
    missing_values = missing_series[missing_series > 0].to_dict()
    duplicate_rows = int(df.duplicated().sum())

    column_info = [
        {
            'name': col,
            'dtype': str(df[col].dtype),
            'unique': int(df[col].nunique()),
            'missing': int(df[col].isnull().sum())
        }
        for col in df.columns
    ]

    statistics = []
    for col in numeric_columns:
        s = df[col].dropna()
        if not s.empty:
            statistics.append({
                'name': col,
                'mean': float(s.mean()),
                'median': float(s.median()),
                'std': float(s.std()) if len(s) > 1 else 0.0,
                'min': float(s.min()),
                'max': float(s.max())
            })

    model_trained = os.path.exists(os.path.join(get_user_model_dir(), 'model.pkl'))
    cleaned_exists = os.path.exists(os.path.join(user_upload_dir, f"cleaned_{active_dataset}"))

    return render_template(
        'analyze.html', 
        filename=active_dataset,
        rows=rows,
        columns=columns,
        numeric_columns=numeric_columns,
        categorical_columns=categorical_columns,
        total_missing=total_missing,
        duplicate_rows=duplicate_rows,
        missing_values=missing_values,
        column_info=column_info,
        statistics=statistics,
        cleaned_exists=cleaned_exists,
        dataset_exists=True,
        model_trained=model_trained
    )


@app.route("/analyze/clean", methods=["POST"])
@login_required
def analyze_clean():
    active_dataset = session.get('active_dataset')
    user_upload_dir = get_user_upload_dir()

    if not active_dataset or not os.path.exists(os.path.join(user_upload_dir, active_dataset)):
        flash("Please upload a CSV file first.")
        return redirect(url_for("index"))

    try:
        file_path = os.path.join(user_upload_dir, active_dataset)
        df = pd.read_csv(file_path)

        cleaned_df = df.copy()
        cleaning_report = []

        for column in cleaned_df.columns:
            missing_count = int(cleaned_df[column].isna().sum())
            if missing_count == 0:
                continue

            series = cleaned_df[column]
            col_lower = str(column).lower()

            is_id_column = (
                re.search(r'(id|uuid|guid|account|customer|user|code|num)', col_lower) is not None
                or (not pd.api.types.is_numeric_dtype(series) and series.dropna().nunique() == len(series.dropna()))
            )

            if is_id_column:
                cleaned_df[column] = series.fillna("UNKNOWN")
                cleaning_report.append({
                    "column": column,
                    "type": "Identifier",
                    "missing": missing_count,
                    "strategy": "UNKNOWN",
                    "value": "UNKNOWN",
                    "reason": "Column appears to contain identifiers."
                })
                continue

            if pd.api.types.is_numeric_dtype(series):
                clean_s = series.dropna()
                if clean_s.empty:
                    strategy, val, reason = "median", 0.0, "Series is empty."
                else:
                    skewness = float(clean_s.skew()) if len(clean_s) > 2 else 0.0
                    if abs(skewness) > 1.0:
                        val = float(clean_s.median())
                        strategy = "median"
                        reason = f"Highly skewed data (skewness: {skewness:.2f}); median used."
                    else:
                        val = float(clean_s.mean())
                        strategy = "mean"
                        reason = f"Relatively symmetric data (skewness: {skewness:.2f}); mean used."

                cleaned_df[column] = series.fillna(val)
                cleaning_report.append({
                    "column": column,
                    "type": "Numeric",
                    "missing": missing_count,
                    "strategy": strategy,
                    "value": round(val, 4),
                    "reason": reason
                })
                continue

            if pd.api.types.is_bool_dtype(series):
                mode_s = series.mode(dropna=True)
                if not mode_s.empty:
                    replacement = bool(mode_s.iloc[0])
                    cleaned_df[column] = series.fillna(replacement)
                    cleaning_report.append({
                        "column": column,
                        "type": "Boolean",
                        "missing": missing_count,
                        "strategy": "mode",
                        "value": str(replacement),
                        "reason": "Most common boolean value used."
                    })
                continue

            mode_s = series.mode(dropna=True)
            if not mode_s.empty:
                replacement = mode_s.iloc[0]
                cleaned_df[column] = series.fillna(replacement)
                cleaning_report.append({
                    "column": column,
                    "type": "Categorical/Text",
                    "missing": missing_count,
                    "strategy": "mode",
                    "value": str(replacement),
                    "reason": "Most common value used."
                })
            else:
                cleaned_df[column] = series.fillna("UNKNOWN")
                cleaning_report.append({
                    "column": column,
                    "type": "Categorical/Text",
                    "missing": missing_count,
                    "strategy": "UNKNOWN",
                    "value": "UNKNOWN",
                    "reason": "No valid values were available."
                })

        cleaned_filename = f"cleaned_{active_dataset}"
        cleaned_path = os.path.join(user_upload_dir, cleaned_filename)
        cleaned_df.to_csv(cleaned_path, index=False)

        flash("Dataset cleaned successfully!")

        numeric_cols = df.select_dtypes(include=np.number).columns.tolist()
        categorical_cols = df.select_dtypes(include=["object", "category", "bool"]).columns.tolist()

        statistics = [
            {
                "name": column,
                "count": int(df[column].count()),
                "mean": float(df[column].mean()) if pd.notna(df[column].mean()) else None,
                "std": float(df[column].std()) if pd.notna(df[column].std()) else None,
                "min": float(df[column].min()) if pd.notna(df[column].min()) else None,
                "q1": float(df[column].quantile(0.25)) if pd.notna(df[column].quantile(0.25)) else None,
                "median": float(df[column].median()) if pd.notna(df[column].median()) else None,
                "q3": float(df[column].quantile(0.75)) if pd.notna(df[column].quantile(0.75)) else None,
                "max": float(df[column].max()) if pd.notna(df[column].max()) else None
            }
            for column in numeric_cols
        ]

        return render_template(
            "analyze.html",
            filename=active_dataset,
            rows=len(df),
            columns=len(df.columns),
            numeric_columns=numeric_cols,
            categorical_columns=categorical_cols,
            total_missing=int(df.isna().sum().sum()),
            missing_values={
                column: int(count)
                for column, count in df.isna().sum().items()
                if count > 0
            },
            duplicate_rows=int(df.duplicated().sum()),
            column_info=[
                {
                    "name": column,
                    "dtype": str(df[column].dtype),
                    "missing": int(df[column].isna().sum()),
                    "unique": int(df[column].nunique(dropna=True))
                }
                for column in df.columns
            ],
            statistics=statistics,
            cleaning_report=cleaning_report,
            cleaned=True,
            cleaned_exists=True,
            cleaned_rows=len(cleaned_df),
            cleaned_missing=int(cleaned_df.isna().sum().sum()),
            dataset_exists=True,
            model_trained=os.path.exists(os.path.join(get_user_model_dir(), 'model.pkl'))
        )

    except Exception as e:
        traceback.print_exc()
        flash(f"Could not clean dataset: {e}")
        return redirect(url_for("analyze"))


@app.route('/analyze/correlation', methods=['POST'])
@login_required
def analyze_correlation():
    active_dataset = session.get('active_dataset')
    user_upload_dir = get_user_upload_dir()

    if not active_dataset or not os.path.exists(os.path.join(user_upload_dir, active_dataset)):
        flash('No active dataset found.')
        return redirect(url_for('index'))

    x_col = request.form.get('x_column')
    y_col = request.form.get('y_column')

    file_path = os.path.join(user_upload_dir, active_dataset)
    df = pd.read_csv(file_path)

    for col in [x_col, y_col]:
        if col in df.columns and df[col].dtype == 'object':
            try:
                df[col] = pd.to_numeric(df[col])
            except (ValueError, TypeError):
                pass

    if x_col not in df.columns or y_col not in df.columns:
        flash('Invalid columns selected for correlation.')
        return redirect(url_for('analyze'))

    valid_df = df[[x_col, y_col]].dropna()
    
    if len(valid_df) < 2:
        flash('Not enough valid numerical data points for correlation.')
        return redirect(url_for('analyze'))

    pearson_val = float(valid_df[x_col].corr(valid_df[y_col], method='pearson'))
    spearman_val = float(valid_df[x_col].corr(valid_df[y_col], method='spearman'))

    if abs(pearson_val) > 0.7:
        interpretation = "Strong linear correlation."
    elif abs(pearson_val) > 0.3:
        interpretation = "Moderate linear correlation."
    else:
        interpretation = "Weak or no linear correlation."

    scatter_data = [{'x': float(r[x_col]), 'y': float(r[y_col])} for _, r in valid_df.iterrows()]

    num_df = df.select_dtypes(include=[np.number])
    cat_df = df.select_dtypes(exclude=[np.number])

    column_info = [
        {
            'name': col,
            'dtype': str(df[col].dtype),
            'unique': int(df[col].nunique()),
            'missing': int(df[col].isnull().sum())
        }
        for col in df.columns
    ]

    statistics = [
        {
            'name': col,
            'mean': float(df[col].mean()),
            'median': float(df[col].median()),
            'std': float(df[col].std()) if len(df[col].dropna()) > 1 else 0.0,
            'min': float(df[col].min()),
            'max': float(df[col].max())
        }
        for col in num_df.columns
    ]

    cleaned_exists = os.path.exists(os.path.join(user_upload_dir, f"cleaned_{active_dataset}"))

    return render_template(
        'analyze.html',
        filename=active_dataset,
        rows=df.shape[0],
        columns=df.shape[1],
        numeric_columns=list(num_df.columns),
        categorical_columns=list(cat_df.columns),
        total_missing=int(df.isnull().sum().sum()),
        duplicate_rows=int(df.duplicated().sum()),
        missing_values=df.isnull().sum()[df.isnull().sum() > 0].to_dict(),
        column_info=column_info,
        statistics=statistics,
        selected_x=x_col,
        selected_y=y_col,
        pearson=pearson_val,
        spearman=spearman_val,
        correlation_count=len(valid_df),
        interpretation=interpretation,
        scatter_data=scatter_data,
        cleaned_exists=cleaned_exists,
        dataset_exists=True,
        model_trained=os.path.exists(os.path.join(get_user_model_dir(), 'model.pkl'))
    )


@app.route('/analyze/distribution', methods=['GET', 'POST'])
@login_required
def analyze_distribution():
    active_dataset = session.get('active_dataset')
    user_upload_dir = get_user_upload_dir()

    if not active_dataset or not os.path.exists(os.path.join(user_upload_dir, active_dataset)):
        flash('Please upload a dataset first.')
        return redirect(url_for('index'))

    df = pd.read_csv(os.path.join(user_upload_dir, active_dataset))
    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()

    if not numeric_cols:
        flash('No numeric columns available for distribution analysis.')
        return redirect(url_for('analyze'))

    selected_col = request.args.get('col') or request.form.get('col') or numeric_cols[0]
    if selected_col not in numeric_cols:
        selected_col = numeric_cols[0]

    series = df[selected_col].dropna()

    mean_val = float(series.mean())
    variance_val = float(series.var())
    std_val = float(series.std())

    m1 = 0.0
    m2 = float(stats.moment(series, moment=2))
    m3 = float(stats.moment(series, moment=3))
    m4 = float(stats.moment(series, moment=4))

    skewness = float(series.skew())
    beta_1 = float(skewness ** 2)
    excess_kurtosis = float(series.kurtosis())
    beta_2 = float(excess_kurtosis + 3)

    counts, bin_edges = np.histogram(series, bins=20)
    max_count = int(counts.max()) if len(counts) > 0 else 1
    
    histogram_data = []
    for i in range(len(counts)):
        histogram_data.append({
            'bin_start': round(float(bin_edges[i]), 2),
            'bin_end': round(float(bin_edges[i+1]), 2),
            'count': int(counts[i]),
            'height_percent': round((counts[i] / max_count) * 100, 2)
        })

    svg_points = []
    if len(series) > 1 and std_val > 0:
        kde = stats.gaussian_kde(series)
        x_eval = np.linspace(series.min(), series.max(), 50)
        kde_vals = kde(x_eval)
        max_kde = kde_vals.max() if kde_vals.max() > 0 else 1

        for idx, (x, y) in enumerate(zip(x_eval, kde_vals)):
            svg_x = round(40 + (idx / 49) * 440, 1)
            svg_y = round(220 - (y / max_kde) * 180, 1)
            svg_points.append(f"{svg_x},{svg_y}")

    density_path = "M " + " L ".join(svg_points) if svg_points else ""

    if abs(skewness) <= 0.5:
        shape_type = "Bell-Shaped (Symmetrical)"
        shape_color = "#28a745"
    elif skewness > 0.5:
        shape_type = "Positively Skewed (Right-Tailed)"
        shape_color = "#fd7e14"
    else:
        shape_type = "Negatively Skewed (Left-Tailed)"
        shape_color = "#e83e8c"

    stats_summary = {
        'column': selected_col,
        'count': len(series),
        'mean': round(mean_val, 4),
        'std': round(std_val, 4),
        'm1': round(m1, 4),
        'm2': round(m2, 4),
        'm3': round(m3, 4),
        'm4': round(m4, 4),
        'skewness': round(skewness, 4),
        'beta_1': round(beta_1, 4),
        'excess_kurtosis': round(excess_kurtosis, 4),
        'beta_2': round(beta_2, 4),
        'shape_type': shape_type,
        'shape_color': shape_color,
        'density_path': density_path
    }

    user_model_dir = get_user_model_dir()
    return render_template(
        'distribution.html',
        numeric_cols=numeric_cols,
        selected_col=selected_col,
        stats=stats_summary,
        histogram=histogram_data,
        dataset_exists=True,
        model_trained=os.path.exists(os.path.join(user_model_dir, 'model.pkl'))
    )

@app.route('/train', methods=['GET', 'POST'])
@login_required
def train():
    active_dataset = session.get('active_dataset')
    user_upload_dir = get_user_upload_dir()
    user_model_dir = get_user_model_dir()

    if not active_dataset or not os.path.exists(os.path.join(user_upload_dir, active_dataset)):
        flash('Please upload a dataset before training.')
        return redirect(url_for('index'))

    cleaned_filename = f"cleaned_{active_dataset}"
    cleaned_path = os.path.join(user_upload_dir, cleaned_filename)
    cleaned_exists = os.path.exists(cleaned_path)

    if request.method == 'POST':
        dataset_choice = request.form.get('dataset_choice', 'original')
        target_col = request.form.get('target')
        model_name = request.form.get('model')
        try:
            test_size = float(request.form.get('test_size', 0.2))
        except ValueError:
            test_size = 0.2

        selected_file = cleaned_path if (dataset_choice == 'cleaned' and cleaned_exists) else os.path.join(user_upload_dir, active_dataset)
        df = pd.read_csv(selected_file)

        if target_col not in df.columns:
            flash('Invalid target column selected.')
            return redirect(url_for('train'))

        # Separate Raw Features and Target
        raw_X = df.drop(columns=[target_col])
        y = df[target_col]

        # Identify Column Types
        numeric_features = raw_X.select_dtypes(include=[np.number]).columns.tolist()
        categorical_features = raw_X.select_dtypes(exclude=[np.number]).columns.tolist()

        feature_examples = {}
        for col in raw_X.columns:
            if col in numeric_features:
                feature_examples[col] = {
                    'type': 'number',
                    'default': round(float(raw_X[col].median()), 2) if not raw_X[col].dropna().empty else 0
                }
            else:
                unique_vals = [str(v) for v in raw_X[col].dropna().unique().tolist()]
                feature_examples[col] = {
                    'type': 'select',
                    'values': unique_vals,
                    'default': unique_vals[0] if unique_vals else ''
                }

        # 1. SPLIT FIRST to prevent Data Leakage
        X_train, X_test, y_train, y_test = train_test_split(raw_X, y, test_size=test_size, random_state=42)

        # 2. Build Preprocessing Pipelines
        num_transformer = Pipeline(steps=[
            ('imputer', SimpleImputer(strategy='median'))
        ])

        cat_transformer = Pipeline(steps=[
            ('imputer', SimpleImputer(strategy='most_frequent')),
            ('onehot', OneHotEncoder(handle_unknown='ignore', sparse_output=False))
        ])

        preprocessor = ColumnTransformer(
            transformers=[
                ('num', num_transformer, numeric_features),
                ('cat', cat_transformer, categorical_features)
            ]
        )

        # Determine Model Estimator
        is_classification = not pd.api.types.is_numeric_dtype(y) or y.nunique() <= 10 or model_name in ['Logistic Regression']

        if model_name == 'Logistic Regression':
            estimator = LogisticRegression(max_iter=1000)
            problem_type = 'classification'
        elif model_name == 'Linear Regression':
            estimator = LinearRegression()
            problem_type = 'regression'
        elif model_name == 'Gradient Boosting':
            estimator = GradientBoostingClassifier(random_state=42) if is_classification else GradientBoostingRegressor(random_state=42)
            problem_type = 'classification' if is_classification else 'regression'
        else:
            estimator = RandomForestClassifier(random_state=42) if is_classification else RandomForestRegressor(random_state=42)
            problem_type = 'classification' if is_classification else 'regression'

        # 3. Combine Preprocessor & Estimator into a Single Pipeline
        full_pipeline = Pipeline(steps=[
            ('preprocessor', preprocessor),
            ('model', estimator)
        ])

        # Fit full pipeline ONLY on train split
        full_pipeline.fit(X_train, y_train)
        preds = full_pipeline.predict(X_test)

        # Calculate Performance Metrics
        metrics = {}
        if problem_type == 'classification':
            metrics['Accuracy'] = f"{accuracy_score(y_test, preds) * 100:.2f}%"
            metrics['Precision'] = f"{precision_score(y_test, preds, average='weighted', zero_division=0):.4f}"
            metrics['Recall'] = f"{recall_score(y_test, preds, average='weighted', zero_division=0):.4f}"
            metrics['F1 Score'] = f"{f1_score(y_test, preds, average='weighted', zero_division=0):.4f}"
            primary_metric_val = round(float(accuracy_score(y_test, preds)), 4)
        else:
            mae = mean_absolute_error(y_test, preds)
            mse = mean_squared_error(y_test, preds)
            rmse = np.sqrt(mse)
            r2 = r2_score(y_test, preds)
            
            metrics['MAE'] = f"{mae:.4f}"
            metrics['MSE'] = f"{mse:.4f}"
            metrics['RMSE'] = f"{rmse:.4f}"
            metrics['R²'] = f"{r2:.4f}"
            primary_metric_val = round(float(mae), 4)

        metadata = {
            'model_name': model_name,
            'problem_type': problem_type,
            'target': target_col,
            'metrics': metrics,
            'rows': len(raw_X),
            'train_rows': len(X_train),
            'test_rows': len(X_test),
            'features': list(raw_X.columns),
            'numeric_features': numeric_features,
            'categorical_features': categorical_features,
            'feature_examples': feature_examples
        }

        # Save Full Pipeline Object Directly
        active_model_path = os.path.join(user_model_dir, 'model.pkl')
        joblib.dump(full_pipeline, active_model_path)
        with open(os.path.join(user_model_dir, 'metadata.json'), 'w', encoding='utf-8') as f:
            json.dump(metadata, f, indent=4)

        # Log entry in Database
        timestamp_str = datetime.now().strftime('%Y%m%d_%H%M%S')
        hist_model_path = os.path.join(user_model_dir, f'model_{timestamp_str}.pkl')
        joblib.dump(full_pipeline, hist_model_path)

        db = get_db()
        db.execute('''
            INSERT INTO history (
                user_id, filename, model_type, target_column, 
                metric_name, metric_value, model_file_path, dataset_file_path, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
        ''', (
            current_user.id,
            active_dataset,
            f"{model_name} ({problem_type})",
            target_col,
            json.dumps(metrics),
            primary_metric_val,
            hist_model_path,
            selected_file,
            datetime.now().strftime('%Y-%m-%d %H:%M:%S')
        ))
        db.commit()

        flash('Model trained securely with dynamic sklearn processing pipeline!')
        return render_template(
            'results.html', 
            metadata=metadata,
            dataset_exists=True,
            model_trained=True
        )

    # GET Request Handler
    file_path = os.path.join(user_upload_dir, active_dataset)
    df = pd.read_csv(file_path)

    return render_template(
        'train.html', 
        rows=df.shape[0],
        columns=list(df.columns), 
        cleaned_exists=cleaned_exists,
        dataset_exists=True,
        model_trained=os.path.exists(os.path.join(user_model_dir, 'model.pkl'))
    )

@app.route('/results')
@login_required
def results():
    user_model_dir = get_user_model_dir()
    metadata_path = os.path.join(user_model_dir, 'metadata.json')

    if not os.path.exists(metadata_path):
        flash('No training results found. Please train a model first.')
        return redirect(url_for('train'))

    with open(metadata_path, 'r', encoding='utf-8') as f:
        metadata = json.load(f)

    return render_template(
        'results.html', 
        metadata=metadata,
        dataset_exists=('active_dataset' in session),
        model_trained=True
    )

@app.route('/predict', methods=['GET', 'POST'])
@login_required
def predict():
    user_model_dir = get_user_model_dir()
    model_path = os.path.join(user_model_dir, 'model.pkl')
    metadata_path = os.path.join(user_model_dir, 'metadata.json')

    if not os.path.exists(model_path) or not os.path.exists(metadata_path):
        flash("Train a model first.")
        return redirect(url_for("index"))

    with open(metadata_path, "r", encoding="utf-8") as f:
        metadata = json.load(f)

    if request.method == "GET":
        return render_template(
            "predict.html", 
            metadata=metadata, 
            prediction=None,
            dataset_exists=('active_dataset' in session),
            model_trained=True
        )

    values = {}
    for feature in metadata["features"]:
        raw = request.form.get(feature, "")
        if feature in metadata["numeric_features"]:
            try:
                values[feature] = float(raw)
            except ValueError:
                flash(f"'{feature}' must be a number.")
                return redirect(url_for("predict"))
        else:
            values[feature] = raw

    try:
        pipeline = joblib.load(model_path)
        input_df = pd.DataFrame([values])

        # Pipeline handles imputer, one-hot encoding, and feature alignment directly
        prediction = pipeline.predict(input_df)[0]

        if isinstance(prediction, (np.integer, np.floating)):
            prediction = round(float(prediction), 4)

        return render_template(
            "predict.html",
            metadata=metadata,
            prediction=prediction,
            dataset_exists=('active_dataset' in session),
            model_trained=True
        )
    except Exception as e:
        flash(f"Prediction failed: {e}")
        return redirect(url_for("predict"))


@app.route('/history')
@login_required
def history():
    db = get_db()
    rows = db.execute(
        'SELECT * FROM history WHERE user_id = ? ORDER BY id DESC', 
        (current_user.id,)
    ).fetchall()

    records = []
    for r in rows:
        raw_metrics = r['metric_name']
        try:
            parsed_metrics = json.loads(raw_metrics)
        except (json.JSONDecodeError, TypeError):
            parsed_metrics = {raw_metrics: r['metric_value']}

        records.append({
            'id': r['id'],
            'trained_at': r['created_at'],
            'model_name': r['model_type'],
            'target': r['target_column'],
            'problem_type': 'classification' if 'classification' in str(r['model_type']).lower() else 'regression',
            'metrics': parsed_metrics,
            'filename': r['filename'],
            'has_dataset': bool(r['dataset_file_path'] and os.path.exists(r['dataset_file_path']))
        })

    user_upload_dir = get_user_upload_dir()
    dataset_exists = 'active_dataset' in session and os.path.exists(
        os.path.join(user_upload_dir, session.get('active_dataset', ''))
    )
    model_trained = os.path.exists(os.path.join(get_user_model_dir(), 'model.pkl'))

    return render_template(
        'history.html', 
        records=records,
        dataset_exists=dataset_exists,
        model_trained=model_trained
    )


@app.route('/history/download/<int:history_id>')
@login_required
def history_download(history_id):
    db = get_db()
    record = db.execute(
        'SELECT * FROM history WHERE id = ? AND user_id = ?', 
        (history_id, current_user.id)
    ).fetchone()

    if not record or not record['dataset_file_path'] or not os.path.exists(record['dataset_file_path']):
        flash('Dataset file not found or deleted.')
        return redirect(url_for('history'))

    directory = os.path.dirname(record['dataset_file_path'])
    filename = os.path.basename(record['dataset_file_path'])
    return send_from_directory(directory, filename, as_attachment=True)


@app.route('/history/activate/<int:history_id>', methods=['POST'])
@login_required
def history_activate(history_id):
    db = get_db()
    record = db.execute(
        'SELECT * FROM history WHERE id = ? AND user_id = ?', 
        (history_id, current_user.id)
    ).fetchone()

    if not record:
        flash('History record not found.')
        return redirect(url_for('history'))

    session['active_dataset'] = record['filename']

    if record['model_file_path'] and os.path.exists(record['model_file_path']):
        active_model_path = os.path.join(get_user_model_dir(), 'model.pkl')
        joblib.dump(joblib.load(record['model_file_path']), active_model_path)

    flash(f"Activated model and dataset '{record['filename']}'.")
    return redirect(url_for('predict'))


@app.route('/history/delete/<int:history_id>', methods=['POST'])
@login_required
def history_delete_entry(history_id):
    db = get_db()
    db.execute('DELETE FROM history WHERE id = ? AND user_id = ?', (history_id, current_user.id))
    db.commit()
    flash('Log entry deleted.')
    return redirect(url_for('history'))

@app.route('/history/clear', methods=['POST'])
@login_required
def clear_history():
    db = get_db()
    db.execute('DELETE FROM history WHERE user_id = ?', (current_user.id,))
    db.commit()
    flash('All training history cleared.')
    return redirect(url_for('history'))
"""
set debugging to true with t in caps, i can't cause shift just stopped working with tab button too...
and i cant find a capital t to past there...
if set to true any changes done to any file or code will reflect the website, if set to False it wont and you have to manually stop and restart the server.
also the default port i set is 8000 but you can set any port
unless it is being used by anything else.
and yes to you future self this project is over with under a month and dont mess or add features.
This project was built and finially concluded on 21:30 28/08/2026 with the following features;
    1.takes a csv file for training an ml
    2.can analyze the data of the csv
    3.clean missing values + correlation + moments and skewness 
    4.user!!!! yeah User seperation using sql as a data base
    5.history!!!!! yeah!!! you can download the previous uploaded csv and use the model you trained again isnt that cool future self?
This project had the following versions:
    1. alpha- the proof of concept.
    2. beta- the ui upgrade.
    3. the offifical 1.0 with features 2,3 without moments and skewness.
    4. 1.1 the minor ui update, where the background is effected by the cursor.
    5. 1.5 the major backend upgrade where it has users and all upto date features mentioned above.
and the projects ends here finially i am free from flask and now i can go to fask api peace out captain i {@_@}

"""


debugging = False
if __name__ == '__main__':
    app.run(host='0.0.0.0', port=8000, debug=debugging)