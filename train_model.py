import pandas as pd
import joblib
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeRegressor
from sklearn.preprocessing import LabelEncoder

# 1. Load Data
df = pd.read_csv('job_market.csv')

# 2. Data Preparation (Sesuai langkah Anda)
# Target Variable
df['avg_salary'] = (df['salary_min'] + df['salary_max']) / 2

# Missing Values
df['experience_required'] = df['experience_required'].fillna(df['experience_required'].median())
text_cols = ['job_type', 'category', 'job_title', 'company', 'location']
for col in text_cols:
    df[col] = df[col].fillna('Unknown')
    
# Bersihkan format teks
df['job_type'] = df['job_type'].replace('Full time', 'Full-time')

# --- ENCODING ---
encoders = {}
# A. Label Encoding (untuk job_title, company, location)
label_cols = ['job_title', 'company', 'location']
for col in label_cols:
    le = LabelEncoder()
    df[col] = le.fit_transform(df[col].astype(str))
    encoders[col] = le

# B. One-Hot Encoding (untuk job_type, category)
# Kita gunakan get_dummies
df_processed = pd.get_dummies(df, columns=['job_type', 'category'], drop_first=True)

# 3. Split Data
# Fitur adalah semua kolom kecuali salary asli
feature_cols = [col for col in df_processed.columns if col not in ['avg_salary', 'salary_min', 'salary_max', 'publication_date', 'skills']]
X = df_processed[feature_cols]
y = df_processed['avg_salary']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# 4. Model Training
# Depth limited to 5 as requested
model = DecisionTreeRegressor(max_depth=5, random_state=42)
model.fit(X_train, y_train)

# 5. Save Everything for Deployment
# Kita WAJIB menyimpan 'feature_names' agar One-Hot Encoding di App nanti urutannya benar
deployment_data = {
    "model": model,
    "encoders": encoders,      # Untuk Label Encoding
    "feature_names": feature_cols, # Daftar kolom final (PENTING)
    "one_hot_cols": ['job_type', 'category'] # Kolom mana yang harus di-dummies
}

joblib.dump(deployment_data, "salary_model_v2.sav")
print("Model berhasil disimpan sebagai 'salary_model_v2.sav'")