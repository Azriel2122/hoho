import streamlit as st
import pandas as pd
import joblib
import numpy as np

# Load model
data = joblib.load("salary_model_v2.sav")
model = data["model"]
encoders = data["encoders"]
feature_names = data["feature_names"]

st.title("💼 Prediksi Gaji (Decision Tree)")
st.markdown("Estimasi gaji berdasarkan spesifikasi pekerjaan.")

col1, col2 = st.columns(2)

with col1:
    # Menggunakan Label Encoder yang disimpan untuk opsi dropdown
    job_title = st.selectbox("Job Title", encoders['job_title'].classes_)
    company = st.selectbox("Company", encoders['company'].classes_)
    location = st.selectbox("Location", encoders['location'].classes_)

with col2:
    # Untuk One-Hot, kita manual input list opsinya (atau bisa ambil dari data asli jika ada)
    # Disini saya hardcode opsi umum, atau Anda bisa load unique values dari csv jika mau
    job_type = st.selectbox("Job Type", ['Full-time', 'Part-time', 'Contract', 'Remote', 'Internship'])
    category = st.selectbox("Category", ['Technology', 'Finance', 'Marketing', 'Data', 'Engineering'])
    experience = st.slider("Experience (Years)", 0, 15, 2)

if st.button("Prediksi Gaji"):
    # 1. Siapkan data mentah dalam DataFrame
    input_data = pd.DataFrame({
        'job_title': [job_title],
        'company': [company],
        'location': [location],
        'experience_required': [experience],
        'job_type': [job_type],
        'category': [category]
    })

    # 2. Terapkan Label Encoding (sama seperti training)
    for col in ['job_title', 'company', 'location']:
        input_data[col] = encoders[col].transform(input_data[col])

    # 3. Terapkan One-Hot Encoding
    input_data = pd.get_dummies(input_data, columns=['job_type', 'category'], drop_first=True)

    # 4. PENYELARASAN KOLOM (Kunci agar tidak error)
    # Kita paksa kolom input sama persis dengan kolom training.
    # Kolom yang hilang (misal job_type_Part-time saat user pilih Remote) akan diisi 0.
    input_data = input_data.reindex(columns=feature_names, fill_value=0)

    # 5. Prediksi
    prediction = model.predict(input_data)[0]
    
    st.subheader(f"Estimasi Gaji: ${prediction:,.2f}")