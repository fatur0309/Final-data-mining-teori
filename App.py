import streamlit as st
import pandas as pd
import joblib
import numpy as np

# --- Konfigurasi Halaman ---
st.set_page_config(page_title="Prediksi Pelanggan", layout="centered")

st.title("🛍️ Aplikasi Prediksi Pelanggan")
st.write("Aplikasi ini menggunakan model **Random Forest** yang sudah dilatih untuk memprediksi tipe pengeluaran pelanggan.")

# --- 1. LOAD MODEL ---
# Fungsi untuk memuat model agar tidak di-load berulang kali (cache)
@st.cache_resource
def load_model():
    try:
        # Load file pkl yang berisi dictionary {'model': ..., 'encoder': ...}
        data = joblib.load('customer_spending_model.pkl')
        return data['model'], data['encoder']
    except FileNotFoundError:
        return None, None

model, le = load_model()

# Cek apakah model berhasil dimuat
if model is None:
    st.error("⚠️ File 'customer_spending_model.pkl' tidak ditemukan!")
    st.info("Pastikan Anda sudah meletakkan file `.pkl` hasil download dari Colab di folder yang sama dengan file `app.py` ini.")
    st.stop() # Hentikan aplikasi jika model tidak ada

# --- 2. INPUT DATA USER (SIDEBAR) ---
st.sidebar.header("📝 Input Data Pelanggan")

input_age = st.sidebar.slider("Umur (Tahun)", 18, 100, 30)
input_income = st.sidebar.number_input("Pendapatan Tahunan (USD)", min_value=1000, value=50000, step=500)
input_gender = st.sidebar.selectbox("Gender", ["Male", "Female"])

# --- 3. PROSES PREDIKSI ---
if st.button("🔍 Prediksi Sekarang"):
    
    # Preprocessing Input
    # Menggunakan encoder yang sama saat training agar konsisten
    try:
        gender_encoded = le.transform([input_gender])[0]
    except:
        # Fallback jika ada label yang tidak dikenali (jarang terjadi di sini)
        gender_encoded = 0 
    
    # Buat array input sesuai urutan fitur saat training: [Age, Annual_Income, Gender_Encoded]
    input_data = [[input_age, input_income, gender_encoded]]
    
    # Prediksi
    prediction = model.predict(input_data)[0]
    probabilities = model.predict_proba(input_data)[0]
    
    # Tampilkan Hasil
    st.markdown("---")
    st.subheader("Hasil Analisis:")
    
    col1, col2 = st.columns(2)
    
    with col1:
        if prediction == 1:
            st.success("### 💎 High Spender")
            st.write("Pelanggan ini berpotensi memiliki pengeluaran tinggi.")
        else:
            st.warning("### 🪙 Low Spender")
            st.write("Pelanggan ini cenderung hemat/pengeluaran rendah.")
            
    with col2:
        st.write("**Probabilitas Prediksi:**")
        st.progress(int(probabilities[prediction] * 100))
        st.write(f"Keyakinan Model: **{probabilities[prediction]*100:.1f}%**")

    # Saran Bisnis (Opsional, biar terlihat canggih)
    st.markdown("---")
    st.info("**Saran Strategi:**")
    if prediction == 1:
        st.write("✅ Tawarkan produk premium atau membership eksklusif.")
    else:
        st.write("✅ Tawarkan diskon, promo bundling, atau kupon belanja.")
