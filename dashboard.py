import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import plotly.express as px
import seaborn as sns

# ========== Konfigurasi Halaman ==========
st.set_page_config(page_title="Dashboard Sentimen Pajak", layout="wide")

st.markdown("""
<div style='text-align: center; padding-top: 10px; padding-bottom: 10px;'>
    <h1>Dashboard Analisis Sentimen Pemutihan Pajak Kendaraan Bermotor <br> Menggunakan Algoritma K-Nearest Neighbor (KNN)</h1>
</div>
""", unsafe_allow_html=True)

# ========== Load Data ==========
@st.cache_data
def load_data():
    df = pd.read_csv("data/allData.csv",  on_bad_lines='skip')
    df.rename(columns={
        'createdAt': 'tanggal',
        'text': 'teks',
        'steming data': 'clean teks',
        'Sentiment': 'label',
        'Prediksi KNN': 'prediksi_knn'
    }, inplace=True)
    df['tanggal'] = pd.to_datetime(df['tanggal'], errors='coerce')
    df['bulan'] = df['tanggal'].dt.to_period('M').astype(str)
    return df

# Default load semua data
data = load_data()

# ========== Layout Tren Waktu & Filter ==========
col_1, col_2 = st.columns([3, 2])

with col_2:
    st.subheader("Filter Data")

    # Pilihan Dataset
    selected_dataset = st.radio("Pilih Dataset:", ["Semua Data", "Data Uji"], horizontal=True)

    if selected_dataset == "Data Uji":
        try:
            data = pd.read_csv("data/Prediksi.csv", on_bad_lines='skip')
            data.rename(columns={
                'createdAt': 'tanggal',
                'text': 'teks',
            
                'Sentiment': 'label',
                'Prediksi KNN': 'prediksi_knn'
            }, inplace=True)
            data['tanggal'] = pd.to_datetime(data['tanggal'], errors='coerce')
            data['bulan'] = data['tanggal'].dt.to_period('M').astype(str)
        except FileNotFoundError:
            st.warning("File Prediksi.csv tidak ditemukan. Menampilkan semua data.")
            data = load_data()  # fallback here
    else:
        data = load_data()

    if 'prediksi_knn' in data.columns:
        selected_sentimen = st.multiselect(
            "Pilih Sentimen:",
            options=data['prediksi_knn'].unique().tolist(),
            default=data['prediksi_knn'].unique().tolist()
        )
    else:
        st.error("Kolom 'prediksi_knn' tidak ditemukan dalam data.")
        selected_sentimen = []

    bulan_unik = sorted(data['bulan'].unique())
    selected_bulan = st.multiselect("Pilih Bulan:", options=bulan_unik, default=bulan_unik)
    filtered_data = data[
    (data['prediksi_knn'].isin(selected_sentimen)) &
    (data['bulan'].isin(selected_bulan))
]
with col_2:
    st.subheader("Jumlah Tweets")
    st.metric( value=len(filtered_data), label="Post")

with col_1:
    st.subheader("Jumlah Postingan per Bulan")
    df_tren = filtered_data.copy()
    tren_chart = df_tren.groupby('bulan').size().reset_index(name='jumlah')
    fig_tren = px.line(tren_chart, x='bulan', y='jumlah', markers=True)
    st.plotly_chart(fig_tren, use_container_width=True)

# ========== Distribusi, Confusion Matrix & Tabel Tweet ==========
col1, col2, col3 = st.columns([1.2, 1, 1.8])

with col1:
    st.subheader("Distribusi Sentimen")
    dist_chart = filtered_data['prediksi_knn'].value_counts().reset_index()
    dist_chart.columns = ['Sentimen', 'Jumlah']
    fig_dist = px.bar(dist_chart, x='Sentimen', y='Jumlah', color='Sentimen',  text='Jumlah')
    fig_dist.update_traces(textposition='outside')
    st.plotly_chart(fig_dist, use_container_width=True)

with col2:
    st.subheader("Confusion Matrix")
    conf_matrix = [
        [180, 32, 13],   # True Positif
        [15, 10, 5],     # True Netral
        [12, 5, 9]       # True Negatif
    ]
    labels = ['Positif', 'Netral', 'Negatif']
    fig_cm, ax = plt.subplots()
    sns.heatmap(conf_matrix, annot=True, fmt='d', cmap='Blues', xticklabels=labels, yticklabels=labels, ax=ax)
    ax.set_xlabel("Prediksi")
    ax.set_ylabel("Label Sebenarnya")
    st.pyplot(fig_cm)

with col3:
    st.subheader("Tweet")
    table_cols = ['tanggal', 'teks', 'prediksi_knn']
    available_cols = [col for col in table_cols if col in filtered_data.columns]
    st.dataframe(
        filtered_data[available_cols].sort_values(by='tanggal', ascending=False),
        use_container_width=True
    )

