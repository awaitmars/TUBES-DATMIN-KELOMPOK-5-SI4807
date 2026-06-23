import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder

# ==============================================================================
# CONFIG & SIMULASI DATA (Sesuai Spesifikasi E-Commerce Logistic Dataset.csv)
# ==============================================================================
st.set_page_config(
    page_title="E-Commerce Logistics Dashboard",
    page_icon="📦",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ==============================================================================
# KUSTOMISASI UI — LIGHT MODE MODERN, LEBIH "BREATHABLE" & KONSISTEN
# ==============================================================================
st.markdown("""
    <style>
        @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

        html, body, [data-testid="stAppViewContainer"], [data-testid="stHeader"] {
            background-color: #f4f6fb !important;
            color: #0f172a !important;
            font-family: 'Inter', 'Segoe UI', sans-serif;
        }

        [data-testid="stHeader"] { background-color: transparent !important; }

        /* Warna teks global HANYA untuk area konten utama, bukan sidebar.
           Pakai :not() supaya tidak menimpa override warna sidebar di bawah. */
        [data-testid="stAppViewContainer"] h1,
        [data-testid="stAppViewContainer"] h2,
        [data-testid="stAppViewContainer"] h3,
        [data-testid="stAppViewContainer"] h4,
        [data-testid="stAppViewContainer"] h5,
        [data-testid="stAppViewContainer"] h6,
        [data-testid="stAppViewContainer"] p,
        [data-testid="stAppViewContainer"] span,
        [data-testid="stAppViewContainer"] label {
            color: #0f172a;
        }

        h1 { font-weight: 800 !important; letter-spacing: -0.5px; }
        h2, h3 { font-weight: 700 !important; }

        /* Caption / subtitle di bawah judul */
        .app-subtitle {
            color: #64748b !important;
            font-size: 15px;
            margin-top: -8px;
            margin-bottom: 28px;
        }

        /* ===== SIDEBAR =====
           Ditulis paling akhir & pakai !important supaya selalu menang
           dibanding rule warna teks global di atas. */
        section[data-testid="stSidebar"] {
            background-color: #111827 !important;
            border-right: 1px solid #1f2937;
        }
        section[data-testid="stSidebar"] h1,
        section[data-testid="stSidebar"] h2,
        section[data-testid="stSidebar"] h3,
        section[data-testid="stSidebar"] h4,
        section[data-testid="stSidebar"] p,
        section[data-testid="stSidebar"] span,
        section[data-testid="stSidebar"] label,
        section[data-testid="stSidebar"] div,
        section[data-testid="stSidebar"] [data-testid="stMarkdownContainer"],
        section[data-testid="stSidebar"] [data-testid="stCaptionContainer"] {
            color: #e5e7eb !important;
        }
        section[data-testid="stSidebar"] hr {
            border-color: #1f2937 !important;
        }
        section[data-testid="stSidebar"] .stRadio label {
            padding: 6px 0;
        }
        /* Radio button bulatnya juga ikut terang biar kelihatan di bg gelap */
        section[data-testid="stSidebar"] [data-baseweb="radio"] svg {
            fill: #e5e7eb !important;
        }

        /* ===== METRIC / KPI CARDS ===== */
        div[data-testid="stMetric"] {
            background: #ffffff !important;
            border: 1px solid #e6e9f2 !important;
            padding: 22px 24px;
            border-radius: 14px;
            box-shadow: 0 1px 3px rgba(15, 23, 42, 0.04);
            transition: transform 0.15s ease, box-shadow 0.15s ease;
        }
        div[data-testid="stMetric"]:hover {
            transform: translateY(-3px);
            box-shadow: 0 10px 20px -8px rgba(37, 99, 235, 0.25);
        }
        div[data-testid="stMetricLabel"] {
            color: #64748b !important;
            font-size: 13.5px !important;
            font-weight: 600 !important;
            text-transform: uppercase;
            letter-spacing: 0.4px;
        }
        div[data-testid="stMetricValue"] {
            color: #1e3a8a !important;
            font-size: 30px !important;
            font-weight: 800 !important;
        }

        /* ===== CONTAINER CARD (st.container(border=True)) =====
           Streamlit merender container ini sebagai div dengan atribut
           data-testid="stVerticalBlockBorderWrapper" yang BENAR-BENAR
           membungkus widget di dalamnya (chart, dataframe, dll),
           berbeda dengan markdown div manual yang berdiri sendiri. */
        div[data-testid="stVerticalBlockBorderWrapper"] {
            background: #ffffff;
            border: 1px solid #e6e9f2 !important;
            border-radius: 16px;
            box-shadow: 0 1px 3px rgba(15, 23, 42, 0.04);
            margin-bottom: 18px;
        }
        div[data-testid="stVerticalBlockBorderWrapper"] > div {
            padding: 4px 6px;
        }

        /* ===== FORM (Simulator) ===== */
        [data-testid="stForm"] {
            background-color: #ffffff !important;
            border-radius: 18px;
            padding: 32px;
            border: 1px solid #e6e9f2 !important;
            box-shadow: 0 1px 3px rgba(15, 23, 42, 0.04);
        }

        /* ===== BUTTONS ===== */
        .stButton>button, .stFormSubmitButton>button {
            background-color: #2563eb !important;
            color: white !important;
            border-radius: 10px !important;
            padding: 11px 24px !important;
            font-weight: 600 !important;
            border: none !important;
            width: 100%;
            transition: background-color 0.2s ease, transform 0.15s ease;
        }
        .stButton>button:hover, .stFormSubmitButton>button:hover {
            background-color: #1d4ed8 !important;
            transform: translateY(-1px);
        }

        /* ===== RESULT CARD (Simulator output) ===== */
        .risk-card {
            border-radius: 16px;
            padding: 26px 28px;
            margin-top: 8px;
            margin-bottom: 18px;
            border: 1px solid;
        }
        .risk-card.high {
            background: #fef2f2;
            border-color: #fecaca;
        }
        .risk-card.low {
            background: #f0fdf4;
            border-color: #bbf7d0;
        }
        .risk-card h2 {
            margin-top: 0;
            font-size: 22px !important;
        }
        .risk-card.high h2 { color: #b91c1c !important; }
        .risk-card.low h2 { color: #15803d !important; }
        .risk-card p { color: #334155 !important; margin-bottom: 0; font-size: 15px; }

        /* Dataframe rounding */
        [data-testid="stDataFrame"] {
            border-radius: 12px;
            overflow: hidden;
            border: 1px solid #e6e9f2;
        }
    </style>
""", unsafe_allow_html=True)


@st.cache_data
def load_and_preprocess_data():
    try:
        df = pd.read_csv("E-Commerce Logistic Dataset.csv")
    except Exception:
        np.random.seed(42)
        n_samples = 1000
        df = pd.DataFrame({
            'ID': range(1, n_samples + 1),
            'Warehouse_block': np.random.choice(['A', 'B', 'C', 'D', 'F'], n_samples),
            'Mode_of_Shipment': np.random.choice(['Flight', 'Ship', 'Road'], n_samples),
            'Customer_care_calls': np.random.randint(2, 8, n_samples),
            'Customer_rating': np.random.randint(1, 6, n_samples),
            'Cost_of_the_Product': np.random.randint(90, 350, n_samples),
            'Prior_purchases': np.random.randint(2, 11, n_samples),
            'Product_importance': np.random.choice(['low', 'medium', 'high'], n_samples),
            'Gender': np.random.choice(['F', 'M'], n_samples),
            'Discount_offered': np.random.randint(1, 65, n_samples),
            'Weight_in_gms': np.random.randint(1000, 8000, n_samples),
            'Reached.on.Time_Y.N': np.random.choice([0, 1], n_samples, p=[0.4, 0.6])
        })
    return df


df = load_and_preprocess_data()

# ==============================================================================
# FITUR UNTUK MODEL SIMULATOR
# Catatan: Gender & Customer_rating DIKELUARKAN dari model simulasi karena:
# - Gender tidak relevan secara bisnis terhadap proses logistik/pengiriman
# - Customer_rating adalah hasil SETELAH paket diterima, bukan informasi yang
#   tersedia SEBELUM pengiriman dilakukan -> tidak boleh dipakai sbg fitur prediksi
# Kolom ini tetap ada di dataset/ringkasan operasional, hanya tidak dipakai di model.
# ==============================================================================
SIM_FEATURES = [
    'Warehouse_block',
    'Mode_of_Shipment',
    'Customer_care_calls',
    'Cost_of_the_Product',
    'Prior_purchases',
    'Product_importance',
    'Discount_offered',
    'Weight_in_gms'
]
CAT_COLS = ['Warehouse_block', 'Mode_of_Shipment', 'Product_importance']


@st.cache_resource
def train_logistics_model(data):
    X = data[SIM_FEATURES].copy()
    y = data['Reached.on.Time_Y.N']

    encoders = {}
    for col in CAT_COLS:
        le = LabelEncoder()
        X[col] = le.fit_transform(X[col])
        encoders[col] = le

    model = RandomForestClassifier(n_estimators=100, random_state=42, max_depth=10)
    model.fit(X, y)
    return model, encoders


model, encoders = train_logistics_model(df)

# ==============================================================================
# SIDEBAR NAVIGATION
# ==============================================================================
st.sidebar.image("https://cdn-icons-png.flaticon.com/512/2312/2312644.png", width=64)
st.sidebar.title("Logistics Control")
st.sidebar.caption("E-Commerce Shipment Analytics")
st.sidebar.markdown("---")
menu = st.sidebar.radio(
    "Navigasi Menu:",
    ["📊 Ringkasan Operasional", "🔮 Simulator Risiko"],
    index=0
)
st.sidebar.markdown("---")
st.sidebar.caption("Model: Random Forest Classifier")

# ==============================================================================
# MENU 1: RINGKASAN OPERASIONAL
# ==============================================================================
if menu == "📊 Ringkasan Operasional":
    st.title("Ringkasan Operasional & Gudang")
    st.markdown(
        "<p class='app-subtitle'>Monitor performa pengiriman barang dan utilisasi blok gudang secara real-time.</p>",
        unsafe_allow_html=True
    )

    total_shipment = len(df)
    delay_rate = (df['Reached.on.Time_Y.N'].sum() / total_shipment) * 100
    avg_cost = df['Cost_of_the_Product'].mean()
    avg_weight = df['Weight_in_gms'].mean()

    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.metric(label="Total Paket Diproses", value=f"{total_shipment:,} Pcs")
    with col2:
        st.metric(label="Rasio Keterlambatan", value=f"{delay_rate:.1f}%", delta="Butuh Evaluasi", delta_color="inverse")
    with col3:
        st.metric(label="Rata-rata Nilai Barang", value=f"${avg_cost:.2f}")
    with col4:
        st.metric(label="Rata-rata Berat Paket", value=f"{avg_weight:,.0f} g")

    st.markdown("<br>", unsafe_allow_html=True)

    col_chart1, col_chart2 = st.columns(2)

    with col_chart1:
        with st.container(border=True):
            st.markdown("#### 🏢 Status Pengiriman per Blok Gudang")
            fig, ax = plt.subplots(figsize=(6, 3.8))
            fig.patch.set_alpha(0.0)
            ax.set_facecolor('none')
            sns.countplot(data=df, x='Warehouse_block', hue='Reached.on.Time_Y.N', palette=['#10b981', '#ef4444'], ax=ax)
            ax.spines['top'].set_visible(False)
            ax.spines['right'].set_visible(False)
            ax.spines['left'].set_color('#cbd5e1')
            ax.spines['bottom'].set_color('#cbd5e1')
            ax.tick_params(colors='#475569')
            ax.set_xlabel("Blok Gudang", fontsize=10, fontweight='bold', color='#334155')
            ax.set_ylabel("Jumlah Paket", fontsize=10, fontweight='bold', color='#334155')
            legend = ax.legend(["Tepat Waktu", "Terlambat"], frameon=False)
            for text in legend.get_texts():
                text.set_color('#334155')
            st.pyplot(fig, transparent=True)

    with col_chart2:
        with st.container(border=True):
            st.markdown("#### 🚢 Volume Berdasarkan Mode Transportasi")
            shipment_counts = df['Mode_of_Shipment'].value_counts()
            st.bar_chart(shipment_counts, color="#2563eb")

    with st.container(border=True):
        st.markdown("#### 🔍 Data Eksplorasi Logistik")
        selected_block = st.multiselect(
            "Saring Berdasarkan Blok Gudang:",
            options=df['Warehouse_block'].unique(),
            default=df['Warehouse_block'].unique()
        )
        filtered_df = df[df['Warehouse_block'].isin(selected_block)]
        st.dataframe(filtered_df, use_container_width=True, height=320)

# ==============================================================================
# MENU 2: SIMULATOR RISIKO PENGIRIMAN
# ==============================================================================
elif menu == "🔮 Simulator Risiko":
    st.title("Kalkulator Prediksi Risiko Pengiriman")
    st.markdown(
        "<p class='app-subtitle'>Masukkan spesifikasi paket di bawah ini untuk menguji probabilitas "
        "keterlambatan sebelum barang dikirim. Hanya faktor yang relevan secara logistik yang dipakai "
        "sebagai dasar prediksi.</p>",
        unsafe_allow_html=True
    )

    with st.form("input_form"):
        st.markdown("#### 📋 Formulir Detail Paket")
        col_in1, col_in2 = st.columns(2)

        with col_in1:
            warehouse_block = st.selectbox("Blok Gudang Asal:", ['A', 'B', 'C', 'D', 'F'])
            mode_of_shipment = st.selectbox("Mode Pengiriman:", ['Flight', 'Ship', 'Road'])
            product_importance = st.selectbox("Tingkat Kepentingan Produk:", ['low', 'medium', 'high'])
            customer_care_calls = st.number_input("Jumlah Panggilan ke Customer Service:", min_value=1, max_value=10, value=3)

        with col_in2:
            prior_purchases = st.number_input("Jumlah Pembelian Sebelumnya:", min_value=0, max_value=20, value=3)
            cost_of_the_product = st.number_input("Harga Produk ($):", min_value=10, max_value=500, value=200)
            discount_offered = st.number_input("Diskon Diberikan (%):", min_value=0, max_value=100, value=10)
            weight_in_gms = st.number_input("Berat Produk (Gram):", min_value=100, max_value=15000, value=3500)

        st.markdown("<br>", unsafe_allow_html=True)
        submit_btn = st.form_submit_button("Analisis Risiko Sekarang")

    if submit_btn:
        input_data = pd.DataFrame([{
            'Warehouse_block': warehouse_block,
            'Mode_of_Shipment': mode_of_shipment,
            'Customer_care_calls': customer_care_calls,
            'Cost_of_the_Product': cost_of_the_product,
            'Prior_purchases': prior_purchases,
            'Product_importance': product_importance,
            'Discount_offered': discount_offered,
            'Weight_in_gms': weight_in_gms
        }])[SIM_FEATURES]

        for col in CAT_COLS:
            input_data[col] = encoders[col].transform(input_data[col])

        prediction = model.predict(input_data)[0]
        prediction_proba = model.predict_proba(input_data)[0][1] * 100

        st.markdown("<br>", unsafe_allow_html=True)
        st.markdown("#### 💡 Hasil Analisis Risiko Eksperimental")

        if prediction == 1:
            st.markdown(f"""
                <div class="risk-card high">
                    <h2>🚨 Risiko Tinggi — Pengiriman Diprediksi Terlambat</h2>
                    <p>Probabilitas keterlambatan: <strong>{prediction_proba:.1f}%</strong></p>
                </div>
            """, unsafe_allow_html=True)
            st.warning("⚠️ **Rekomendasi Tindakan:** Segera hubungi kurir prioritas atau jadwalkan ulang manifes pengiriman untuk blok gudang ini.")
        else:
            st.markdown(f"""
                <div class="risk-card low">
                    <h2>✅ Aman — Pengiriman Diprediksi Tepat Waktu</h2>
                    <p>Probabilitas keterlambatan: <strong>{prediction_proba:.1f}%</strong></p>
                </div>
            """, unsafe_allow_html=True)
            st.info("👌 **Rekomendasi Tindakan:** Bagus, paket aman diproses menggunakan alur logistik standar harian.")
