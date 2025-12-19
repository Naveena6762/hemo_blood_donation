import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import requests
import seaborn as sns
from transformers import pipeline
from PIL import Image
import pytesseract

# ================== CONFIG ==================
pytesseract.pytesseract.tesseract_cmd = r"C:\Program Files\Tesseract-OCR\tesseract.exe"
st.set_page_config(page_title="💉 Hemo", page_icon="💉", layout="wide")

st.title("💉 Hemo")
st.subheader("Your AI Blood Health Expert")

# ================== AI QUESTION ANSWERING ==================
@st.cache_resource
def load_local_qa_model():
    return pipeline("text2text-generation", model="google/flan-t5-small", device=-1)

qa_model = load_local_qa_model()

st.markdown("### 🤖 Ask Hemo")
user_question = st.text_input("Type your blood-related or health question:")

if st.button("Ask Hemo") and user_question:
    prompt = f"Answer the following health-related question clearly and concisely:\n\n{user_question}"
    answer = qa_model(prompt, max_length=200, temperature=0.7)[0]['generated_text']
    st.subheader("🩸 Response:")
    st.write(answer)

st.markdown("""
> ⚠️ **Disclaimer:**  
> The responses provided by Hemo are for educational purposes only and are **not a substitute for medical advice**.  
> Always consult a healthcare professional for personal medical concerns.
""")

# ================== BLOOD DONOR FINDER ==================
st.sidebar.header("🩸 Find a Blood Donor")

donor_file_url = "https://drive.google.com/uc?export=download&id=1dHAnD4bIpIu6maRLFhA0OEw3zN2237dh"

@st.cache_data
def load_donor_data():
    try:
        df = pd.read_excel(donor_file_url)
        df.columns = df.columns.str.strip()
        return df
    except Exception as e:
        st.error(f"⚠️ Error loading donor data: {e}")
        return pd.DataFrame()

donor_data = load_donor_data()

def filter_donors(blood_group, location):
    if donor_data.empty:
        return pd.DataFrame()
    df = donor_data.copy()
    df['Blood Group'] = df['Blood Group'].astype(str).str.upper()
    df['Hometown'] = df['Hometown'].astype(str)
    return df[
        (df['Blood Group'] == blood_group.upper()) &
        (df['Hometown'].str.contains(location, case=False, na=False))
    ]

blood_group = st.sidebar.selectbox(
    "Select Blood Group:",
    ["A+", "A-", "B+", "B-", "AB+", "AB-", "O+", "O-"]
)
location_donor = st.sidebar.text_input("Enter your current location:", key="donor_loc")

if st.sidebar.button("Search Donors"):
    if blood_group and location_donor:
        st.subheader("🔍 Searching Donors...")
        st.write(f"Blood Group: **{blood_group}** | Location: **{location_donor}**")

        if donor_data.empty:
            st.error("❌ Could not load donor data. Check the Google Drive file link or format.")
        else:
            st.write("📋 Donor Data Columns:", list(donor_data.columns))
            st.write("📊 Sample Data:")
            st.dataframe(donor_data.head())

            filtered_donors = filter_donors(blood_group, location_donor)

            if not filtered_donors.empty:
                st.success(f"✅ Found {len(filtered_donors)} matching donor(s).")
                st.table(filtered_donors[['Name', 'Contact No.', 'Hometown']])
            else:
                st.warning("❌ No donors found for that blood group and location.")
    else:
        st.info("Please enter both a blood group and location.")

# ================== NEARBY CLINICS ==================
api_key = "YOUR_GOOGLE_API_KEY"  # Replace with your Google API key
places_url = "https://maps.googleapis.com/maps/api/place/nearbysearch/json"
geocode_url = "https://maps.googleapis.com/maps/api/geocode/json"

@st.cache_data
def geocode_location(location, api_key):
    params = {"address": location, "key": api_key}
    response = requests.get(geocode_url, params=params)
    return response.json()

@st.cache_data
def get_nearby_clinics(lat, lng, api_key):
    params = {
        "location": f"{lat},{lng}",
        "radius": 5000,
        "type": "hospital",
        "key": api_key
    }
    response = requests.get(places_url, params=params)
    return response.json()

location_clinic = st.sidebar.text_input("Enter your current location for clinics:", key="location")

if location_clinic and api_key != "YOUR_GOOGLE_API_KEY":
    geocode_data = geocode_location(location_clinic, api_key)
    if 'results' in geocode_data and len(geocode_data['results']) > 0:
        lat = geocode_data['results'][0]['geometry']['location']['lat']
        lng = geocode_data['results'][0]['geometry']['location']['lng']
        places_data = get_nearby_clinics(lat, lng, api_key)

        clinics = pd.DataFrame([{
            'lat': result['geometry']['location']['lat'],
            'lon': result['geometry']['location']['lng'],
        } for result in places_data.get('results', [])])

        st.subheader("🏥 Blood Donation Centers Near You")
        st.map(clinics)

# ================== MEDICAL REPORT IMAGE Q&A ==================
uploaded_image = st.sidebar.file_uploader("📄 Upload Medical Report Image", type=["png", "jpg", "jpeg"])

@st.cache_resource
def load_pipeline():
    return pipeline("document-question-answering", model="impira/layoutlm-document-qa")

if uploaded_image is not None:
    pipe = load_pipeline()
    with st.form('image_form'):
        query_text = st.text_input('Enter your question about the uploaded image:', '', key="img_qna")
        submitted = st.form_submit_button('Ask about Image')
        if submitted:
            img = Image.open(uploaded_image)
            answer = pipe(question=query_text, image=img)
            best_answer = answer[0]['answer']
            st.subheader("📑 Answer from Report:")
            st.write(best_answer)

# ================== CSV DATA ANALYSIS ==================
uploaded_file = st.sidebar.file_uploader("📊 Upload Dataset", type="csv")

if uploaded_file is not None:
    df = pd.read_csv(uploaded_file)
    sns.set_style('darkgrid')
    sns.set_palette('icefire')

    plt.rcParams['text.color'] = 'red'
    plt.rcParams['axes.labelcolor'] = 'red'
    plt.rcParams['xtick.color'] = 'red'
    plt.rcParams['ytick.color'] = 'red'

    if 'Class' in df.columns:
        df['Class'] = df['Class'].astype('category')
        class_dict = {'donated': 2, 'not donated': 1}
        df['Class'] = df['Class'].cat.rename_categories(class_dict)
        class_counts = df['Class'].value_counts()

        not_donated_percentage = round((class_counts[1] / class_counts.sum()) * 100, 2)
        not_donated_fraction = not_donated_percentage / 100

        st.subheader("📈 Blood Donation Patterns")
        st.progress(not_donated_fraction)
        st.write(f"Percentage of not donated: {not_donated_percentage}%")
        st.write("1 = not donated , 2 = donated")

        max_sample_size = 500
        df_sampled = df.sample(n=max_sample_size, random_state=42) if len(df) > max_sample_size else df
        pairplot = sns.pairplot(df_sampled, hue='Class')
        plt.rcParams.update(plt.rcParamsDefault)
        st.pyplot(pairplot.fig)
