import streamlit as st
import requests
from PIL import Image
import os

st.set_page_config(
    page_title="PlantCare AI",
    layout="wide"
)

API_URL = os.getenv("API_URL", "http://127.0.0.1:8000")

st.markdown("""
    <style>
    .stApp {
        background-color: #14131c; 
    }

    [data-testid="stSidebar"] {
        background-color: #042116;
    }

    [data-testid="stSidebar"] * {
        color: #cdd3cd !important;
    }

    h1, h2, h3 {
        color: #bec4be !important;
    }

    div.stButton > button {
        background-color: #2E7D32;
        color: white;
        border-radius: 8px;
        border: none;
        padding: 0.5rem 1rem;
        font-weight: bold;
    }
    div.stButton > button:hover {
        background-color: #1B5E20; /* Darker Green on Hover */
        color: white;
        border: 1px solid #A5D6A7;
    }

    .stSuccess, .stInfo {
        background-color: #E8F5E9;
        border-color: #66BB6A;
    }
    
    div[role="radiogroup"] > label > div:first-child {
        background-color: #81C784 !important;
    }
    div[role="radiogroup"] > label > div:first-child > div {
        background-color: #81C784 !important;
    }
    </style>
""", unsafe_allow_html=True)

st.sidebar.title("Plant Care AI")
st.sidebar.markdown("Plant care app which can recognize plants and give you tips and tricks on gardening :)")
page = st.sidebar.radio("Navigate", ["Plant Analyzer"])


if page == "Plant Analyzer":
    st.title("Identify & Care Plan")
    st.markdown("Upload a photo of your plant to identify it and get a custom care guide.")

    uploaded_file = st.file_uploader("Choose a plant image...", type=["jpg", "jpeg", "png"])

    if uploaded_file is not None:
        image = Image.open(uploaded_file)
        st.image(image, caption="Uploaded Image", width=400)

        if st.button("Analyze Plant", type="primary"):
            with st.spinner("Analyzing image..."):
                try:
                    uploaded_file.seek(0)
                    files = {"file": uploaded_file}

                    response = requests.post(f"{API_URL}/analyze", files=files)

                    if response.status_code == 200:
                        data = response.json()

                        st.success("Analysis Complete!")
                        st.divider()

                        st.header(f"Detected: {data.get('detected_plant')}")

                        col1, col2 = st.columns([1, 2])

                        with col1:
                            st.subheader("Quick Facts")
                            card = data.get("care_card", {})
                            if card:
                                st.write(f"**Family:** {card.get('plant_family', 'N/A')}")
                                st.write(f"**Latin Name:** *{card.get('latin_name', 'N/A')}*")
                                st.write(f"**Difficulty:** {card.get('care_difficulty', 'N/A')}")
                                st.write(f"**Light:** {card.get('lighting', 'N/A')}")
                                st.write(f"**Water:** {card.get('watering', 'N/A')}")
                                st.write(f"**Soil Type:** {card.get('soil_type', 'N/A')}")
                                st.write(f"**Humidity:** {card.get('humidity', 'N/A')}")
                                st.write(f"**Toxicity:** {card.get('is_toxic', 'N/A')}")
                                st.write(f"**Fun Fact:** {card.get('fun_fact', 'N/A')}")
                            else:
                                st.warning("No structured data available.")

                        with col2:
                            st.subheader("Expert Care Guide")
                            guide = data.get("care_guide")
                            if guide:
                                st.markdown(guide)
                            else:
                                st.warning("No guide generated.")

                    else:
                        st.error(f"Server Error: {response.text}")

                except requests.exceptions.ConnectionError:
                    st.error("Could not connect to the backend. Is 'main.py' running?")


    if "messages" not in st.session_state:
        st.session_state.messages = []

    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])

    if prompt := st.chat_input("Ask a question ('How do I take care of a Mango tree?')"):
        st.chat_message("user").markdown(prompt)
        st.session_state.messages.append({"role": "user", "content": prompt})

        with st.spinner("Thinking..."):
            try:
                response = requests.post(f"{API_URL}/ask", json={"question": prompt})

                if response.status_code == 200:
                    answer = response.json().get("answer", "I couldn't get an answer.")
                else:
                    answer = "Error communicating with the expert."
            except:
                answer = "Could not connect to the backend."

        with st.chat_message("assistant"):
            st.markdown(answer)

        st.session_state.messages.append({"role": "assistant", "content": answer})