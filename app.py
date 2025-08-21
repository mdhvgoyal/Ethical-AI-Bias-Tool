import streamlit as st
from PIL import Image

# Title of the web app
st.title("AI Bias detection & Mitigation Tool")

# Add a file uploader widget
uploaded_file = st.file_uploader("Choose an image to analyze...", type=["jpg", "jpeg", "png"])

# Check for the file if it has been uplaoded
if uploaded_file is not None:
    # if a file is uploaded, display the image 
    image = Image.open(uploaded_file)
    st.image(Image, caption="Upload Image.", use_column_width=True)
    