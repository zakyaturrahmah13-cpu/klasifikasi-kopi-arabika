import json
import numpy as np
import streamlit as st
import tensorflow as tf
from PIL import Image, ImageOps
 
st.set_page_config(page_title="Klasifikasi Kopi Arabika", page_icon="☕")
 
@st.cache_resource
def muat_model():
    return tf.keras.models.load_model("model_kopi_arabika.keras")
 
model = muat_model()
with open("class_names.json") as f:
    class_names = json.load(f)
 
st.title("Klasifikasi Biji Kopi Arabika")
st.write("Identifikasi biji kopi Arabika normal dan cacat menggunakan CNN.")
 
berkas = st.file_uploader("Upload gambar biji kopi", type=["jpg", "jpeg", "png"])
if berkas is not None:
    image = ImageOps.exif_transpose(Image.open(berkas)).convert("RGB")
    st.image(image, caption="Gambar yang diunggah")
    # resize sama seperti saat training
    arr = tf.image.resize(np.array(image), (224, 224)).numpy()
    p = model.predict(arr[None, ...])[0]
    i = int(np.argmax(p))
    st.subheader("Hasil Klasifikasi")
    st.success(f"{class_names[i]} ({p[i]*100:.2f}%)")
    for nama, nilai in zip(class_names, p):
        st.write(f"{nama}: {nilai*100:.2f}%")
 
