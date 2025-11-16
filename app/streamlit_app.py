import os, json, numpy as np, io
from pathlib import Path
import streamlit as st
from PIL import Image
import tensorflow as tf
import datetime

st.set_page_config(
    page_title="Movie Poster Genre Classifier",
    layout="wide"
)

REPO_ID = os.environ.get("HF_REPO", "vvirothi/movie-poster-genre-model-v2")
MODEL_FILENAME = os.environ.get("MODEL_FILENAME", "movie_poster_genre.h5")
CLASS_FILENAME = os.environ.get("CLASS_FILENAME", "class_names.json")

MODEL_DIR = Path("model_files"); MODEL_DIR.mkdir(exist_ok=True)
MODEL_PATH = MODEL_DIR / MODEL_FILENAME
CLASS_PATH = MODEL_DIR / CLASS_FILENAME

IMG_SIZE = 224
TOPK = 5

st.markdown(
    """
    <style>
    .genre-badge {
        display:inline-block;
        padding:6px 10px;
        margin:4px 6px 6px 0;
        border-radius:12px;
        background: linear-gradient(90deg, rgba(255,255,255,0.06), rgba(255,255,255,0.02));
        box-shadow: 0 1px 0 rgba(0,0,0,0.3) inset;
        font-weight:600;
    }
    .pred-row { margin-bottom: 8px; }
    .small-muted { color: #909090; font-size:0.9em; }
    .right { text-align:right; }
    </style>
    """,
    unsafe_allow_html=True,
)

with st.sidebar:
    st.title("🎬 Poster Genre Classifier")
    st.markdown("Upload a movie poster to get Top-5 predicted genres.")
    st.markdown("---")
    st.markdown("**Model**")
    st.write(REPO_ID)
    st.markdown("---")
    st.markdown("**About**")
    st.markdown("Made by Veerendra — Streamlit + Hugging Face demo.")

@st.cache_resource
def load_model_and_classes():
    try:
        from huggingface_hub import hf_hub_download
        model_local = hf_hub_download(repo_id=REPO_ID, filename=MODEL_FILENAME, repo_type="model")
        class_local = hf_hub_download(repo_id=REPO_ID, filename=CLASS_FILENAME, repo_type="model")
        # copy into model_files (safe)
        import shutil
        MODEL_DIR.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(model_local, str(MODEL_PATH))
        shutil.copyfile(class_local, str(CLASS_PATH))
    except Exception:
        if not CLASS_PATH.exists():
            root_class = Path("class_names.json")
            if root_class.exists():
                CLASS_PATH.write_bytes(root_class.read_bytes())
    with open(CLASS_PATH, "r") as f:
        class_names = json.load(f)
    model = tf.keras.models.load_model(str(MODEL_PATH))
    return model, class_names

def preprocess_image(pil_img: Image.Image):
    img = pil_img.convert("RGB").resize((IMG_SIZE, IMG_SIZE))
    arr = np.array(img).astype("float32") / 255.0
    return np.expand_dims(arr, 0)

@st.cache_data(show_spinner=False)
def predict_from_bytes(image_bytes: bytes):
    pil = Image.open(io.BytesIO(image_bytes))
    x = preprocess_image(pil)
    probs = model.predict(x)[0]
    idxs = probs.argsort()[::-1][:TOPK]
    preds = [(class_names[int(i)], float(probs[int(i)])) for i in idxs]
    return preds

try:
    model, class_names = load_model_and_classes()
except Exception as e:
    st.error(f"Failed to load model: {e}")
    st.stop()

left, right = st.columns([3,1])
with left:
    st.title("🎬 Movie Poster Genre Classifier")
    st.markdown("Upload a poster image (JPG/PNG). The model returns top-5 genre predictions.")
with right:
    try:
        ts = datetime.datetime.fromtimestamp(MODEL_PATH.stat().st_mtime)
        st.caption(f"Model file: {MODEL_PATH.name} (updated {ts.strftime('%Y-%m-%d')})")
    except Exception:
        st.caption("Model info not available")

st.markdown("---")

col1, col2 = st.columns([1,1])

with col1:
    uploaded = st.file_uploader("Upload Poster", type=["jpg","jpeg","png"], accept_multiple_files=False)
    if uploaded:
        if isinstance(uploaded, bytes):
            image_bytes = uploaded
            pil_img = Image.open(io.BytesIO(image_bytes))
        else:
            image_bytes = uploaded.read()
            pil_img = Image.open(io.BytesIO(image_bytes))
        st.image(pil_img, caption="Poster preview", use_container_width=True)

        with st.spinner("Predicting..."):
            preds = predict_from_bytes(image_bytes)

        results = {"predictions": preds}
        st.download_button("Download predictions (JSON)", data=json.dumps(results, indent=2), file_name="predictions.json", mime="application/json")

with col2:
    st.markdown("## Top Predictions")
    if not uploaded:
        st.info("Upload a poster to see predictions.")
    else:
        for (g, s) in preds:
            pct = float(s)
            c1, c2 = st.columns([2,6])
            with c1:
                st.markdown(f"<div class='genre-badge'>{g}</div>", unsafe_allow_html=True)
            with c2:
                st.progress(pct, text=None)
                st.caption(f"{pct:.3f} confidence", unsafe_allow_html=True)
        st.markdown("**Interpretation tips**")
        st.markdown("- Posters with faces often indicate drama/romance.")
        st.markdown("- Bright colors + whimsical fonts often indicate comedy or family.")
        st.markdown("- Action or Adventure posters often show motion, weapons, or vehicles.")

st.markdown("---")
st.markdown("**Credits**: Model built by Veerendra. Deployed on Hugging Face Spaces with Streamlit.")