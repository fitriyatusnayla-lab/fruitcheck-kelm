from flask import Flask, render_template, request, jsonify
import os
import pickle
import numpy as np
import base64
from PIL import Image
import io

from scipy.spatial.distance import cdist
from sklearn.metrics import accuracy_score

# =========================
# ENV (hemat log & paksa CPU)
# =========================
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"

# =========================
# Define KELM class (must match training)
# =========================
class KELM:
    """
    Kernel Extreme Learning Machine (KELM)

    Parameters:
    -----------
    C : float
        Regularization parameter
    kernel : str
        Kernel type ('rbf', 'linear', 'poly')
    sigma : float
        RBF kernel parameter (gamma = 1/(2*sigma^2))
    """

    def __init__(self, C=100, kernel="rbf", sigma=15):
        self.C = C
        self.kernel = kernel
        self.sigma = sigma
        self.gamma = 1.0 / (2 * sigma**2)
        self.X_train = None
        self.beta = None
        self.classes_ = None

    def rbf_kernel(self, X1, X2):
        dist_sq = cdist(X1, X2, "sqeuclidean")
        return np.exp(-self.gamma * dist_sq)

    def fit(self, X, y):
        self.X_train = X
        n_samples = X.shape[0]

        self.classes_ = np.unique(y)
        n_classes = len(self.classes_)
        T = np.zeros((n_samples, n_classes))
        for i, class_label in enumerate(self.classes_):
            T[y == class_label, i] = 1

        K = self.rbf_kernel(X, X)
        identity = np.eye(n_samples)
        self.beta = np.linalg.solve(K + identity / self.C, T)
        return self

    def predict(self, X):
        K_test = self.rbf_kernel(X, self.X_train)
        outputs = K_test @ self.beta
        y_pred = self.classes_[np.argmax(outputs, axis=1)]
        return y_pred

    def predict_proba(self, X):
        K_test = self.rbf_kernel(X, self.X_train)
        outputs = K_test @ self.beta
        exp_outputs = np.exp(outputs - np.max(outputs, axis=1, keepdims=True))
        probabilities = exp_outputs / np.sum(exp_outputs, axis=1, keepdims=True)
        return probabilities

    def score(self, X, y):
        y_pred = self.predict(X)
        return accuracy_score(y, y_pred)


# =========================
# Flask app
# =========================
app = Flask(__name__, template_folder="templates")

# upload limit 16MB
app.config["MAX_CONTENT_LENGTH"] = 16 * 1024 * 1024
ALLOWED_EXTENSIONS = {"png", "jpg", "jpeg"}

# =========================
# Globals (model & encoder & resnet)
# =========================
loaded_model = None
loaded_label_encoder = None
loaded_metadata = None

resnet_model = None  # lazy-loaded


def allowed_file(filename: str) -> bool:
    return "." in filename and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXTENSIONS


def load_pickle(path: str):
    with open(path, "rb") as f:
        return pickle.load(f)


def load_model_files():
    """
    Load:
    - kelm_best_model_*.pkl (ambil yang pertama ditemukan)
    - label_encoder.pkl (opsional)
    - model_metadata.pkl (opsional)
    """
    global loaded_model, loaded_label_encoder, loaded_metadata

    # 1) Load model
    model_candidates = [
        f for f in os.listdir(".")
        if f.startswith("kelm_best_model") and f.endswith(".pkl")
    ]
    if not model_candidates:
        raise FileNotFoundError(
            "Model .pkl tidak ditemukan. Pastikan file kelm_best_model*.pkl ada di root Space."
        )
    model_candidates.sort()
    model_path = model_candidates[0]
    loaded_model = load_pickle(model_path)
    print(f"✓ Loaded model: {model_path}")

    # 2) Load label encoder (opsional)
    if os.path.exists("label_encoder.pkl"):
        loaded_label_encoder = load_pickle("label_encoder.pkl")
        print("✓ Loaded label_encoder.pkl")
    else:
        loaded_label_encoder = None
        print("! label_encoder.pkl tidak ditemukan (opsional).")

    # 3) Load metadata (opsional)
    if os.path.exists("model_metadata.pkl"):
        loaded_metadata = load_pickle("model_metadata.pkl")
        print("✓ Loaded model_metadata.pkl")
    else:
        loaded_metadata = None
        print("! model_metadata.pkl tidak ditemukan (opsional).")

    return True


def get_resnet_model():
    """
    Lazy-load ResNet50 sekali saja untuk hemat RAM dan waktu.
    """
    global resnet_model
    if resnet_model is None:
        from tensorflow.keras.applications.resnet50 import ResNet50
        resnet_model = ResNet50(weights="imagenet", include_top=False, pooling="avg")
        print("✓ ResNet50 loaded (lazy init)")
    return resnet_model


def extract_features_from_bytes(image_bytes: bytes) -> np.ndarray:
    """
    Ekstraksi fitur 2048 dari ResNet50 avg_pool, tanpa simpan file ke disk.
    """
    from tensorflow.keras.applications.resnet50 import preprocess_input
    from tensorflow.keras.preprocessing import image as keras_image

    # PIL open
    img = Image.open(io.BytesIO(image_bytes)).convert("RGB")
    img = img.resize((224, 224))

    # to array
    img_array = keras_image.img_to_array(img)
    img_array = np.expand_dims(img_array, axis=0)
    img_array = preprocess_input(img_array)

    model = get_resnet_model()
    feats = model.predict(img_array, verbose=0).flatten()  # (2048,)
    return feats


def prediction_to_label(pred_raw):
    """
    Robust:
    - Kalau pred_raw sudah string label -> pakai langsung
    - Kalau pred_raw numeric encoded -> inverse_transform jika encoder ada
    """
    # pred_raw bisa array shape (1,) dari sklearn-like
    if isinstance(pred_raw, (list, tuple, np.ndarray)):
        if len(pred_raw) == 0:
            return "Unknown"
        pred_val = pred_raw[0]
    else:
        pred_val = pred_raw

    # jika sudah string
    if isinstance(pred_val, str):
        return pred_val

    # jika encoder tersedia
    if loaded_label_encoder is not None:
        try:
            return loaded_label_encoder.inverse_transform([pred_val])[0]
        except Exception:
            pass

    # fallback
    return str(pred_val)


def build_all_confidences(probabilities: np.ndarray):
    """
    Map probabilitas -> nama kelas.
    - Jika label_encoder ada: gunakan classes_
    - Jika model punya classes_: gunakan itu
    """
    class_names = None

    if loaded_label_encoder is not None and hasattr(loaded_label_encoder, "classes_"):
        class_names = list(loaded_label_encoder.classes_)
    elif loaded_model is not None and hasattr(loaded_model, "classes_"):
        class_names = list(loaded_model.classes_)

    if class_names is None:
        # fallback: kelas generik
        class_names = [f"class_{i}" for i in range(len(probabilities))]

    # Pastikan panjang sama
    n = min(len(class_names), len(probabilities))
    out = {}
    for i in range(n):
        out[str(class_names[i])] = float(probabilities[i] * 100.0)
    return out


# =========================
# Routes
# =========================
@app.route("/")
def index():
    # pastikan templates/index.html ada
    return render_template("index.html")


@app.route("/health")
def health():
    return jsonify({
        "ok": True,
        "model_loaded": loaded_model is not None,
        "encoder_loaded": loaded_label_encoder is not None,
        "metadata_loaded": loaded_metadata is not None,
        "resnet_loaded": resnet_model is not None
    })


@app.route("/predict", methods=["POST"])
def predict():
    if "file" not in request.files:
        return jsonify({"success": False, "error": "No file uploaded"}), 400

    file = request.files["file"]

    if file.filename == "":
        return jsonify({"success": False, "error": "No file selected"}), 400

    if not allowed_file(file.filename):
        return jsonify({"success": False, "error": "Invalid file type. Upload PNG/JPG/JPEG"}), 400

    if loaded_model is None:
        return jsonify({"success": False, "error": "Model not loaded. Ensure model files exist."}), 500

    try:
        # Read bytes (tanpa simpan ke disk)
        img_bytes = file.read()

        # Extract features
        feats = extract_features_from_bytes(img_bytes).reshape(1, -1)

        # Predict
        pred_raw = loaded_model.predict(feats)
        pred_label = prediction_to_label(pred_raw)

        # Probabilities (jika ada)
        confidence = None
        all_confidences = None
        if hasattr(loaded_model, "predict_proba"):
            probs = loaded_model.predict_proba(feats)[0]
            confidence = float(np.max(probs) * 100.0)
            all_confidences = build_all_confidences(probs)
        else:
            confidence = 0.0
            all_confidences = {}

        # Return image as base64 (ikut format asli sebisanya)
        # default pakai jpeg di frontend, tetap aman
        img_base64 = base64.b64encode(img_bytes).decode("utf-8")

        return jsonify({
            "success": True,
            "prediction": pred_label,
            "image": f"data:image/jpeg;base64,{img_base64}",
            "confidence": float(confidence),
            "all_confidences": all_confidences
        })

    except Exception as e:
        return jsonify({"success": False, "error": f"Prediction failed: {str(e)}"}), 500


@app.route("/model-info")
def model_info():
    if loaded_metadata:
        return jsonify({
            "success": True,
            "info": {
                "model_name": loaded_metadata.get("model_name", "KELM"),
                "kernel": loaded_metadata.get("kernel", "rbf"),
                "accuracy": f"{loaded_metadata.get('mean_accuracy', 0):.2f}%",
                "best_fold_accuracy": f"{loaded_metadata.get('best_accuracy', 0):.2f}%",
                "n_classes": loaded_metadata.get("n_classes", None),
                "classes": loaded_metadata.get("classes", None),
                "date_created": loaded_metadata.get("date_created", None)
            }
        })
    return jsonify({"success": False, "error": "Model metadata not available"}), 404


# =========================
# Main
# =========================
if __name__ == "__main__":
    print("=" * 70)
    print("FRUIT CLASSIFICATION SYSTEM - KELM (Hugging Face Ready)")
    print("=" * 70)

    try:
        load_model_files()
        # Jangan load ResNet di awal bila ingin cold start lebih ringan.
        # ResNet akan auto-load saat request predict pertama.
        port = int(os.environ.get("PORT", "7860"))
        app.run(host="0.0.0.0", port=port, debug=False)
    except Exception as e:
        print("✗ Startup failed:", str(e))
        raise
