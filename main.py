import os
import io
import cv2
import re
import markdown
import predict_grad
import base64
import pytz
import datetime
import numpy as np
import google.generativeai as genai
import tensorflow as tf
from flask import Flask, render_template, request, redirect, url_for, jsonify, session
from flask_bcrypt import Bcrypt
from pymongo import MongoClient, ASCENDING
from functools import wraps
from bson import ObjectId  

app = Flask(__name__)
app.secret_key = "super_secret_key_123"
UPLOAD_FOLDER = "static/uploads"
os.makedirs(UPLOAD_FOLDER, exist_ok=True)
app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER
ALLOWED_EXTENSIONS = {"png", "jpg", "jpeg"}
client = MongoClient("mongodb://localhost:27017/")
db = client["eyecare_db"]
users_col = db["users"]
history_col = db["history"]
users_col.create_index([("email", ASCENDING)], unique=True)
bcrypt = Bcrypt(app)
GENAI_KEY = os.environ.get("GENAI_API_KEY", "AIzaSyCVb9MGfZ1jCfggNLKK86QFzj3ZkeBfOvw")

if GENAI_KEY:
    genai.configure(api_key=GENAI_KEY)

def login_required(f):
    @wraps(f)
    def wrapped(*args, **kwargs):
        if "user_email" not in session:
            return redirect(url_for("login"))
        return f(*args, **kwargs)
    return wrapped

def allowed_file(filename):
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS

def encode_image_to_base64(image_path):
    with open(image_path, "rb") as image_file:
        return base64.b64encode(image_file.read()).decode("utf-8")

@app.route("/api/history", methods=["GET"])
@login_required
def api_history():
    try:
        user_email = session.get("user_email")
        if not user_email:
            return jsonify({"error": "Unauthorized"}), 401
        records = list(history_col.find({"email": user_email}).sort("timestamp", -1))
        for r in records:
            r["_id"] = str(r["_id"])
            if "timestamp" in r:
                r["timestamp"] = r["timestamp"].isoformat()
        return jsonify({"user": {"email": user_email}, "records": records})
    except Exception as e:
        return jsonify({"error": str(e)}), 500

@app.route("/api/history/<record_id>", methods=["DELETE"])
@login_required
def delete_history(record_id):
    try:
        user_email = session.get("user_email")
        result = history_col.delete_one({
            "_id": ObjectId(record_id),
            "email": user_email
        })
        if result.deleted_count == 0:
            return jsonify({"error": "Not found or unauthorized"}), 404
        return jsonify({"success": True})
    except Exception as e:
        return jsonify({"error": str(e)}), 500

def generate_disease_report(disease_name, confidence):
    model = genai.GenerativeModel('gemini-2.0-flash')

    # Convert confidence 0–1 → percentage
    confidence_pct = round(confidence * 100)

    confidence_text = (
        "highly confident" if confidence_pct >= 85 else
        "moderately confident" if confidence_pct >= 60 else
        "low-confidence and should be rechecked"
    )

    prompt = f"""
    You are a medical writing assistant specializing in ophthalmology.
    Generate a comprehensive, professional-grade medical summary (650–850 words)
    for the eye condition **{disease_name}**.

    First, mention:
    • The model's detection confidence: **{confidence_pct}%**  
    • What a {confidence_text} prediction generally means in clinical practice  
    • Whether the confidence level suggests early-stage, advanced-stage, 
      or uncertain findings (based only on general medical knowledge)

    Then provide a detailed structured medical explanation containing:

    1. **Overview of the disease**  
       - What it is  
       - How it affects the eye physiologically  
       - What part of the eye is primarily involved  

    2. **Cause & Pathophysiology**  
       - Common causes  
       - Underlying biological mechanisms  
       - How the disease progresses  

    3. **Symptoms & Early Warning Signs**  
       - Mild, moderate, and severe symptoms  
       - What the patient may notice in everyday activities  

    4. **Severity Interpretation**  
       - Typical characteristics of mild, moderate, and severe disease  
       - How severity affects vision  

    5. **Risk Factors**  
       - Age  
       - Genetics  
       - Lifestyle  
       - Systemic diseases (diabetes, hypertension, etc.)  

    6. **When to Seek Medical Attention**  
       - Red-flag symptoms that require urgent ophthalmologist review  
       - Situations where delayed treatment could cause harm  

    7. **Treatment Options**  
       - Standard medical treatments  
       - Surgical interventions (if applicable)  
       - Typical treatment timelines  
       - What stage of disease each treatment is used for  

    8. **Prevention & Long-Term Management**  
       - Eye care routines  
       - Follow-up guidelines  
       - Lifestyle modifications  
       - Monitoring strategies  
       - When follow-up retinal imaging is recommended  

    9. **Prognosis**  
       - How early detection improves outcomes  
       - Long-term expectations if treated vs. untreated  

    Keep the tone:
    • Professional but not alarming  
    • Medically accurate  
    • Easy for non-medical readers to understand  

    End with this delimiter:
    """

    try:
        response = model.generate_content(prompt)

        if not response or not hasattr(response, "text") or not response.text:
            return "⚠️ AI report could not be generated. Please try again."

        clean_text = response.text.strip()
        html_report = markdown.markdown(clean_text)
        return html_report

    except Exception as e:
        return f"⚠️ AI report generation failed. Error: {str(e)}"

def create_baselineCNN():
    inputs = tf.keras.layers.Input(shape=(224, 224, 3))
    x = tf.keras.layers.Conv2D(64, 3, activation='relu', padding='same')(inputs)
    x = tf.keras.layers.Conv2D(64, 3, activation='relu', padding='same')(x)
    x = tf.keras.layers.BatchNormalization()(x)
    x = tf.keras.layers.MaxPool2D(2)(x)
    x = tf.keras.layers.Dropout(0.3)(x)
    x = tf.keras.layers.Conv2D(128, 3, padding='same', activation='relu')(x)
    x = tf.keras.layers.Conv2D(128, 3, padding='same', activation='relu')(x)
    x = tf.keras.layers.BatchNormalization()(x)
    x = tf.keras.layers.MaxPool2D(2)(x)
    x = tf.keras.layers.Dropout(0.3)(x)
    x = tf.keras.layers.Conv2D(128, 3, padding='same', activation='relu')(x)
    x = tf.keras.layers.Conv2D(128, 3, padding='same', activation='relu')(x)
    x = tf.keras.layers.BatchNormalization()(x)
    x = tf.keras.layers.Conv2D(128, 3, padding='same', activation='relu')(x)
    x = tf.keras.layers.BatchNormalization()(x)
    x = tf.keras.layers.MaxPool2D(2)(x)
    x = tf.keras.layers.Dropout(0.3)(x)
    x = tf.keras.layers.Flatten()(x)
    x = tf.keras.layers.Dense(64, activation='relu')(x)
    x = tf.keras.layers.Dropout(0.3)(x)
    x = tf.keras.layers.BatchNormalization()(x)
    x = tf.keras.layers.Dense(128, activation='relu')(x)
    x = tf.keras.layers.Dropout(0.3)(x)
    x = tf.keras.layers.BatchNormalization()(x)
    outputs = tf.keras.layers.Dense(4, activation='softmax')(x)
    model = tf.keras.Model(inputs=inputs, outputs=outputs)
    model.compile(loss=tf.keras.losses.SparseCategoricalCrossentropy(from_logits=True), optimizer='adam', metrics=['accuracy'])
    return model

def get_model_info():
    model = create_baselineCNN()
    buf = io.StringIO()
    model.summary(print_fn=lambda line: buf.write(line + "\n"))
    model_summary = buf.getvalue()
    trainable_count = np.sum([tf.keras.backend.count_params(w) for w in model.trainable_weights])
    non_trainable_count = np.sum([tf.keras.backend.count_params(w) for w in model.non_trainable_weights])
    layers_info = []
    for layer in model.layers:
        config = {}
        if isinstance(layer, tf.keras.layers.Conv2D):
            config.update({ 'filters': layer.filters, 'kernel_size': layer.kernel_size, 'activation': layer.activation.__name__ })
        elif isinstance(layer, tf.keras.layers.Dense):
            config.update({ 'units': layer.units,'activation': layer.activation.__name__ })
        elif isinstance(layer, tf.keras.layers.Dropout):
            config['rate'] = layer.rate
        output_shape = getattr(layer, 'output_shape', str(layer.output.shape))
        layers_info.append({ 'name': layer.name, 'type': layer.__class__.__name__, 'output_shape': str(output_shape), 'params': layer.count_params(), 'config': config })
    return {'summary': model_summary, 'total_params': f"{trainable_count + non_trainable_count:,}", 'trainable_params': f"{trainable_count:,}", 'non_trainable_params': f"{non_trainable_count:,}", 'layers': layers_info, 'optimizer': model.optimizer.__class__.__name__, 'loss_function': 'SparseCategoricalCrossentropy', 'accuracy': '96.2%', 'val_accuracy': '94.5%', 'classes': ['Normal', 'Cataract', 'Glaucoma', 'Diabetic Retinopathy'] }

def get_classification():
    original_image = 'uploads/sample_image.jpg'
    grad_cam_image = 'outputs/sample_gradcam.jpg'
    all_probabilities = { 'diabetic_retinopathy': 0.85, 'glaucoma': 0.05, 'cataract': 0.07, 'normal': 0.03 }
    predicted_disease = max(all_probabilities, key=all_probabilities.get)
    confidence = all_probabilities[predicted_disease]
    disease_report = f"""
    The model detected a high likelihood of {predicted_disease.replace('_', ' ').title()}.
    Confidence: {confidence*100:.2f}%.
    Recommendation: Schedule an appointment with an ophthalmologist and maintain regular eye checkups.
    """
    results = { 'predicted_disease': predicted_disease, 'confidence': confidence, 'all_probabilities': all_probabilities }
    return { 'original_image': original_image, 'grad_cam_image': grad_cam_image, 'results': results, 'disease_report': disease_report }

@app.route("/login")
def login():
    if "user_email" in session:
        return redirect(url_for("home"))
    return render_template("login.html")

@app.route("/signup", methods=["POST"])
def signup():
    fullname = request.form.get("fullname", "").strip()
    email = request.form.get("email", "").strip().lower()
    password = request.form.get("password", "")
    pw_hash = bcrypt.generate_password_hash(password).decode("utf-8")
    users_col.insert_one({"fullname": fullname, "email": email, "password_hash": pw_hash})
    return jsonify({"success": True, "message": "🎉 Account created successfully! Please sign in."})

@app.route("/signin", methods=["POST"])
def signin():
    email = request.form.get("email", "").strip().lower()
    password = request.form.get("password", "")
    user = users_col.find_one({"email": email})
    if not user or not bcrypt.check_password_hash(user["password_hash"], password):
        return jsonify({"success": False, "message": "❌ Incorrect email or password."})
    session["user_id"] = str(user["_id"])
    session["user_name"] = user["fullname"]
    session["user_email"] = user["email"]
    return jsonify({"success": True, "message": f"✅ Welcome {user['fullname']}!"})

@app.route("/logout", methods=['GET', 'POST'])
@login_required
def logout():
    session.clear()
    return redirect(url_for("login"))

@app.route("/")
@login_required
def home():
    return render_template("index.html", user_name=session.get("user_name"), user_email=session.get("user_email"))

@app.route("/model-info")
@login_required
def model_info():
    info = get_model_info()
    return render_template("model_info.html", model_info=info, user_name=session.get("user_name"), user_email=session.get("user_email"))

@app.route("/classification")
@login_required
def classification():
    return render_template("classification.html", user_name=session.get("user_name"), user_email=session.get("user_email"))

@app.route("/upload", methods=["POST"])
@login_required
def upload_file():
    if 'file' not in request.files:
        return redirect(request.url)
    file = request.files['file']
    if file.filename == '':
        return redirect(request.url)
    if file and allowed_file(file.filename):
        filename = os.path.join(app.config['UPLOAD_FOLDER'], 'uploaded_image.jpg')
        file.save(filename)
        return redirect(url_for('classify', filename='uploaded_image.jpg'))
    return redirect(request.url)

@app.route('/classify')
@login_required
def classify():
    filename = request.args.get('filename', '')
    if not filename:
        return redirect(url_for('index'))

    try:
        MODEL_PATH = r'E:\EyeCare Diagnostics\static\model\base_cnn_model.h5'
        image_path = os.path.join(app.config['UPLOAD_FOLDER'], filename)

        # -------------------------------------------------
        # RUN PREDICTION (U-MODE / STRONG DETECTION)
        # -------------------------------------------------
        results = predict_grad.predict_disease(image_path, MODEL_PATH)

        # -------------------------------------------------
        # SAVE GRAD-CAM IMAGE
        # -------------------------------------------------
        gradcam_path = os.path.join(app.config['UPLOAD_FOLDER'], 'grad_cam_heatmap.jpg')
        if results.get("grad_cam") is not None:
            cv2.imwrite(gradcam_path, results["grad_cam"])

        # -------------------------------------------------
        # SAVE BOXED IMAGE
        # -------------------------------------------------
        boxed_path = os.path.join(app.config['UPLOAD_FOLDER'], 'detected_box.jpg')
        if results.get("boxed_image") is not None:
            cv2.imwrite(boxed_path, results["boxed_image"])

        # -------------------------------------------------
        # Extract Prediction Info
        # -------------------------------------------------
        disease_name = results.get("predicted_disease", "Unknown").replace("_", " ").title()
        confidence = float(results.get("confidence", 0.0))

        # -------------------------------------------------
        # Determine Severity Level
        # -------------------------------------------------
        severity = "None"
        chosen_box = results.get("bbox")

        if chosen_box and results.get("lesions"):
            for L in results["lesions"]:
                if L["bbox"] == chosen_box:
                    severity = L["severity"].title()
                    break

        # -------------------------------------------------
        # Build AI Report
        # -------------------------------------------------
        if disease_name.lower() != "normal":
            disease_report = generate_disease_report(disease_name, confidence)
        else:
            disease_report = (
                "The model detected no signs of eye disease. "
                "Eye looks healthy.\n\nDetected Severity Level: **None**"
            )

        # -------------------------------------------------
        # Encode images for DB History
        # -------------------------------------------------
        original_b64 = encode_image_to_base64(image_path)
        gradcam_b64 = encode_image_to_base64(gradcam_path)
        if disease_name.lower() != "normal":
            boxed_b64 = encode_image_to_base64(boxed_path)
        else:
            none_path = os.path.join(app.config['UPLOAD_FOLDER'], 'none_image.jpg')
            boxed_b64 = encode_image_to_base64(none_path)

        history_col.insert_one({
            "email": session.get("user_email"),
            "original_image": original_b64,
            "gradcam_image": gradcam_b64,
            "boxed_image": boxed_b64,
            "disease": disease_name,
            "severity": severity,
            "confidence": confidence,
            "timestamp": datetime.datetime.now()
        })

        # -------------------------------------------------
        # Render HTML
        # -------------------------------------------------
        return render_template(
            'classification.html',
            original_image=f'uploads/{filename}',
            detected_image='uploads/detected_box.jpg',
            grad_cam_image='uploads/grad_cam_heatmap.jpg',
            top_label=disease_name,
            top_confidence=confidence,
            severity=severity,
            results=results,
            disease_report=disease_report,
            user_name=session.get("user_name"),
            user_email=session.get("user_email")
        )

    except Exception as e:
        return f"An error occurred during image classification: {str(e)}", 500



@app.route("/history")
@login_required
def history():
    try:
        return render_template('history.html', user_name=session.get("user_name"), user_email=session.get("user_email"))
    except Exception as e:
        return f"An error occurred during image history: {str(e)}", 500

@app.route("/session-status", methods=["GET"])
def session_status():
    if "user_id" in session:
        return ok("Authenticated", user_name=session.get("user_name"))
    return bad("Not authenticated")

if __name__ == "__main__":
    app.run(debug=False, port=5000)