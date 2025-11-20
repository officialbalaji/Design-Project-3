==========================================================
              VISION CARE - EYE DISEASE DETECTION
==========================================================

📘 PROJECT OVERVIEW
----------------------------------------------------------
Vision Care AI is a deep learning-based web application designed
to analyze retinal images and classify potential eye diseases.
It leverages convolutional neural networks (CNN) to detect and
highlight affected areas using Grad-CAM visualization. 

This project aims to support early diagnosis and awareness by
providing accurate, interpretable, and user-friendly AI reports
for ophthalmologists, researchers, and students.

----------------------------------------------------------
🎯 KEY FEATURES
----------------------------------------------------------
1. Upload retinal images (PNG/JPG format).
2. Automatic preprocessing and classification using a trained model.
3. Grad-CAM heatmap visualization for transparency.
4. Disease probability distribution (all detected classes).
5. Interactive and responsive UI built with HTML, CSS, and JS.
6. Dark/Light theme toggle with modern animations.
7. Professional layout with header, footer, and result cards.
8. Downloadable report and disease summary.
9. Flask backend integration for seamless AI model execution.
10. No internet dependency for local predictions.

----------------------------------------------------------
🧠 TECHNOLOGIES USED
----------------------------------------------------------
- Frontend: HTML5, CSS3, JavaScript
- Framework: Flask (Python)
- Deep Learning: TensorFlow / Keras
- Visualization: Grad-CAM Heatmap
- Styling: Modern UI with Glassmorphism & Gradient effects
- Icons: Font Awesome 6
- Fonts: Google Fonts (Inter)
- Template Engine: Jinja2
- Model File: CNN-based classification model

----------------------------------------------------------
📂 PROJECT STRUCTURE
----------------------------------------------------------
Vision_Care/
│
├── dataset/
│   ├── cataract/
│   ├── diabetic_retinopathy/
│   ├── glaucoma/
│   └── normal/
│
├── static/
│   ├── home.png
│   ├── about.png
│   ├── logo.png
│   ├── test.png
│   └── uploads/
│
├── templates/
│   ├── classification.html
│   ├── index.html
│   ├── model_info.htML
│   └── script.js
│
├── base_cnn_model.h5
├── main model file.ipynb
├── main_model_file.py
├── main.py
├── predict_grad
├── requirements.txt
├── README.txt

----------------------------------------------------------
⚙️ INSTALLATION & SETUP
----------------------------------------------------------
1. Install Python (>=3.8)
2. Install dependencies:
      pip install -r requirements.txt
3. Launch the application:
      python app.py
4. Open your browser:
      http://127.0.0.1:5000
5. Upload an image and view AI-generated results.

----------------------------------------------------------
🧩 USAGE INSTRUCTIONS
----------------------------------------------------------
- Click "Upload Image" on the home page.
- The system will process the retinal image.
- The model predicts the disease category.
- Grad-CAM heatmap highlights the affected area.
- The confidence and probability chart appear.
- Detailed disease report is generated dynamically.
- Users can toggle Dark/Light mode for better readability.

----------------------------------------------------------
🔍 MODEL DESCRIPTION
----------------------------------------------------------
The classification model is a Convolutional Neural Network (CNN)
trained on a large dataset of retinal images. The architecture
includes Conv2D, MaxPooling, Flatten, and Dense layers with
Dropout for regularization. The final softmax layer provides
probabilities for each disease class.

Grad-CAM is applied to visualize the activation maps, helping
users understand the decision regions of the model.

----------------------------------------------------------
📊 SUPPORTED DISEASE CLASSES
----------------------------------------------------------
- Cataract
- Glaucoma
- Diabetic Retinopathy
- Normal Retina
- Age-related Macular Degeneration (AMD)

----------------------------------------------------------
🎨 UI DESIGN
----------------------------------------------------------
- Theme: Vision Care Red & Gradient Palette
- Layout: Responsive Grid System
- Components: Header, Image Cards, Results, Report
- Animations: Fade, Slide, and Pulse effects
- Features: Glassmorphism & Gradient overlays
- Includes Dark/Light Mode toggle button

----------------------------------------------------------
🧪 TESTING
----------------------------------------------------------
Run all tests using:
   pytest
or
   python -m unittest discover

Ensure that test images are within 5MB and follow valid formats.

----------------------------------------------------------
🚀 FUTURE ENHANCEMENTS
----------------------------------------------------------
1. Integrate real-time webcam scanning.
2. Add multilingual support for global accessibility.
3. Deploy on cloud using AWS or Render.
4. Add model retraining module with new image data.
5. Enable doctor feedback and case history storage.

----------------------------------------------------------
📜 LICENSE
----------------------------------------------------------
This project is licensed under the MIT License.
See the LICENSE file for more details.

----------------------------------------------------------
👨‍💻 DEVELOPED BY
----------------------------------------------------------
Project: Vision Care AI
Developer: Balaji S
Version: 1.0.0
Year: 2025
Contact: support@visioncare.ai (demo placeholder)

----------------------------------------------------------
🌟 ACKNOWLEDGEMENTS
----------------------------------------------------------
- TensorFlow & Keras for deep learning
- Flask for web framework
- Google Fonts & Font Awesome for design assets
- Open-source retinal image datasets for training
- Special thanks to educators and contributors supporting AI in healthcare

==========================================================
                END OF README DOCUMENT
==========================================================
