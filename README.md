# 👁️ retina-screening-ai  
### Full-Stack Retinal Disease Classification • CNN Model • FastAPI + React

`retina-screening-ai` is a complete **end-to-end AI system** for detecting multiple retinal diseases from fundus images.  
It uses a **CNN-based hybrid deep learning model**, a **FastAPI backend**, and a clean, hospital-grade **React frontend**.

Users can upload retinal images, and the system returns predictions with confidence scores.

---

## 🚀 Features

### 🧠 Deep Learning (CNN)
- Hybrid CNN-based architecture  
- Trained on multi-disease retinal datasets  
- Supports:
  - Normal  
  - Diabetic Retinopathy  
  - Glaucoma  
  - AMD (Age-Related Macular Degeneration)  
  - Other retinal abnormalities  
- Softmax probability distribution for all classes  

### 🖥️ Backend (FastAPI)
- Accepts image uploads (JPG/PNG)  
- Loads trained PyTorch CNN model  
- Preprocesses image  
- Predicts disease class  
- Returns confidence + probabilities  
- CORS enabled for frontend communication  

### 🎨 Frontend (React)
- Medical-grade UI  
- Upload component with progress bar  
- Displays:
  - Prediction label  
  - Model confidence  
  - Class-wise probabilities  
- Fully responsive and clean interface  

---
retina-screening-ai/
├── backend/
│ ├── app/
│ │ ├── main.py
│ │ ├── model_utils.py
│ │ ├── schemas.py
│ │ ├── requirements.txt
│ │ ├── models/
│ │ │ └── best_model.pth
│ │ └── static/
│ └── README-backend.md
├── frontend/
│ ├── public/
│ │ └── index.html
│ ├── src/
│ │ ├── App.js
│ │ ├── api.js
│ │ ├── styles.css
│ │ └── components/
│ │ ├── UploadForm.jsx
│ │ └── ResultCard.jsx
│ └── package.json
└── README.md


---

## ⚙️ Tech Stack

### 🔹 **Machine Learning**
- Python  
- PyTorch  
- Torchvision  
- CNN-based architecture  
- Timm (if EfficientNet or similar used)

### 🔹 **Backend**
- FastAPI  
- Uvicorn  
- Pydantic  
- Pillow for image loading  

### 🔹 **Frontend**
- React.js  
- Axios  
- JavaScript (ES6)  

---

## 🧩 How It Works

1. User uploads a retinal image in the frontend  
2. The image is sent to FastAPI backend  
3. Backend preprocesses image  
4. Model (CNN) predicts disease  
5. Response returned as JSON  
6. Frontend displays prediction and probability distribution  

---

## ▶️ Running the Project Locally

### 1️⃣ Backend Setup

```bash
cd backend/app
python -m venv venv
.\venv\Scripts\Activate.ps1   # Windows
# source venv/bin/activate    # Mac/Linux

pip install -r requirements.txt

uvicorn main:app --reload --port 8000

Backend will run at:
👉 http://localhost:8000

2️⃣ Frontend Setup

cd frontend
npm install
npm start

📸 Screenshots

(Add after capturing UI images)

Home screen

Upload interface

Prediction result


result

📚 Future Enhancements

Heatmap visualization (Grad-CAM)

Cloud deployment (Render/Vercel/EC2)

Database logging for clinical use

Model versioning & monitoring

🧑‍💻 Author

Vaibhav More & Prasad Kharate (Github Id : Prasad.Code)
AI/ML Developer • Deep Learning | Computer Vision | Full-Stack AI



