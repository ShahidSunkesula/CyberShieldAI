# 🛡️ CyberShield AI

> A Machine Learning-powered Network Intrusion Detection and Threat Intelligence Web Application built using Flask and Scikit-learn.

![Python](https://img.shields.io/badge/Python-3.x-blue?logo=python)
![Flask](https://img.shields.io/badge/Flask-Web_App-black?logo=flask)
![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-Machine_Learning-orange?logo=scikitlearn)
![Bootstrap](https://img.shields.io/badge/Bootstrap-5-purple?logo=bootstrap)
![Pandas](https://img.shields.io/badge/Pandas-Data_Analysis-blue?logo=pandas)
![NumPy](https://img.shields.io/badge/NumPy-Numerical_Computing-blue?logo=numpy)

---

# 📌 Overview

CyberShield AI is a web-based application that leverages Machine Learning techniques to detect and classify network intrusions from structured network traffic datasets.

The application provides an end-to-end workflow for:

- Data preprocessing
- Machine Learning model training
- Network attack classification
- Threat intelligence generation
- Interactive dashboard visualization
- Prediction report generation

Designed with a modular architecture, CyberShield AI separates preprocessing, model training, prediction, and threat analysis into independent components, making the application easy to maintain and extend.

---

# ✨ Features

- Upload network traffic datasets in CSV format
- Automatic data preprocessing
- Train and compare multiple Machine Learning models
- Automatic best model selection
- Predict network attack categories
- Interactive Threat Intelligence Dashboard
- Attack distribution visualization
- Download prediction results
- Model evaluation reports
- Modular and reusable project architecture

---

# 🧠 Machine Learning Models

CyberShield AI supports multiple supervised learning algorithms for network attack classification.

- Logistic Regression
- Decision Tree
- Random Forest
- Extra Trees
- AdaBoost
- Gradient Boosting
- CatBoost

The application automatically evaluates all models, compares their performance, and stores the best-performing model for future predictions.

---

# 🛠️ Technology Stack

## Backend

- Python
- Flask
- Scikit-learn
- Pandas
- NumPy
- Joblib

## Frontend

- HTML5
- CSS3
- Bootstrap 5
- Jinja2
- Chart.js

---

# 📂 Project Structure

```text
CyberShieldAI/
│
├── app.py
├── config.py
├── predictor.py
├── preprocess.py
├── train_model.py
├── threat_engine.py
├── requirements.txt
├── README.md
│
├── dataset/
├── models/
├── reports/
├── uploads/
│
├── static/
│   └── css/
│       └── style.css
│
└── templates/
    ├── home.html
    └── result.html
```

---

# 🚀 Installation

### 1. Clone the repository

```bash
git clone https://github.com/ShahidSunkesula/CyberShieldAI.git
```

### 2. Navigate to the project directory

```bash
cd CyberShieldAI
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Train the Machine Learning models

```bash
python train_model.py
```

### 5. Run the application

```bash
python app.py
```

### 6. Open your browser

```
http://127.0.0.1:5000
```

---

# 🔄 Application Workflow

```text
               Network Dataset
                      │
                      ▼
           Data Preprocessing
                      │
                      ▼
      Machine Learning Model Training
                      │
                      ▼
          Attack Classification
                      │
                      ▼
        Threat Intelligence Engine
                      │
                      ▼
      Interactive Dashboard & Reports
                      │
                      ▼
         Download Prediction Results
```

---

# 📊 Dashboard Features

The dashboard provides:

- Total analysed records
- Normal traffic count
- Attack traffic count
- Overall risk level
- Highest detected threat
- Attack distribution chart
- Threat Intelligence summary
- Prediction preview
- Downloadable prediction results

---

# 📁 Dataset

The default implementation is configured to work with the **UNSW-NB15** Network Intrusion Detection dataset.

To use another dataset:

- Replace the training dataset
- Update the preprocessing pipeline if required
- Retrain the Machine Learning models
- Deploy the newly trained model

---

# 📈 Future Enhancements

- Support for multiple intrusion detection datasets
- Real-time packet capture and analysis
- PDF and Excel report generation
- REST API support
- Cloud deployment
- Email notifications
- User authentication
- Explainable AI (XAI)
- Live network monitoring

---

# 🤝 Contributing

Contributions, suggestions, and improvements are welcome.

If you'd like to improve CyberShield AI, feel free to fork the repository and submit a pull request.

---

# 📜 License

This project is provided for educational and research purposes.

---

# 👨‍💻 Author

**Shahid**

GitHub: https://github.com/ShahidSunkesula

---

# ⭐ Support

If you found this project useful, please consider giving it a ⭐ on GitHub.

Feedback and suggestions are always appreciated.