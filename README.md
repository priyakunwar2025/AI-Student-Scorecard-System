# 🎓 AI 12-Point Student Performance Predictor & Scorecard System

An end-to-end **AI/ML Desktop & Web Application** built with **Python, FastAPI, Scikit-Learn (Deep Neural Network), and HTML5/JS** that predicts student academic performance across **12 holistic factors**, integrates **Parent (Home) & Teacher (School) behavioral observations**, and generates bilingual (**English + Hindi**) developmental solutions.

## 🚀 Key Features
- **25,000-Student Deep Neural Network:** Trained using a 3-Layer Artificial Neural Network (`MLPRegressor: 64 → 32 → 16` neurons) benchmarked against `RandomForestRegressor` (~95.9% R² accuracy).
- **12-Point Holistic Diagnostic Engine:** Evaluates Academic Attendance, Study Habits, Sleep Cycle, Home Environment, Learning Clarity, Time Management, Peer Impact, Physical Health, Digital Focus, Subject Confidence, Institutional Fit, and Self-Belief.
- **Parent & Teacher Behavioral Guidance:** Combines home and school observations into actionable joint mentoring advice.
- **School Batch Ingestion:** Upload school `.csv` or `.xlsx` sheets to auto-populate student records.
- **Standalone Windows Desktop App:** Built with `pywebview` and `PyInstaller` (`AI_Student_Scorecard.exe`) with editable `Heading = Value` scorecard export.

## ⚙️ How to Run
1. Install dependencies: `pip install -r requirements.txt`
2. Launch Desktop App: `python desktop_app.py`
