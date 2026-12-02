import os
import sys
import joblib
import numpy as np
import pandas as pd
from sklearn.neural_network import MLPRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import r2_score
from sklearn.model_selection import train_test_split

FEATURE_COLUMNS = [
    "academic_attendance",
    "study_habits_hours",
    "lifestyle_sleep_hours",
    "environment_support",
    "learning_clarity",
    "time_management",
    "peer_social_index",
    "physical_health",
    "digital_focus_score",
    "subject_confidence",
    "institutional_alignment",
    "self_belief_goal",
]

DOMAIN_METADATA = {
    "academic_attendance": ("1. Academic Factors", "शैक्षणिक कारक"),
    "study_habits_hours": ("2. Study Habits", "अध्ययन की आदतें"),
    "lifestyle_sleep_hours": ("3. Lifestyle & Well-being", "जीवनशैली और मानसिक स्वास्थ्य"),
    "environment_support": ("4. Resources & Environment", "संसाधन और पारिवारिक माहौल"),
    "learning_clarity": ("5. Learning Style & Clarity", "सीखने की शैली और विषय की समझ"),
    "time_management": ("6. Time Management & Exam Strategy", "समय प्रबंधन और परीक्षा की रणनीति"),
    "peer_social_index": ("7. Peer Group & Social Environment", "सामाजिक और सहपाठी प्रभाव"),
    "physical_health": ("8. Physical Health & Nutrition", "स्वास्थ्य और पोषण"),
    "digital_focus_score": ("9. Digital & Modern Challenges", "डिजिटल और आधुनिक दौर की समस्याएं"),
    "subject_confidence": ("10. Subject & Exam-Specific Issues", "विषय और परीक्षा से जुड़ी छिपी समस्याएं"),
    "institutional_alignment": ("11. Institutional & Teaching Gaps", "कॉलेज/स्कूल और सिस्टम से जुड़ी समस्याएं"),
    "self_belief_goal": ("12. Self-Belief & Goal Clarity", "आत्म-विश्वास और लक्ष्य से जुड़ी समस्याएं"),
}


class StudentPerformanceEngine:
    def __init__(self):
        self.model, self.scaler, self.model_name, self.r2 = self._load_or_train()

    def _generate_dataset(self, n_samples=25000):
        rng = np.random.default_rng(42)
        data = {
            "academic_attendance": rng.uniform(45.0, 100.0, n_samples),
            "study_habits_hours": rng.uniform(0.5, 11.0, n_samples),
            "lifestyle_sleep_hours": rng.uniform(4.0, 9.5, n_samples),
            "environment_support": rng.uniform(1.0, 10.0, n_samples),
            "learning_clarity": rng.uniform(1.0, 10.0, n_samples),
            "time_management": rng.uniform(1.0, 10.0, n_samples),
            "peer_social_index": rng.uniform(1.0, 10.0, n_samples),
            "physical_health": rng.uniform(1.0, 10.0, n_samples),
            "digital_focus_score": rng.uniform(1.0, 10.0, n_samples),
            "subject_confidence": rng.uniform(1.0, 10.0, n_samples),
            "institutional_alignment": rng.uniform(1.0, 10.0, n_samples),
            "self_belief_goal": rng.uniform(1.0, 10.0, n_samples),
        }
        df = pd.DataFrame(data)
        sleep_optimal = 10.0 - np.abs(df["lifestyle_sleep_hours"] - 7.5) * 2.0
        raw_score = (
            (df["academic_attendance"] * 0.22)
            + (df["study_habits_hours"] * 2.1)
            + (np.clip(sleep_optimal, 0, 10) * 0.65)
            + (df["environment_support"] * 0.55)
            + (df["learning_clarity"] * 0.85)
            + (df["time_management"] * 0.80)
            + (df["peer_social_index"] * 0.45)
            + (df["physical_health"] * 0.50)
            + (df["digital_focus_score"] * 0.75)
            + (df["subject_confidence"] * 0.70)
            + (df["institutional_alignment"] * 0.45)
            + (df["self_belief_goal"] * 0.75)
            + rng.normal(0.0, 1.8, n_samples)
        )
        df["final_marks"] = np.clip(np.round(raw_score, 2), 0.0, 100.0)
        return df

    def _load_or_train(self):
        # nn_model_path = os.path.join(os.path.dirname(__file__), "student_nn_model.pkl")
        base_dir = getattr(sys, "_MEIPASS", os.path.dirname(os.path.abspath(__file__)))
        nn_model_path = os.path.join(base_dir, "student_nn_model.pkl")

        if os.path.exists(nn_model_path):
            bundle = joblib.load(nn_model_path)
            return bundle["model"], bundle["scaler"], bundle["name"], bundle["r2"]

        df = self._generate_dataset(n_samples=25000)
        X = df[FEATURE_COLUMNS].values
        y = df["final_marks"].values

        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

        scaler = StandardScaler()
        X_train_scaled = scaler.fit_transform(X_train)
        X_test_scaled = scaler.transform(X_test)

        nn_model = MLPRegressor(
            hidden_layer_sizes=(64, 32, 16),
            activation="relu",
            solver="adam",
            max_iter=150,
            random_state=42,
        )
        nn_model.fit(X_train_scaled, y_train)
        nn_r2 = round(float(r2_score(y_test, nn_model.predict(X_test_scaled))) * 100, 2)

        rf_model = RandomForestRegressor(n_estimators=100, n_jobs=-1, random_state=42)
        rf_model.fit(X_train, y_train)
        rf_r2 = round(float(r2_score(y_test, rf_model.predict(X_test))) * 100, 2)

        model_label = f"Deep Neural Network (ANN: {nn_r2}% vs RF: {rf_r2}%)"
        joblib.dump({"model": nn_model, "scaler": scaler, "name": model_label, "r2": nn_r2}, nn_model_path)

        return nn_model, scaler, model_label, nn_r2

    def predict(self, features):
        row = pd.DataFrame([{col: float(features[col]) for col in FEATURE_COLUMNS}]).values
        row_scaled = self.scaler.transform(row)
        raw_pred = float(self.model.predict(row_scaled)[0])
        pred = float(np.clip(raw_pred, 0.0, 100.0))

        if pred >= 90:
            grade, status = "A+", "PASS (Distinction)"
        elif pred >= 75:
            grade, status = "A", "PASS (First Division)"
        elif pred >= 60:
            grade, status = "B", "PASS (Second Division)"
        elif pred >= 40:
            grade, status = "C", "PASS"
        else:
            grade, status = "F", "FAIL (Intervention Required)"

        normalized = []
        for col in FEATURE_COLUMNS:
            val = float(features[col])
            if col == "academic_attendance":
                norm = val / 10.0
            elif col == "study_habits_hours":
                norm = min(10.0, (val / 8.0) * 10.0)
            elif col == "lifestyle_sleep_hours":
                norm = max(0.0, 10.0 - abs(val - 7.5) * 2.2)
            else:
                norm = val
            normalized.append((col, round(norm, 2)))

        normalized.sort(key=lambda item: item[1])
        weakest = [
            {"key": k, "en": DOMAIN_METADATA[k][0], "hi": DOMAIN_METADATA[k][1], "score_10": s}
            for k, s in normalized
        ]

        return {
            "predicted_score": round(pred, 2),
            "grade": grade,
            "status": status,
            "model_used": self.model_name,
            "model_r2": self.r2,
            "weakest_domains": weakest,
        }
