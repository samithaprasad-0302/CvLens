import joblib
import numpy as np
import re
from scipy.sparse import hstack
import google.generativeai as genai

# 🔑 Configure Gemini once (replace with your key)
genai.configure(api_key="AIzaSyDIYCe2pIs59MWMGJZnkVhgmk_kuA4c4C4")

class ResumeScorer:
    def __init__(self):
        # --- Resume scoring model ---
        self.model = joblib.load("models/resume_model.pkl")
        self.scoring_tfidf_skills = joblib.load("models/tfidf_skills.pkl")
        self.scoring_tfidf_certs = joblib.load("models/tfidf_certs.pkl")
        self.scoring_le_edu = joblib.load("models/label_encoder.pkl")
        self.skill_keywords = joblib.load("models/skill_keywords.pkl")

        # --- Job role model ---
        self.jobrole_model = joblib.load("models/jobrole_model.pkl")
        self.job_tfidf_skills = joblib.load("models/job_tfidf_skills.pkl")
        self.job_tfidf_certs = joblib.load("models/job_tfidf_certs.pkl")
        self.job_le_edu = joblib.load("models/job_label_encoder.pkl")

    def parse_resume_features(self, text):
        text_lower = text.lower().replace(".", "")

        skills_found = [skill for skill in self.skill_keywords if skill in text_lower]
        skills = ", ".join(skills_found)

        # Experience
        experience_match = re.search(r'(\d+)\s*(months?|years?)', text_lower)
        if experience_match:
            val = int(experience_match.group(1))
            unit = experience_match.group(2)
            experience = round(val / 12, 2) if "month" in unit else val
        else:
            experience = 0

        # Education
        if re.search(r'\b(b\.?sc|bachelor|undergraduate)', text_lower):
            education = "BSc"
        elif re.search(r'\bhnd|higher national diploma', text_lower):
            education = "HND"
        elif re.search(r'\bdiploma|national diploma', text_lower):
            education = "Diploma"
        else:
            education = "Unknown"

        # Certifications
        cert_keywords = ["aws", "google", "certificate", "certified", "coursera", "udemy"]
        certs_found = [word for word in cert_keywords if word in text_lower]
        certifications = ", ".join(certs_found) if certs_found else "None"

        # Projects
        project_lines = [line for line in text_lower.split('\n') if "project" in line or "internship" in line]
        projects = len(project_lines)

        return {
            "skills": skills,
            "experience": experience,
            "education": education,
            "certifications": certifications,
            "projects": projects
        }

    def quality_score(self, text):
        features = {
            "has_email": bool(re.search(r'\S+@\S+\.\S+', text)),
            "has_linkedin": 'linkedin.com' in text.lower(),
            "has_github": 'github.com' in text.lower(),
            "has_phone": bool(re.search(r'\+?\d[\d\s\-]{7,}', text)),
            "word_count": len(text.split()),
            "bullet_count": text.count("•") + text.count("- ")
        }

        for section in ['objective', 'skills', 'education', 'experience', 'projects']:
            features[f"has_{section}"] = section in text.lower()

        score = 100
        if not features["has_email"]: score -= 5
        if not features["has_phone"]: score -= 3
        if not features["has_linkedin"]: score -= 5
        if not features["has_github"]: score -= 3
        if features["word_count"] < 200: score -= 5
        if features["bullet_count"] < 5: score -= 3

        missing_sections = sum(1 for s in ['objective', 'skills', 'education', 'experience', 'projects'] if not features[f"has_{s}"])
        score -= missing_sections * 2

        return max(score, 0), features

    def _predict_ml(self, parsed):
        """Predict resume score using scoring model"""
        skills_vec = self.scoring_tfidf_skills.transform([parsed["skills"]])
        certs_vec = self.scoring_tfidf_certs.transform([parsed["certifications"]])
        edu_encoded = self.scoring_le_edu.transform([parsed["education"]]) if parsed["education"] in self.scoring_le_edu.classes_ else [0]
        numeric = np.array([[parsed["experience"], edu_encoded[0], parsed["projects"]]])
        final_vec = hstack([skills_vec, certs_vec, numeric])
        return self.model.predict(final_vec)[0]

    def recommend_job_role(self, parsed):
    # Vectorize input with job role vectorizers
        skills_vec = self.job_tfidf_skills.transform([parsed["skills"]])
        certs_vec = self.job_tfidf_certs.transform([parsed["certifications"]])
        edu_encoded = self.job_le_edu.transform([parsed["education"]]) if parsed["education"] in self.job_le_edu.classes_ else [0]
        numeric = np.array([[parsed["experience"], edu_encoded[0], parsed["projects"], 70]]) 
        final_vec = hstack([skills_vec, certs_vec, numeric])

    # Predict probabilities
        probs = self.jobrole_model.predict_proba(final_vec)[0]

    # Get class labels
        classes = self.jobrole_model.classes_

    # Sort by probability (descending)
        top_indices = np.argsort(probs)[::-1][:3]
        top_roles = [(classes[i], round(probs[i] * 100, 2)) for i in top_indices]

        return top_roles


    def generate_feedback(self, parsed, quality):
        """Generate AI feedback using Gemini"""
        summary = f"""
        Resume Summary:
        - Skills: {parsed['skills']}
        - Experience: {parsed['experience']} years
        - Education: {parsed['education']}
        - Certifications: {parsed['certifications']}
        - Projects: {parsed['projects']}
        - Quality Features: {quality}
        """

        model = genai.GenerativeModel("gemini-1.5-flash")
        prompt = f"""
         You are a resume coach.
        Rewrite the feedback for this resume in simple and easy-to-understand language.
        Avoid technical jargon or long explanations.
        Give 4–6 short and clear feedback points.
        Each point should be 1–2 sentences max and easy for a student to follow.
        Do not number them, do not use bold (**), and do not add intro lines like 'Here’s some feedback'. 

       {summary}
       """


        response = model.generate_content(prompt)

    # Split lines and remove blanks
        feedback_lines = [line.strip() for line in response.text.split("\n") if line.strip()]

    # Remove leading numbers/bullets/stars if Gemini still adds them
        cleaned_feedback = [re.sub(r"^[\d\.\-\*\s]+", "", line) for line in feedback_lines]
        return cleaned_feedback


    def predict(self, resume_text):
        parsed = self.parse_resume_features(resume_text)
        ml_score = self._predict_ml(parsed)
        quality_score, quality_details = self.quality_score(resume_text)
        final_score = round((ml_score * 0.8) + (quality_score * 0.2))

        feedback = self.generate_feedback(parsed, quality_details)
        job_roles = self.recommend_job_role(parsed)

        return {
        "ML Score": round(ml_score, 2),
        "Quality Score": quality_score,
        "Final Score": final_score,
        "Recommended Job Roles": job_roles,  # 🔹 now top 3
        "Feedback": feedback
    }

