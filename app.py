from flask import Flask, request, jsonify, render_template, redirect, url_for, session, flash
from ResumeScorer import ResumeScorer
import PyPDF2
from pymongo import MongoClient
from werkzeug.security import generate_password_hash, check_password_hash
from bson import ObjectId
import re
from datetime import datetime
import json
from flask import send_file
from reportlab.lib.pagesizes import letter
from reportlab.pdfgen import canvas
from fpdf import FPDF
from io import BytesIO




app = Flask(__name__)
app.config['MAX_CONTENT_LENGTH'] = 50 * 1024 * 1024  
app.secret_key = "supersecretkey" 
scorer = ResumeScorer()

# --- MongoDB Setup ---
client = MongoClient("mongodb://localhost:27017/")  
db = client["cv_lens_db"]
users_collection = db["users"]
resume_collection = db["resume"]
results_collection = db["results"]
feedback_collection = db["feedback"]
recommended_roles_collection = db["recommended_roles"]

# --- PDF Text Extractor ---
def extract_text_from_pdf(file):
    try:
        pdf_reader = PyPDF2.PdfReader(file)
        text = ""
        for page in pdf_reader.pages:
            text += page.extract_text() or ""
        return text
    except Exception as e:
        print(f"Error extracting text from PDF: {e}")
        return ""

# --- API Endpoint ---
@app.route('/predict', methods=['POST'])
def predict_resume():
    data = request.json
    resume_text = data.get('resume_text', '')

    if not resume_text:
        return jsonify({"error": "No resume_text provided"}), 400

    result = scorer.predict(resume_text)
    return jsonify(result)

# --- Home Page ---
@app.route('/')
def index():
    user = None
    if "user" in session:
        user = users_collection.find_one({"email": session["user"]})
    return render_template("index.html", user=user)


# --- Auth Page (Login / Signup) ---
@app.route('/auth')
def auth():
    return render_template("auth.html")

# --- Signup Handler ---
@app.route('/signup', methods=['POST'])
def signup():
    username = request.form.get("username").strip()
    email = request.form.get("email").strip().lower()
    phone = request.form.get("phone").strip()
    password = request.form.get("pswd").strip()

    # --- Basic Validations ---
    if not username or not email or not phone or not password:
        flash("⚠️ All fields are required.")
        return redirect(url_for("auth"))

    # Email validation
    email_pattern = r'^[\w\.-]+@[\w\.-]+\.\w+$'
    if not re.match(email_pattern, email):
        flash("⚠️ Invalid email format.")
        return redirect(url_for("auth"))

    # Phone validation (10 digits)
    if not phone.isdigit() or len(phone) < 10:
        flash("⚠️ Enter a valid phone number.")
        return redirect(url_for("auth"))

    # Password validation
    if len(password) < 6:
        flash("⚠️ Password must be at least 6 characters.")
        return redirect(url_for("auth"))

    # Check if email already exists
    if users_collection.find_one({"email": email}):
        flash("❌ Email already registered. Please login.")
        return redirect(url_for("auth"))

    # Store user
    hashed_pw = generate_password_hash(password)
    users_collection.insert_one({
        "username": username,
        "email": email,
        "phone": phone,
        "password": hashed_pw
    })

    flash("✅ Registration successful! Please login.")
    return redirect(url_for("auth"))

# --- Login Handler ---
@app.route('/login', methods=['POST'])
def login():
    email = request.form.get("email").strip().lower()
    password = request.form.get("pswd").strip()

    # Case 1: Empty fields
    if not email or not password:
        flash("⚠️ Email and password are required.")
        return redirect(url_for("auth"))

    # Case 2: Check if user exists
    user = users_collection.find_one({"email": email})
    if not user:
        flash("❌ Account not found. Please sign up first.")
        return redirect(url_for("auth"))

    # Case 3: Check password
    if check_password_hash(user["password"], password):
        session["user"] = user["email"]
        flash("✅ Login successful!")
        return redirect(url_for("index"))
    else:
        flash("❌ Invalid password. Please try again.")
        return redirect(url_for("auth"))


# --- Logout ---
@app.route('/logout')
def logout():
    session.pop("user", None)
    flash("✅ Logged out successfully.")
    return redirect(url_for("index"))

# --- Profile Page ---
@app.route('/profile')
def profile():
    if "user" not in session:   # Check if logged in
        flash("⚠️ Please login first.")
        return redirect(url_for("auth"))

    # Fetch full user document
    user = users_collection.find_one({"email": session["user"]})
    if not user:
        flash("⚠️ User not found. Please login again.")
        session.pop("user", None)
        return redirect(url_for("auth"))

    return render_template("profile.html", user=user)




# --- Analyze Resume ---
@app.route('/analyze', methods=['POST'])
def analyze():
    print("Form data:", request.form)   # Debug: Print form data
    print("Files:", request.files)      # Debug: Print files data

    resume_text = None

    # ✅ Check if PDF file uploaded
    file = request.files.get("resume_file")
    if file and file.filename:
        print(f"Received file: {file.filename}")  # Debug
        if file.filename.lower().endswith('.pdf'):
            resume_text = extract_text_from_pdf(file)
            if not resume_text:
                return "❌ Failed to extract text from PDF!", 400
        else:
            return "❌ Invalid file format! Please upload a PDF.", 400

    # ✅ Otherwise, check for pasted text
    elif "resume_text" in request.form:
        resume_text = request.form.get("resume_text", "").strip()
        if not resume_text:
            return "❌ No resume text provided!", 400

    # ✅ If neither was given
    if resume_text is None:
        return "❌ No resume text or file provided!", 400

    # Run scoring model
    result = scorer.predict(resume_text)
    return render_template("result.html", result=result)
@app.route('/update_profile', methods=['POST'])
def update_profile():
    if "user" not in session:
        flash("⚠️ Please login first.")
        return redirect(url_for("auth"))

    email = session["user"]
    username = request.form.get("username")
    new_email = request.form.get("email")
    phone = request.form.get("phone")
    password = request.form.get("password")

    update_data = {
        "username": username,
        "email": new_email,
        "phone": phone
    }

    # ✅ Only update password if entered
    if password.strip():
        update_data["password"] = generate_password_hash(password)

    # Update in DB
    users_collection.update_one({"email": email}, {"$set": update_data})

    # If email changed, update session
    session["user"] = new_email

    flash("✅ Profile updated successfully!")
    return redirect(url_for("profile"))

@app.route('/save_result', methods=['POST'])
def save_result():
    if "user" not in session:
        flash("⚠️ Please login to save your result.")
        return redirect(url_for("auth"))

    email = session["user"]
    user = users_collection.find_one({"email": email})
    if not user:
        flash("⚠️ User not found. Please login again.")
        session.pop("user", None)
        return redirect(url_for("auth"))

    result_data = request.form.get("result")
    if not result_data:
        flash("❌ No result to save.")
        return redirect(url_for("index"))

    try:
        result_obj = json.loads(result_data)
    except Exception:
        flash("❌ Failed to parse result JSON.")
        return redirect(url_for("index"))

    # 1️⃣ Insert into resume collection
    resume_doc = {
        "user_id": str(user["_id"]),
        "upload_date": datetime.utcnow(),
        "status": "analyzed"
    }
    resume_id = resume_collection.insert_one(resume_doc).inserted_id

    # 2️⃣ Insert into results collection
    result_doc = {
        "resume_id": str(resume_id),
        "user_id": str(user["_id"]),
        "final_score": result_obj["Final Score"],
        "created_at": datetime.utcnow()
    }
    result_id = results_collection.insert_one(result_doc).inserted_id

    # 3️⃣ Save ALL feedback points in ONE feedback document
    feedback_collection.insert_one({
        "result_id": str(result_id),
        "user_id": str(user["_id"]),
        "resume_id": str(resume_id),
        "feedback_list": result_obj.get("Feedback", [])  # array of strings
    })

    # 4️⃣ Save recommended roles separately
    for role, prob in result_obj.get("Recommended Job Roles", []):
        recommended_roles_collection.insert_one({
            "result_id": str(result_id),
            "user_id": str(user["_id"]),
            "resume_id": str(resume_id),
            "role_name": role,
            "probability": prob
        })

    # 5️⃣ Keep old system working
    users_collection.update_one(
        {"email": email},
        {"$push": {"saved_results": {
            "result": result_obj,
            "created_at": datetime.utcnow()
        }}}
    )

    flash("✅ Result saved successfully!")
    return redirect(url_for("profile"))


@app.route('/download_result/<int:index>')
def download_result(index):
    email = session.get("user")
    if not email:
        flash("⚠️ Please login first.", "error")
        return redirect(url_for("auth"))

    user = users_collection.find_one({"email": email})
    if not user or "saved_results" not in user or index >= len(user["saved_results"]):
        flash("❌ Result not found.", "error")
        return redirect(url_for("profile"))

    result = user["saved_results"][index]["result"]

    pdf = FPDF()
    pdf.add_page()
    pdf.set_font("Arial", 'B', 16)

    pdf.cell(0, 10, "CV Lens - Resume Evaluation Report", ln=True, align="C")
    pdf.ln(10)

    pdf.set_font("Arial", '', 12)
    pdf.cell(0, 10, f"Final Score: {result['Final Score']}", ln=True)
    pdf.ln(5)

    pdf.set_font("Arial", 'B', 12)
    pdf.cell(0, 10, "Top Recommended Job Roles:", ln=True)
    pdf.set_font("Arial", '', 12)
    for role, prob in result["Recommended Job Roles"]:
        pdf.cell(0, 10, f"- {role}: {prob}%", ln=True)
    pdf.ln(5)

    pdf.set_font("Arial", 'B', 12)
    pdf.cell(0, 10, "Personalized Feedback:", ln=True)
    pdf.set_font("Arial", '', 12)
    for i, feedback in enumerate(result["Feedback"], 1):
        pdf.multi_cell(0, 10, f"{i}. {feedback}")
        pdf.ln(1)

    # ✅ Fix: output as string, then wrap in BytesIO
    pdf_bytes = pdf.output(dest="S").encode("latin1")
    buffer = BytesIO(pdf_bytes)

    return send_file(buffer, as_attachment=True,
                     download_name="cv_result.pdf",
                     mimetype="application/pdf")
@app.route('/delete_result/<int:index>')
def delete_result(index):
    if "user" not in session:
        flash("⚠️ Please login first.")
        return redirect(url_for("auth"))

    email = session["user"]
    user = users_collection.find_one({"email": email})

    if not user or "saved_results" not in user or index >= len(user["saved_results"]):
        flash("❌ Invalid result index.")
        return redirect(url_for("profile"))

    # Remove result at index
    users_collection.update_one(
        {"email": email},
        {"$unset": {f"saved_results.{index}": 1}}
    )
    users_collection.update_one(
        {"email": email},
        {"$pull": {"saved_results": None}}
    )

    flash("✅ Result deleted successfully!")
    return redirect(url_for("profile"))

@app.route('/admin-login', methods=['GET', 'POST'])
def admin_login():
    if request.method == 'POST':
        email = request.form.get("email").strip().lower()
        password = request.form.get("password").strip()

        user = users_collection.find_one({"email": email, "role": "admin"})
        if user and check_password_hash(user["password"], password):
            session["user"] = user["email"]
            flash("✅ Admin login successful!")
            return redirect(url_for("admin_dashboard"))
        else:
            flash("❌ Invalid admin credentials.")
            return redirect(url_for("admin_login"))

    return render_template("admin_login.html")

@app.route('/admin-dashboard')
def admin_dashboard():
    if "user" not in session:
        flash("⚠️ Please login first.")
        return redirect(url_for("auth"))

    # ✅ Check if logged-in user is admin
    user = users_collection.find_one({"email": session["user"]})
    if not user or user.get("role") != "admin":
        flash("❌ Unauthorized access!")
        return redirect(url_for("index"))

    # ✅ Fetch all users except admin
    all_users = list(users_collection.find(
        {"role": {"$ne": "admin"}},
        {"password": 0} 
    ))

    return render_template("admin_dashboard.html", users=all_users)


@app.route('/delete_user/<user_id>', methods=['POST'])
def delete_user(user_id):
    if "user" not in session:
        flash("⚠️ Please login first.")
        return redirect(url_for("auth"))

    current_user = users_collection.find_one({"email": session["user"]})
    if not current_user or current_user.get("role") != "admin":
        flash("❌ Unauthorized access!")
        return redirect(url_for("index"))

    users_collection.delete_one({"_id": ObjectId(user_id)})
    flash("✅ User deleted successfully.")
    return redirect(url_for("admin_dashboard"))


# --- Run App ---
if __name__ == '__main__':
    app.run(debug=True)
from bson import ObjectId


