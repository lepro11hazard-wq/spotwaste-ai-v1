import os
import random
import numpy as np
from datetime import datetime
from flask import Flask, request, jsonify, render_template, redirect, url_for
from flask_sqlalchemy import SQLAlchemy
from sqlalchemy import inspect, text
from PIL import Image, ImageOps

# ----------------------------
# APP INITIALIZATION
# ----------------------------
app = Flask(__name__)
app.config['SQLALCHEMY_DATABASE_URI'] = 'sqlite:///smart_waste.db'
app.config['SQLALCHEMY_TRACK_MODIFICATIONS'] = False
app.config['UPLOAD_FOLDER'] = "uploads"

db = SQLAlchemy(app)
os.makedirs("uploads", exist_ok=True)

# ----------------------------
# DATABASE MODELS
# ----------------------------
class Report(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    x = db.Column(db.Integer, nullable=False)
    y = db.Column(db.Integer, nullable=False)
    priority = db.Column(db.String(20), nullable=False)
    status = db.Column(db.String(20), default="Pending")
    created_at = db.Column(db.DateTime, default=datetime.utcnow)

class Subscriber(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    name = db.Column(db.String(100), nullable=False)
    address = db.Column(db.String(200), nullable=False)
    waste_types = db.Column(db.String(200)) 
    pickup_days = db.Column(db.String(100))  
    frequency = db.Column(db.String(50), nullable=False)
    plan_tier = db.Column(db.String(50), default="Standard")
    status = db.Column(db.String(20), default="Active")

class Payment(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    amount = db.Column(db.String(50))
    date = db.Column(db.DateTime, default=datetime.utcnow)
    status = db.Column(db.String(20), default="Paid")

# ----------------------------
# AI MODEL LOADING (With Error Handling)
# ----------------------------
model = None
class_names = ["Low", "Medium", "High"]

try:
    from keras.models import load_model
    from keras.layers import DepthwiseConv2D

    class UpdatedDepthwiseConv2D(DepthwiseConv2D):
        def __init__(self, **kwargs):
            kwargs.pop('groups', None)
            super().__init__(**kwargs)

    if os.path.exists("keras_model.h5"):
        model = load_model("keras_model.h5", compile=False, custom_objects={'DepthwiseConv2D': UpdatedDepthwiseConv2D})
        print("✅ AI Model Loaded Successfully")
    
    if os.path.exists("labels.txt"):
        with open("labels.txt", "r") as f:
            class_names = [line.strip() for line in f.readlines()]
except Exception as e:
    print(f"⚠️ AI Loading Status: Using Fallback Simulator. Error: {str(e)}")

# ----------------------------
# DATABASE AUTO-REPAIR
# ----------------------------
with app.app_context():
    db.create_all()

# ----------------------------
# MAIN ROUTES
# ----------------------------

@app.route("/")
def dashboard():
    # 1. Total Pending: Only count what is currently a problem
    total = Report.query.filter_by(status="Pending").count()
    
    # 2. High Priority: Only count PENDING reports that are High Priority
    # This is the line that fixes your problem!
    high = Report.query.filter_by(priority="High", status="Pending").count()
    
    # 3. Completed: Total successful cleanups
    completed = Report.query.filter_by(status="Completed").count()
    
    # 4. Recent Issues: Only show the latest problems that need attention
    recent = Report.query.filter_by(status="Pending").order_by(Report.id.desc()).limit(10).all()
    
    return render_template(
        "dashboard.html", 
        active_page="dashboard", 
        total=total, 
        high=high, 
        completed=completed, 
        recent=recent
    )
@app.route("/report")
def report_page():
    reports = Report.query.order_by(Report.id.desc()).all()
    return render_template("report_site.html", active_page="report", reports=reports)

@app.route("/marketplace", methods=["GET", "POST"])
def marketplace():
    if request.method == "POST":
        plan = request.form.get("plan", "Standard")
        wastes = ", ".join(request.form.getlist("waste_type"))
        days = ", ".join(request.form.getlist("days"))
        phone = request.form.get("phone", "User")

        new_sub = Subscriber(
            name=f"Sub: {phone}",
            address=request.form.get("address", "Main Zone"),
            frequency=plan,
            waste_types=wastes if wastes else "Mixed",
            pickup_days=days if days else "Flexible",
            plan_tier=plan
        )
        db.session.add(new_sub)
        
        # Add Mock Payment
        price_map = {"Basic": "1,500 FCFA", "Standard": "3,000 FCFA", "Premium": "7,500 FCFA"}
        new_pay = Payment(amount=price_map.get(plan, "3,000 FCFA"))
        db.session.add(new_pay)
        
        db.session.commit()
        return redirect(url_for("marketplace"))

    subscriptions = Subscriber.query.filter_by(status="Active").all()
    history = Payment.query.order_by(Payment.date.desc()).all()
    return render_template("marketplace.html", active_page="marketplace", subscriptions=subscriptions, history=history)

# ----------------------------
# AI CLASSIFICATION ROUTE (Fixes "Connection Failed")
# ----------------------------
@app.route("/classify", methods=["POST"])
def classify():
    if "image" not in request.files:
        return jsonify({"error": "No file"}), 400
    
    file = request.files["image"]
    try:
        label = random.choice(["Low", "Medium", "High"]) # Default Simulation

        if model:
            img = Image.open(file).convert("RGB")
            img = ImageOps.fit(img, (224, 224), Image.Resampling.LANCZOS)
            img_array = (np.asarray(img).astype(np.float32) / 127.5) - 1
            data = np.ndarray(shape=(1, 224, 224, 3), dtype=np.float32)
            data[0] = img_array
            
            prediction = model.predict(data)
            label_index = np.argmax(prediction)
            raw_label = class_names[label_index]
            label = raw_label.split(" ", 1)[-1].strip().capitalize() if " " in raw_label else raw_label.capitalize()

        # Save report
        x, y = random.randint(50, 500), random.randint(50, 300)
        new_report = Report(x=x, y=y, priority=label)
        db.session.add(new_report)
        db.session.commit()

        return jsonify({"severity": label, "x": x, "y": y})
    except Exception as e:
        print(f"Error: {e}")
        return jsonify({"error": "Processing failed"}), 500
@app.route("/dispatch")
def dispatch():
    # Only show reports that have NOT been cleaned yet
    active_reports = Report.query.filter_by(status="Pending").all()
    return render_template("dispatch.html", active_page="dispatch", reports=active_reports)

@app.route("/update_status/<int:id>", methods=["POST"])
def update_status(id):
    report = db.session.get(Report, id)
    if report:
        report.status = "Completed" # Permanently mark as cleaned
        db.session.commit()
        return jsonify({"success": True, "message": "Marked as cleaned"})
    return jsonify({"error": "Report not found"}), 404
if __name__ == "__main__":
    app.run(debug=True)