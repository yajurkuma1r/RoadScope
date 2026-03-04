from flask import Flask, render_template, request, redirect, url_for, jsonify, send_file
from flask_sqlalchemy import SQLAlchemy
from flask_login import LoginManager, UserMixin, login_user, login_required, logout_user, current_user
import cv2
import numpy as np
import requests
import io

from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle
from reportlab.lib import colors
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.lib.units import inch

app = Flask(__name__)
app.config['SECRET_KEY'] = 'supersecretkey'
app.config['SQLALCHEMY_DATABASE_URI'] = 'sqlite:///database.db'
app.config['SQLALCHEMY_TRACK_MODIFICATIONS'] = False

db = SQLAlchemy(app)

login_manager = LoginManager()
login_manager.init_app(app)
login_manager.login_view = "login"

# ================= DATABASE =================

class User(UserMixin, db.Model):
    id = db.Column(db.Integer, primary_key=True)
    username = db.Column(db.String(100), unique=True)
    password = db.Column(db.String(100))


class Analysis(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    user_id = db.Column(db.Integer, db.ForeignKey('user.id'))
    image_name = db.Column(db.String(200))
    rqi = db.Column(db.Float)
    avg_speed = db.Column(db.Float)
    vehicles = db.Column(db.Integer)
    accidents = db.Column(db.Integer)
    condition = db.Column(db.String(50))


@login_manager.user_loader
def load_user(user_id):
    return User.query.get(int(user_id))

# ================= AUTH =================

@app.route('/')
@login_required
def home():
    return render_template("index.html")


@app.route('/register', methods=['GET','POST'])
def register():
    if request.method == 'POST':
        username = request.form.get("username")
        password = request.form.get("password")

        if User.query.filter_by(username=username).first():
            return "Username already exists"

        user = User(username=username, password=password)
        db.session.add(user)
        db.session.commit()
        return redirect(url_for('login'))

    return render_template("register.html")


@app.route('/login', methods=['GET','POST'])
def login():
    if request.method == 'POST':
        username = request.form.get("username")
        password = request.form.get("password")

        user = User.query.filter_by(username=username).first()

        if user and user.password == password:
            login_user(user)
            return redirect(url_for('home'))

        return "Invalid credentials"

    return render_template("login.html")


@app.route('/logout')
@login_required
def logout():
    logout_user()
    return redirect(url_for('login'))

# ================= HISTORY =================

@app.route('/history')
@login_required
def history():

    user_records = Analysis.query.filter_by(user_id=current_user.id).all()

    results = []
    for record in user_records:
        results.append({
            "Image Name": record.image_name,
            "RQI": record.rqi,
            "Average Speed": record.avg_speed,
            "Vehicles Per Day": record.vehicles,
            "Predicted Accidents": record.accidents,
            "Condition": record.condition
        })

    return render_template("history.html", results=results)

# ================= MODEL =================

def classify_condition(rqi):
    if rqi >= 0.75:
        return "Good"
    elif rqi >= 0.40:
        return "Moderate"
    else:
        return "Poor"


def run_analysis(img, name):

    if img is None:
        return None

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    laplacian_var = cv2.Laplacian(gray, cv2.CV_64F).var()

    rqi_raw = laplacian_var / 8000
    rqi = round(max(0, min(rqi_raw, 1)), 2)

    condition = classify_condition(rqi)

    avg_speed = round(20 + (rqi * 40), 2)
    vehicles = int(500 + (rqi * 1500))
    accidents = int((1 - rqi) * 50)

    new_analysis = Analysis(
        user_id=current_user.id,
        image_name=name,
        rqi=rqi,
        avg_speed=avg_speed,
        vehicles=vehicles,
        accidents=accidents,
        condition=condition
    )

    db.session.add(new_analysis)
    db.session.commit()

    return {
        "Image Name": name,
        "RQI": rqi,
        "Average Speed": avg_speed,
        "Vehicles Per Day": vehicles,
        "Predicted Accidents": accidents,
        "Condition": condition
    }

# ================= MULTI LOCATION =================

@app.route('/analyze-map-multiple', methods=['POST'])
@login_required
def analyze_map_multiple():

    data = request.get_json()
    locations = data.get("locations", [])
    results = []

    for loc in locations:

        lat = float(loc["lat"])
        lng = float(loc["lng"])

        # 🔥 IMPORTANT FIX — USE NAME FROM FRONTEND
        name = loc.get("name", f"Location ({round(lat,3)}, {round(lng,3)})")

        try:
            tile_url = (
                "https://server.arcgisonline.com/ArcGIS/rest/services/"
                "World_Imagery/MapServer/export?"
                f"bbox={lng-0.0005},{lat-0.0005},{lng+0.0005},{lat+0.0005}"
                "&bboxSR=4326&size=512,512&format=png&f=image"
            )

            response = requests.get(tile_url, timeout=5)

            if response.status_code == 200:
                image_array = np.frombuffer(response.content, np.uint8)
                img = cv2.imdecode(image_array, cv2.IMREAD_COLOR)

                result = run_analysis(img, name)

                if result:
                    results.append(result)
                    continue

        except:
            pass

        # fallback model (still saves correct name)
        rqi = round(abs((lat + lng) % 1), 2)
        condition = classify_condition(rqi)

        avg_speed = round(20 + (rqi * 40), 2)
        vehicles = int(500 + (rqi * 1500))
        accidents = int((1 - rqi) * 50)

        new_analysis = Analysis(
            user_id=current_user.id,
            image_name=name,
            rqi=rqi,
            avg_speed=avg_speed,
            vehicles=vehicles,
            accidents=accidents,
            condition=condition
        )

        db.session.add(new_analysis)
        db.session.commit()

        results.append({
            "Image Name": name,
            "RQI": rqi,
            "Average Speed": avg_speed,
            "Vehicles Per Day": vehicles,
            "Predicted Accidents": accidents,
            "Condition": condition
        })

    return jsonify({"Results": results})

# ================= PDF DOWNLOAD =================

@app.route('/download-pdf', methods=['POST'])
@login_required
def download_pdf():

    data = request.get_json()
    results = data.get("results", [])

    buffer = io.BytesIO()
    doc = SimpleDocTemplate(buffer)

    elements = []
    styles = getSampleStyleSheet()

    elements.append(Paragraph("Road Quality Analysis Report", styles["Title"]))
    elements.append(Spacer(1, 0.5 * inch))

    table_data = [["Location", "RQI", "Condition", "Speed", "Vehicles", "Accidents"]]

    for r in results:
        table_data.append([
            r["Image Name"],
            str(r["RQI"]),
            r["Condition"],
            str(r["Average Speed"]),
            str(r["Vehicles Per Day"]),
            str(r["Predicted Accidents"])
        ])

    table = Table(table_data)
    table.setStyle(TableStyle([
        ('BACKGROUND', (0,0), (-1,0), colors.lightblue),
        ('GRID', (0,0), (-1,-1), 1, colors.grey),
        ('ALIGN',(1,1),(-1,-1),'CENTER')
    ]))

    elements.append(table)
    doc.build(elements)

    buffer.seek(0)

    return send_file(
        buffer,
        as_attachment=True,
        download_name="road_analysis_report.pdf",
        mimetype='application/pdf'
    )

# ================= RUN =================

if __name__ == "__main__":
    with app.app_context():
        db.create_all()
    app.run(debug=True)