"""
=========================================================
CyberShield AI
Flask Application
=========================================================
"""

import os

from flask import (
    Flask,
    render_template,
    request,
    redirect,
    url_for,
    flash,
    send_file,
)

from predictor import CyberShieldPredictor
from threat_engine import ThreatEngine
from config import UPLOAD_DIR

# =========================================================
# Flask App
# =========================================================

app = Flask(__name__)

app.secret_key = "cybershield_secret_key"

os.makedirs(UPLOAD_DIR, exist_ok=True)

predictor = CyberShieldPredictor()

threat_engine = ThreatEngine()

latest_prediction_file = None

# =========================================================
# Home
# =========================================================

@app.route("/")
def home():

    return render_template("home.html")


# =========================================================
# Upload Dataset
# =========================================================

@app.route("/predict", methods=["POST"])
def predict():

    global latest_prediction_file

    if "dataset" not in request.files:

        flash("Please upload a CSV file.")

        return redirect(url_for("home"))

    file = request.files["dataset"]

    if file.filename == "":

        flash("No file selected.")

        return redirect(url_for("home"))

    if not file.filename.lower().endswith(".csv"):

        flash("Only CSV files are allowed.")

        return redirect(url_for("home"))

    filepath = os.path.join(
        UPLOAD_DIR,
        file.filename
    )

    file.save(filepath)

    # -----------------------------
    # Prediction
    # -----------------------------

    dataframe = predictor.load_dataset(filepath)

    result_df = predictor.predict(dataframe)

    summary = predictor.generate_summary(result_df)

    latest_prediction_file = predictor.save_prediction(result_df)

    # -----------------------------
    # Threat Intelligence
    # -----------------------------

    attack_counts = summary["Attack Distribution"]

    threat_summary = threat_engine.summarize(
        attack_counts
    )

    dashboard = threat_engine.dashboard_summary(

        result_df["Predicted Attack"]

    )

    preview = result_df.head(20).to_html(
        classes="table table-striped table-bordered",
        index=False
    )

    return render_template(

        "result.html",

        summary=summary,

        threat_summary=threat_summary,

        dashboard=dashboard,

        preview_table=preview,

    )


# =========================================================
# Download Prediction
# =========================================================

@app.route("/download")
def download():

    global latest_prediction_file

    if latest_prediction_file is None:

        flash("No prediction available.")

        return redirect(url_for("home"))

    return send_file(

        latest_prediction_file,

        as_attachment=True

    )


# =========================================================
# About
# =========================================================

@app.route("/about")
def about():

    return render_template("about.html")


# =========================================================
# Contact
# =========================================================

@app.route("/contact")
def contact():

    return render_template("contact.html")


# =========================================================
# Error Pages
# =========================================================

@app.errorhandler(404)
def page_not_found(error):

    return render_template(
        "404.html"
    ), 404


@app.errorhandler(500)
def internal_server(error):

    return render_template(
        "500.html"
    ), 500


# =========================================================
# Run
# =========================================================

if __name__ == "__main__":

    app.run(

        debug=True,

        host="0.0.0.0",

        port=5000

    )