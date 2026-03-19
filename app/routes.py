from flask import Blueprint, render_template, request, session
import pandas as pd
import os
from app.services.data_service import load_dataset, prepare_data
from app.services.causal_service import train_s_learner, compute_uplift
main = Blueprint("main", __name__)

UPLOAD_FOLDER = "data/tmp"
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

@main.route("/")
def home():
    return render_template("home.html")

@main.route("/upload", methods=["GET", "POST"])
def upload():
    if request.method == "POST":
        file = request.files["file"]

        if file:
            filepath = os.path.join(UPLOAD_FOLDER, file.filename)
            file.save(filepath)
            session["data_path"] = filepath

            df = load_dataset(filepath)

            columns = df.columns.tolist()
            preview = df.head().to_html()

            return render_template(
                "upload.html",
                columns=columns,
                preview=preview
            )

    return render_template("upload.html")

@main.route("/config")
def config():
    filepath = session.get("data_path")

    if not filepath:
        return "No dataset uploaded", 400

    df = load_dataset(filepath)
    columns = df.columns.tolist()
    print(df.columns)
    return render_template("config.html", columns=columns)

@main.route("/results", methods=["GET", "POST"])
def results():
    if request.method == "POST":
        filepath = session.get("data_path")
        treatment = request.form.get("treatment")
        outcome = request.form.get("outcome")
        features = request.form.getlist("features")

        try:
            data = prepare_data(filepath, treatment, outcome, features)

            X = data["X"]
            T = data["T"]
            Y = data["Y"]

            model = train_s_learner(data)

            uplift_score = compute_uplift(model, X)

            return render_template(
                "results.html",
                message="Model trained successfully",
                n_rows=len(X),
                uplift_score=round(uplift_score, 4)
            )

        except Exception as e:
            return f"Error: {str(e)}", 400

    return render_template("results.html")