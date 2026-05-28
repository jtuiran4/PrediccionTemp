import numpy as np
import joblib
import json
from flask import Flask, request, jsonify, send_from_directory
import os

BASE = os.path.dirname(os.path.abspath(__file__))

app = Flask(__name__, static_folder=os.path.join(BASE, "static"))

# ── Carga de artefactos ───────────────────────────────────────────────────
modelo  = joblib.load(os.path.join(BASE, "modelo", "modelo.pkl"))
scaler  = joblib.load(os.path.join(BASE, "modelo", "scaler.pkl"))

with open(os.path.join(BASE, "modelo", "modelo_info.json")) as f:
    info = json.load(f)

FEATURES          = info["features"]
UMBRAL            = info["umbral"]


def construir_features(year, month, day, hour, irradiance):
    hour_sin      = np.sin(2 * np.pi * hour      / 24)
    hour_cos      = np.cos(2 * np.pi * hour      / 24)
    month_sin     = np.sin(2 * np.pi * month     / 12)
    month_cos     = np.cos(2 * np.pi * month     / 12)
    is_daytime    = 1 if irradiance > 0 else 0
    irr_x_hour    = irradiance * hour_sin

    return np.array([[
        year, day,
        hour_sin, hour_cos,
        month_sin, month_cos,
        irradiance, is_daytime, irr_x_hour
    ]])


@app.after_request
def add_cors(response):
    response.headers["Access-Control-Allow-Origin"] = "*"
    response.headers["Access-Control-Allow-Headers"] = "Content-Type"
    response.headers["Access-Control-Allow-Methods"] = "GET, POST, OPTIONS"
    return response


@app.route("/predict", methods=["POST", "OPTIONS"])
def predict():
    if request.method == "OPTIONS":
        return jsonify({}), 200

    data = request.get_json(force=True)

    required = ["year", "month", "day", "hour", "irradiance"]
    missing = [k for k in required if k not in data]
    if missing:
        return jsonify({"error": f"Faltan campos: {missing}"}), 400

    try:
        year       = int(data["year"])
        month      = int(data["month"])
        day        = int(data["day"])
        hour       = int(data["hour"])
        irradiance = float(data["irradiance"])
    except (ValueError, TypeError) as e:
        return jsonify({"error": f"Tipo de dato invalido: {e}"}), 400

    errores = []
    if not (1 <= month <= 12):
        errores.append("month debe estar entre 1 y 12")
    if not (1 <= day <= 31):
        errores.append("day debe estar entre 1 y 31")
    if not (0 <= hour <= 23):
        errores.append("hour debe estar entre 0 y 23")
    if irradiance < 0:
        errores.append("irradiance no puede ser negativa")
    if errores:
        return jsonify({"error": errores}), 400

    X = construir_features(year, month, day, hour, irradiance)
    X_sc = scaler.transform(X)

    clase     = int(modelo.predict(X_sc)[0])
    probs     = modelo.predict_proba(X_sc)[0]
    prob_baja = round(float(probs[0]), 4)
    prob_alta = round(float(probs[1]), 4)

    return jsonify({
        "prediccion": {
            "clase":       clase,
            "etiqueta":    "Alta" if clase == 1 else "Baja",
            "umbral_C":    round(UMBRAL, 2),
            "prob_baja":   prob_baja,
            "prob_alta":   prob_alta
        },
        "input": {
            "year": year, "month": month, "day": day,
            "hour": hour, "irradiance": irradiance
        }
    })


@app.route("/metrics", methods=["GET"])
def metrics():
    return jsonify({
        "modelo":   "Regresion Logistica Binaria",
        "features": FEATURES,
        "umbral_clasificacion_C": round(UMBRAL, 2),
        "metricas":         info["metricas"],
        "confusion_matrix": info["confusion_matrix"],
        "n_test":           info["n_test"]
    })


@app.route("/graficas/<path:filename>", methods=["GET"])
def serve_grafica(filename):
    return send_from_directory(os.path.join(BASE, "graficas"), filename)


@app.route("/", methods=["GET"])
def index():
    return send_from_directory("static", "index.html")


if __name__ == "__main__":
    print("API iniciada en http://localhost:5000")
    print("  POST /predict    -> prediccion de temperatura")
    print("  GET  /metrics    -> metricas del modelo")
    print("  GET  /graficas/<f> -> sirve imagen PNG")
    app.run(debug=False, port=5000)
