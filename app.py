
from flask import Flask, request, jsonify, send_file
import pandas as pd
import joblib
import json
from pathlib import Path

app = Flask(__name__)

BASE_DIR = Path(__file__).resolve().parent

MODEL_PATH = BASE_DIR / "model_prediksi_harga_rumah.pkl"
METADATA_PATH = BASE_DIR / "metadata.json"
HTML_PATH = BASE_DIR / "index.html"

model = joblib.load(MODEL_PATH)

with open(METADATA_PATH, "r", encoding="utf-8") as file:
    metadata = json.load(file)

numeric_defaults = metadata["numeric_defaults"]
categorical_defaults = metadata["categorical_defaults"]
feature_names = metadata["feature_names"]
best_model = metadata.get("best_model", "Machine Learning")


@app.route("/", methods=["GET"])
def home():
    return send_file(HTML_PATH)


@app.route("/predict", methods=["POST"])
def predict():
    try:
        data = request.get_json(silent=True)

        if not isinstance(data, dict):
            return jsonify({
                "success": False,
                "message": "Data yang dikirim tidak valid."
            }), 400

        input_fields = [
            "OverallQual",
            "GrLivArea",
            "GarageCars",
            "TotalBsmtSF",
            "YearBuilt",
            "FullBath",
            "BedroomAbvGr",
            "LotArea"
        ]

        input_data = {}
        input_data.update(numeric_defaults)
        input_data.update(categorical_defaults)

        for field in input_fields:
            if field not in data or data[field] == "":
                return jsonify({
                    "success": False,
                    "message": f"Data {field} belum diisi."
                }), 400

            try:
                input_data[field] = float(data[field])
            except (ValueError, TypeError):
                return jsonify({
                    "success": False,
                    "message": f"Data {field} harus berupa angka."
                }), 400

        input_df = pd.DataFrame(
            [[input_data[column] for column in feature_names]],
            columns=feature_names
        )

        prediction = float(model.predict(input_df)[0])

        return jsonify({
            "success": True,
            "prediction": round(prediction, 2),
            "formatted": "Rp {:,.0f}".format(prediction).replace(",", "."),
            "model": best_model
        })

    except Exception as error:
        return jsonify({
            "success": False,
            "message": str(error)
        }), 500


if __name__ == "__main__":
    print("Alamat Flask:", app.url_map)
    app.run(host="127.0.0.1", port=5000, debug=True)
