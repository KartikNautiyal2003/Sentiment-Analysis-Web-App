from flask import Flask, request, jsonify, send_file, render_template
import re
from io import BytesIO
from flask_cors import CORS

from nltk.corpus import stopwords
from nltk.stem.porter import PorterStemmer
import matplotlib
# CRITICAL: Stops Matplotlib from opening GUI windows and crashing the Flask thread
matplotlib.use('Agg') 
import matplotlib.pyplot as plt
import pandas as pd
import pickle
import base64

STOPWORDS = set(stopwords.words("english"))

app = Flask(__name__)
CORS(app)

@app.route("/test", methods=["GET"])
def test():
    return "Test request received successfully. Service is running."


@app.route("/", methods=["GET", "POST"])
def home():
    return render_template("landing.html")


@app.route("/predict", methods=["POST"])
def predict():
    # Load your trained models
    predictor = pickle.load(open(r"Models/model_rf.pkl", "rb"))
    scaler = pickle.load(open(r"Models/scaler.pkl", "rb"))
    cv = pickle.load(open(r"Models/countVectorizer.pkl", "rb"))
    
    try:
        # 1. Handle Bulk CSV Processing
        if "file" in request.files:
            file = request.files["file"]
            if file.filename == '':
                return jsonify({"error": "No file selected"})
                
            data = pd.read_csv(file)

            # Generate predictions and the pie chart
            predictions_csv, graph_buffer = bulk_prediction(predictor, scaler, cv, data)

            # Convert the pie chart image bytes to a safe Base64 string for JavaScript
            graph_base64 = base64.b64encode(graph_buffer.getbuffer()).decode("ascii")

            # Create response matching standard web fetch headers
            response = send_file(
                predictions_csv,
                mimetype="text/csv",
                as_attachment=True,
                download_name="Predictions.csv",
            )

            # Expose custom headers so your landing.html JavaScript can read them
            response.headers["X-Graph-Exists"] = "true"
            response.headers["Access-Control-Expose-Headers"] = "X-Graph-Exists, X-Graph-Data"
            response.headers["X-Graph-Data"] = graph_base64

            return response

        # 2. Handle Single Text Processing
        else:
            text_input = ""
            if request.is_json and "text" in request.json:
                text_input = request.json["text"]
            elif "text" in request.form:
                text_input = request.form["text"]
            else:
                return jsonify({"error": "No text field found."})

            predicted_sentiment = single_prediction(predictor, scaler, cv, text_input)
            return jsonify({"prediction": predicted_sentiment})

    except Exception as e:
        print(f"Server Error Exception: {str(e)}") # Prints error to terminal for visibility
        return jsonify({"error": str(e)}), 500


def single_prediction(predictor, scaler, cv, text_input):
    corpus = []
    stemmer = PorterStemmer()
    review = re.sub("[^a-zA-Z]", " ", str(text_input))
    review = review.lower().split()
    review = [stemmer.stem(word) for word in review if not word in STOPWORDS]
    review = " ".join(review)
    corpus.append(review)
    
    X_prediction = cv.transform(corpus).toarray()
    X_prediction_scl = scaler.transform(X_prediction)
    y_predictions = predictor.predict_proba(X_prediction_scl)
    y_predictions = y_predictions.argmax(axis=1)[0]

    return "Positive" if y_predictions == 1 else "Negative"


def bulk_prediction(predictor, scaler, cv, data):
    corpus = []
    stemmer = PorterStemmer()
    
    # Automatically finds 'Sentence' column, or defaults to the first column
    text_column = "Sentence" if "Sentence" in data.columns else data.columns[0]
    
    for i in range(0, data.shape[0]):
        review = re.sub("[^a-zA-Z]", " ", str(data.iloc[i][text_column]))
        review = review.lower().split()
        review = [stemmer.stem(word) for word in review if not word in STOPWORDS]
        review = " ".join(review)
        corpus.append(review)

    X_prediction = cv.transform(corpus).toarray()
    X_prediction_scl = scaler.transform(X_prediction)
    y_predictions = predictor.predict_proba(X_prediction_scl)
    y_predictions = y_predictions.argmax(axis=1)
    y_predictions = list(map(sentiment_mapping, y_predictions))

    data["Predicted sentiment"] = y_predictions
    
    predictions_csv = BytesIO()
    data.to_csv(predictions_csv, index=False)
    predictions_csv.seek(0)

    graph_buffer = get_distribution_graph(data)

    return predictions_csv, graph_buffer


def get_distribution_graph(data):
    plt.clf() # Clear current active figure to save memory
    fig = plt.figure(figsize=(5, 5))
    
    color_map = {"Positive": "green", "Negative": "red"}
    tags = data["Predicted sentiment"].value_counts()
    colors = [color_map[sentiment] for sentiment in tags.index]
    
    wp = {"linewidth": 1, "edgecolor": "black"}
    explode = [0.01] * len(tags)

    tags.plot(
        kind="pie",
        autopct="%1.1f%%",
        shadow=True,
        colors=colors,
        startangle=90,
        wedgeprops=wp,
        explode=explode,
        title="Sentiment Distribution",
        xlabel="",
        ylabel="",
    )

    graph_bytes = BytesIO()
    plt.savefig(graph_bytes, format="png", bbox_inches="tight")
    graph_bytes.seek(0)
    plt.close(fig) # Safely release object from memory

    return graph_bytes


def sentiment_mapping(x):
    if x == 1:
        return "Positive"
    else:
        return "Negative"


if __name__ == "__main__":
    app.run(port=5000, debug=True)