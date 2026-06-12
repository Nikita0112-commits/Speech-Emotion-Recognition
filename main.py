from flask import Flask, jsonify, render_template, request
import numpy as np
import librosa
import librosa.display
from joblib import load

results_dict = {
    "predictedEmotion": [],
    "emotionCategories": [],
    "probabilities": [],
    "predictedGender": [],
    "genderCategories": [],
    "genderProbabilities": []
}


def input_parser(input_file):
    try:
        X, sample_rate = librosa.load(input_file, res_type='kaiser_fast')
        mfccs = np.mean(librosa.feature.mfcc(y=X, sr=sample_rate, n_mfcc=128).T, axis=0)
        print(f"MFCCs shape: {mfccs.shape}")
    except Exception as e:
        print(f"Error encountered while parsing file: {input_file}, Error: {e}")
        return None
    return mfccs

def get_results_dict_from_svc_model(model, model2, arr2d):
    pred_emotion = model.predict(arr2d)
    probs = model.predict_proba(arr2d)
    emotion_labels = model.classes_
    results_dict["predictedEmotion"] = pred_emotion[0]
    results_dict["emotionCategories"] = emotion_labels.tolist()
    results_dict["probabilities"] = probs[0].tolist()

    pred_gender = model2.predict(arr2d)
    probs_gender = model2.predict_proba(arr2d)
    Gender_labels = ["Male", "Female"]
    label = Gender_labels[int(pred_gender[0])]
    results_dict["predictedGender"] = label
    results_dict["genderCategories"] = Gender_labels
    results_dict["genderProbabilities"] = probs_gender[0].tolist()
    return results_dict

def model_test(input_file):
  
    model = load('models/RandomForestClassifier_model.sav')
    model2 = load('models/RandomForestClassifier_gender_model.sav')
   
    feature = input_parser(input_file)
    if feature is None:
        return {"error": "Failed to parse audio file"}
    
    if feature.shape[0] != 128:
        return {"error": f"Unexpected feature shape: {feature.shape}"}
    
    arr2d = np.reshape(feature, (1, 128))
    
    results_dict = get_results_dict_from_svc_model(model, model2, arr2d)
    print(results_dict)
    return results_dict

app = Flask(__name__)
app.secret_key = 'upgraded potato'

@app.route("/", methods=['GET', 'POST'])
def record_page():
    print("responding to record page route request")
    if request.method == "POST":
        f = request.files['audio_data']
        results = model_test(f)
        print('file uploaded successfully')
        print(results)
        return jsonify(results)
    else:
        return render_template('index.html')

@app.route("/data")
def data():
    return jsonify(results_dict)

if __name__ == "__main__":
    app.run(debug=True)
