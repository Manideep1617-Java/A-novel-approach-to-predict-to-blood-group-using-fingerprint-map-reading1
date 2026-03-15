from flask import Flask, render_template, request
import tensorflow as tf
from keras.utils import load_img, img_to_array
import numpy as np
import os
app = Flask(__name__)

verbose_name = ['A+','A-','AB+','AB-','B+','B-','O+','O-']

# Load models
blood_group = tf.keras.models.load_model("blood_group.h5", compile=False)
blood = tf.keras.models.load_model("blood.h5", compile=False)

def predict_label(img_path):
    test_image = load_img(img_path, target_size=(224, 224))
    test_image = img_to_array(test_image) / 255.0
    test_image = np.expand_dims(test_image, axis=0)

    predict_x = blood_group.predict(test_image)
    classes_x = np.argmax(predict_x, axis=1)

    return verbose_name[classes_x[0]]

def predict_labels(img_path):
    test_image = load_img(img_path, target_size=(224, 224))
    test_image = img_to_array(test_image) / 255.0
    test_image = np.expand_dims(test_image, axis=0)

    predict_x = blood.predict(test_image)
    classes_x = np.argmax(predict_x, axis=1)

    return verbose_name[classes_x[0]]

@app.route("/")
@app.route("/first")
def first():
    return render_template('first.html')

@app.route("/login")
def login():
    return render_template('login.html')

@app.route("/index", methods=['GET', 'POST'])
def index():
    return render_template("index.html")

@app.route("/submit", methods=['GET', 'POST'])
def submit():
    predict_result = None
    img_path = None

    if request.method == 'POST':
        img = request.files['my_image']
        img_path = os.path.join("static/tests", img.filename)
        img.save(img_path)

        predict_result = predict_label(img_path)

    return render_template("prediction.html",
                           prediction=predict_result,
                           img_path=img_path)

@app.route("/indexs", methods=['GET', 'POST'])
def indexs():
    return render_template("indexs.html")

@app.route("/submits", methods=['GET', 'POST'])
def submits():
    predict_result = None
    img_path = None

    if request.method == 'POST':
        img = request.files['my_image']
        img_path = os.path.join("static/tests", img.filename)
        img.save(img_path)

        predict_result = predict_labels(img_path)

    return render_template("predictions.html",
                           prediction=predict_result,
                           img_path=img_path)

@app.route("/chart")
def chart():
    return render_template('chart.html')

@app.route("/performance")
def performance():
    return render_template('performance.html')

@app.route("/charts")
def charts():
    return render_template('charts.html')

@app.route("/performances")
def performances():
    return render_template('performances.html')

if __name__ == '__main__':
    app.run(debug=True)