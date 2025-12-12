import tensorflow as tf
from tensorflow.keras.preprocessing import image
import numpy as np

model = tf.keras.models.load_model("model.h5")

def predict(img_path):
    img = image.load_img(img_path, target_size=(224, 224))
    img_array = image.img_to_array(img)
    img_array = np.expand_dims(img_array, axis=0) / 255.0

    pred = model.predict(img_array)[0][0]

    if pred > 0.5:
        print("🔥 FRACTURE DÉTECTÉE")
    else:
        print("🟢 Pas de fracture")
predict("test.jpg")
