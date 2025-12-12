import tensorflow as tf

model = tf.keras.models.load_model("model.h5")

for i, layer in enumerate(model.layers):
    print(i, layer.name)
