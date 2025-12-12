import tensorflow as tf

IMG_SIZE = (224, 224)
BATCH_SIZE = 32
DATA_PATH = "bone fracture detection.v4-v4.yolov8 2"

train_ds = tf.keras.preprocessing.image_dataset_from_directory(
    f"{DATA_PATH}/train",
    image_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    label_mode="binary"
)

valid_ds = tf.keras.preprocessing.image_dataset_from_directory(
    f"{DATA_PATH}/valid",
    image_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    label_mode="binary"
)

test_ds = tf.keras.preprocessing.image_dataset_from_directory(
    f"{DATA_PATH}/test",
    image_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    label_mode="binary"
)

train_ds = train_ds.prefetch(tf.data.AUTOTUNE)
valid_ds = valid_ds.prefetch(tf.data.AUTOTUNE)
test_ds = test_ds.prefetch(tf.data.AUTOTUNE)
