from dataloader import train_ds, valid_ds
from model import build_model

model = build_model()

history = model.fit(
    train_ds,
    validation_data=valid_ds,
    epochs=10)

model.save("model.h5")
