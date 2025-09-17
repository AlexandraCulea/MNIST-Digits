from tensorflow import keras

# Încarcă modelul salvat
model = keras.models.load_model("mnist_model.h5")

# Vezi structura lui
model.summary()
