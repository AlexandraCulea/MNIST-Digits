from tensorflow import keras
import cv2
import numpy as np

#Încarcă modelul salvat
model = keras.models.load_model("mnist_model.h5")

img = cv2.imread("cifra_mea2.jpg", cv2.IMREAD_GRAYSCALE)

#Redimensionează
img = cv2.resize(img, (28, 28))

if img.mean() > 127:
    img = 255 - img

# normalizam
img = img.astype("float32") / 255.0

# Adaugă dimensiuni pentru canal și batch
img = np.expand_dims(img, axis=-1)  #cate canale are o imagine
img = np.expand_dims(img, axis=0)   #cate img trimitem deoadata

#Prezicere
pred = model.predict(img)
print("Vector de probabilități:", pred)
print("Cifra prezisă:", pred.argmax())
