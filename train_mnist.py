import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import models, layers
import numpy as np
import os


(x_train, y_train), (x_test, y_test)=keras.datasets.mnist.load_data()

#img in formatul lor de 8 biti sunt transformate in float-uri
x_train=x_train.astype("float32") / 255.0
x_test=x_test.astype("float32") / 255.0

#adaptam datele noastre (care sunt in alb negru, pe greyscale) la formatul specific CNN (nr date, inaltime, latime, canale);
# in gri avem un canal, pt color eram in RGB-3canale
x_train=x_train[..., tf.newaxis]
x_test=x_test[..., tf.newaxis]

model=keras.Sequential([
        #aplicam 32 de filtren cu dimensiunea 3*3 pixeli pt a identifica forme simple:linii, colturi, muchii
        layers.Conv2D(32, (3,3), activation="relu", input_shape=(28, 28, 1)),
        layers.MaxPooling2D((2,2)), #comprimam imaginea, si pastram doar informatia puternica (val max) (ce am gasit inainte); cu 2*2 mereu reducem la jumatate axele
        layers.Conv2D(64, (3,3), activation="relu"), #identifica forme mai complexe:bucle, diagonale
        layers.MaxPooling2D((2,2)), #comprimam si mai mult imaginea 
        layers.Flatten(), #conv adauga adangime (23, 28, 32); pooling micsoreaza lungimea si latimea; in final vom avea un (7, 7, 64)-> un vector 1d de dim 3136; pt ca straturile dense(din keras) asteapta ca input un vector de val
        layers.Dense(64, activation="relu"), #avem 64 de neuroni care invata sa combine cele 3136 intrari
        layers.Dense(10, activation="softmax") #avem 10 neuroni care invata sa proceseze cele 64 de intrari si le transorma in probabilitati coresp cifrelor 0-9
])

model.compile(optimizer="adam", loss="sparse_categorical_crossentropy", metrics=["accuracy"])

model.fit(x_train, y_train, epochs=5, validation_split=0.1)

test_loss, test_acc=model.evaluate(x_test, y_test)
print("Acuratete pe teste:",  test_acc)

model.save("mnist_model.h5")