import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from sklearn.metrics import confusion_matrix
from tensorflow import keras

# Încarcă modelul salvat
model = keras.models.load_model("mnist_model.h5")

# Încarcă dataset-ul MNIST
(_, _), (x_test, y_test) = keras.datasets.mnist.load_data()

# Normalizează și adaugă canal (ca la antrenare)
x_test = x_test.astype("float32") / 255.0
x_test = x_test[..., np.newaxis]

# Obține predicțiile pentru tot test set-ul
y_pred = model.predict(x_test)
y_pred_classes = np.argmax(y_pred, axis=1)

# Calculează matricea de confuzie
cm = confusion_matrix(y_test, y_pred_classes)

# Afișează matricea 
plt.figure(figsize=(10, 8))
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=range(10), yticklabels=range(10))
plt.xlabel("Etichete prezise")
plt.ylabel("Etichete reale")
plt.title("Matrice de confuzie MNIST")
plt.show()
