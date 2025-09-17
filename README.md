# 🧠 MNIST Digit Recognition Project

This project uses **TensorFlow/Keras** to train, test, and use a model for recognizing handwritten digits on the **MNIST dataset**.

## 📂 Project Structure
- `train_mnist.py` → script for training the model and saving it (`mnist_model.h5`)
- `test_mnist.py` → testing the model on the MNIST dataset + displaying the confusion matrix
- `predict_digit.py` → prediction on custom handwritten images (e.g., `cifra_mea2.jpg`, `cifra_mea5.jpg`)
- `mnist_model.py` → script for loading and displaying the model’s architecture
- `mnist_model.h5` → the trained and saved model
- `requirements.txt` → list of required libraries
- `README.md` → this documentation file

## 🚀 How to Run

1. Clone the repo:
   ```bash
   git clone https://github.com/USERNAME/mnist-digits.git
   cd mnist-digits

2. Create a virtual environment and install dependencies:
    pip install -r requirements.txt

3. Train the model
    python train_mnist.py

4. Test the model and view the confusion matrix:
    python test_mnist.py

5. Run predictions on custom images:
    python predict_digit.py

    
📊 Results

Test set accuracy: ~99%

Confusion matrix shows that the most common misclassifications are between similar digits (e.g., 3 ↔ 5, 4 ↔ 9).
