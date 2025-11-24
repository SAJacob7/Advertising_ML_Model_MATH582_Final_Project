import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.discriminant_analysis import StandardScaler
import random
from sklearn.metrics import r2_score

from sklearn.model_selection import train_test_split

# Import data
advertise = pd.read_csv("advertising.csv")
Y = advertise["Sales"]
X1 = advertise["TV"].clip(lower=0)
X2 = advertise["Radio"].clip(lower=0)
X3 = advertise["Newspaper"].clip(lower=0)


X_transformed = pd.DataFrame({
    'log_TV': np.log1p(X1),
    'sqrt_Radio': np.sqrt(X2),
    'square_Newspaper': X3 ** 2
})
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X_transformed)
X_Fold1, X_Fold2, y_Fold1, y_Fold2 = train_test_split(X_scaled, Y,
    test_size=0.50, random_state=1)

def compute_gradient(y_error, X):
    gradient_w1 = -2 * np.mean(y_error * X[:, 0])
    gradient_w2 = -2 * np.mean(y_error * X[:, 1])
    gradient_w3 = -2 * np.mean(y_error * X[:, 2])
    gradient_b = -2 * np.mean(y_error)
    return gradient_w1, gradient_w2, gradient_w3, gradient_b

def prediction(w1, w2, w3, b, X):
    prediction_func = (w1 * X[:, 0]) + (w2 * X[:, 1]) + (w3 * X[:, 2]) + b
    return prediction_func

def GD(w1, w2, w3, b, epochs, learning_rate, X, Y):
    accuracy = []
    loss = []
    for i in range(epochs):
        prediction_val = prediction(w1, w2, w3, b, X)
        y_error = Y - prediction_val
        gradient_w1, gradient_w2, gradient_w3, gradient_b = compute_gradient(y_error, X)

        w1 -= learning_rate * gradient_w1
        w2 -= learning_rate * gradient_w2
        w3 -= learning_rate * gradient_w3
        b -= learning_rate * gradient_b

        loss.append(y_error ** 2) # Append the MSE value
        accuracy.append(r2_score(Y, prediction_val))
    
    final_pred = prediction(w1, w2, w3, b, X)
    mse = np.mean((Y - final_pred)**2)

    print("Training...")
    print(f"MSE Loss: {mse:.2f}")
    print(f"Accuracy: {r2_score(Y, final_pred)}")
    print(f"Model: y_pred = {w1:.2f}log(1 + X1) + {w2:.2f}sqrt(X2) + {w3:.2f}(X3)^2 + {b:.2f}")
    
    # Plot the Accuracy vs. Epochs and MSE vs. Epochs.
    plt.figure(figsize=(12,5))
    plt.subplot(1,2,1)
    plt.plot(range(1,epochs+1), accuracy, marker='o', color='blue')
    plt.title('Epochs vs Accuracy')
    plt.xlabel('Epochs')
    plt.ylabel('Accuracy')
    
    plt.subplot(1,2,2)
    plt.plot(range(1,epochs+1), loss, marker='o', color='red')
    plt.title('Epochs vs MSE')
    plt.xlabel('Epochs')
    plt.ylabel('MSE')
    plt.tight_layout()
    plt.show()
    
    return w1, w2, w3, b

def SGD(w1, w2, w3, b, epochs, learning_rate, X, Y):
    loss = []
    accuracy = []
    for i in range(epochs):
        rand_sample_index = random.sample((0, len(Y)), k=3)
        sample_X = np.array(X[rand_sample_index[0], :], X[rand_sample_index[1], :], X[rand_sample_index[2], :])
        sample_Y = np.array(Y.iloc[rand_sample_index[0]], Y.iloc[rand_sample_index[1]], Y.iloc[rand_sample_index[2]])

        prediction_val = prediction(w1, w2, w2, b, sample_X)
        y_error = sample_Y - prediction_val
        gradient_w1, gradient_w2, gradient_w3, gradient_b = compute_gradient(y_error, sample_X)

        w1 -= learning_rate * gradient_w1
        w2 -= learning_rate * gradient_w2
        w3 -= learning_rate * gradient_w3
        b -= learning_rate * gradient_b
        
        loss.append(y_error ** 2)
        accuracy.append(r2_score(sample_Y, prediction_val))
    
    final_pred = prediction(w1, w2, w3, b, sample_X)
    mse = np.mean((sample_Y - final_pred)**2)
    print("Training...")
    print(f"MSE Loss: {mse:.2f}")
    print(f"Accuracy: {r2_score(sample_Y, final_pred)}")
    print(f"Model: y_pred = {w1:.2f}log(1 + X1) + {w2:.2f}sqrt(X2) + {w3:.2f}(X3)^2 + {b:.2f}")
    
    # Plot the Accuracy vs. Epochs and MSE vs. Epochs.
    plt.figure(figsize=(12,5))
    plt.subplot(1,2,1)
    plt.plot(range(1,epochs+1), accuracy, marker='o', color='blue')
    plt.title('Epochs vs Accuracy')
    plt.xlabel('Epochs')
    plt.ylabel('Accuracy')
    
    plt.subplot(1,2,2)
    plt.plot(range(1,epochs+1), loss, marker='o', color='red')
    plt.title('Epochs vs MSE')
    plt.xlabel('Epochs')
    plt.ylabel('MSE')
    plt.tight_layout()
    plt.show()

    return w1, w2, w3, b

def test(w1, w2, w3, b, X, Y):
    prediction_val = prediction(w1, w2, w3, b, X)
    mse = np.mean((Y-prediction_val)**2)
    print("\nTesting ...")
    print(f"MSE Loss: {mse:.2f}")
    print(f"Accuracy: {r2_score(Y, prediction_val)}")

def main():
    # Initialize the weights and the bias (coeffients), learning rate, and epoch
    w1, w2, w3, b = 0, 0, 0, 0
    learning_rate = 0.01
    epochs = 1000
    
    print("----- Gradient Descent Algorithm -----")
    gd_final_w1, gd_final_w2, gd_final_w3, gd_final_b = GD(w1, w2, w3, b, epochs, learning_rate, X_Fold1, y_Fold1)
    test(gd_final_w1, gd_final_w2, gd_final_w3, gd_final_b, X_Fold2, y_Fold2)

    print("----- Stochastic Gradient Descent Algorithm -----")
    sgd_final_w1, sgd_final_w2, sgd_final_w3, sgd_final_b = SGD(w1, w2, w3, b, epochs, learning_rate, X_Fold1, y_Fold1)
    test(sgd_final_w1, sgd_final_w2, sgd_final_w3, sgd_final_b, X_Fold2, y_Fold2)
    
main()