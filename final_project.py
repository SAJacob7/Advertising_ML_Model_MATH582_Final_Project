# Import required libraries
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
import random
from sklearn.metrics import r2_score

from sklearn.model_selection import train_test_split

# Load dataset and extract features
advertise = pd.read_csv("advertising.csv")
Y = advertise["Sales"]
X1 = advertise["TV"].clip(lower=0)
X2 = advertise["Radio"].clip(lower=0)
X3 = advertise["Newspaper"].clip(lower=0)

# Transform features according to the nonlinear prediction function
X_transformed = pd.DataFrame({
    'log_TV': np.log1p(X1),
    'sqrt_Radio': np.sqrt(X2),
    'square_Newspaper': X3 ** 2
})
# Scale the features so that the weights have similar distribution
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X_transformed)

# Split data into training and testing sets
X_Fold1, X_Fold2, y_Fold1, y_Fold2 = train_test_split(X_scaled, Y,
    test_size=0.50, random_state=1)

def compute_gradient(y_error, X):
    '''
    Function that computes the gradient using the nonlinear prediction function: Y = w1 * log(1 + X) + w2 * sqrt(X2) + w3 * (X3 ** 2) + b.
    '''
    gradient_w1 = -2 * np.mean(y_error * X[:, 0])
    gradient_w2 = -2 * np.mean(y_error * X[:, 1])
    gradient_w3 = -2 * np.mean(y_error * X[:, 2])
    gradient_b = -2 * np.mean(y_error)
    return gradient_w1, gradient_w2, gradient_w3, gradient_b

def prediction(w1, w2, w3, b, X):
    '''
    Predict Y (Sales) based on the given weights and input X.
    '''
    prediction_func = (w1 * X[:, 0]) + (w2 * X[:, 1]) + (w3 * X[:, 2]) + b
    return prediction_func

def GD(w1, w2, w3, b, epochs, learning_rate, X, Y):
    '''
    Train the model using the Gradient Descent Algorithm, which computes the gradient for the whole dataset each epoch.
    '''
    loss = [] # Stores loss values
    r2 = [] # Stores R^2 values

    for i in range(epochs):
        prediction_val = prediction(w1, w2, w3, b, X) # Calculate the prediction
        y_error = Y - prediction_val # Calculate the error
        gradient_w1, gradient_w2, gradient_w3, gradient_b = compute_gradient(y_error, X) # Calculates the gradient

        # Update the parameters using the learning rate and gradient
        # new_weight = weight - learning rate * gradient(weight)
        w1 -= learning_rate * gradient_w1
        w2 -= learning_rate * gradient_w2
        w3 -= learning_rate * gradient_w3
        b -= learning_rate * gradient_b

        loss.append(np.mean(y_error ** 2)) # Calculate and store the loss for each epoch
        r2.append(r2_score(Y, prediction_val)) # Calculate and store the R^2 value for each epoch
    
    final_pred = prediction(w1, w2, w3, b, X) # Calculate the final prediction value
    mse = np.mean((Y - final_pred)**2) # Calculate the MSE loss
 
    # Print the training metrics and final model
    print("Training...")
    print(f"MSE Loss: {mse:.2f}")
    print(f"R^2: {r2_score(Y, final_pred)}")
    print(f"Model: y_pred = {w1:.2f}log(1 + X1) + {w2:.2f}sqrt(X2) + {w3:.2f}(X3)^2 + {b:.2f}")
    
    # Plot the R^2 vs. Epochs
    plt.figure(figsize=(12,5))
    plt.subplot(1,2,1)
    plt.plot(range(1,epochs+1), r2, marker='o', color='blue')
    plt.title('Epochs vs R^2')
    plt.xlabel('Epochs')
    plt.ylabel('R^2')
    
    # Plot the MSE vs. Epochs
    plt.subplot(1,2,2)
    plt.plot(range(1,epochs+1), loss, marker='o', color='red')
    plt.title('Epochs vs MSE')
    plt.xlabel('Epochs')
    plt.ylabel('MSE')
    plt.tight_layout()
    plt.show()
    
    return w1, w2, w3, b

def SGD(w1, w2, w3, b, epochs, learning_rate, X, Y):
    '''
    Train the model using the Stochastic Gradient Descent Algorithm, which computes the gradient for random samples from dataset each epoch. 3 samples are used here.
    '''
    loss = [] # Stores loss values
    r2 = [] # Stores R^2 values

    for i in range(epochs):
        rand_sample_index = random.sample(range(len(Y)), k=30) # Randomly sample 30 sample indexes from the dataset, note that decreasing makes the R^2 worse (more neg values).
        sample_X = X[rand_sample_index, :] # Extract the X samples
        sample_Y = Y.iloc[rand_sample_index] # Extract the Y samples

        prediction_val = prediction(w1, w2, w3, b, sample_X) # Calculate the prediction
        y_error = sample_Y - prediction_val # Calculate the error
        gradient_w1, gradient_w2, gradient_w3, gradient_b = compute_gradient (y_error, sample_X) # Calculates the gradient

        # Update the parameters using the learning rate and gradient
        # new_weight = weight - learning rate * gradient(weight)
        w1 -= learning_rate * gradient_w1
        w2 -= learning_rate * gradient_w2
        w3 -= learning_rate * gradient_w3
        b -= learning_rate * gradient_b
        
        loss.append(np.mean(y_error ** 2)) # Calculate and store the loss for each epoch
        r2.append(r2_score(sample_Y, prediction_val)) # Calculate and store the R^2 value for each epoch
    
    final_pred = prediction(w1, w2, w3, b, sample_X) # Calculate the final prediction value
    mse = np.mean((sample_Y - final_pred)**2) # Calculate the MSE loss

    # Print the training metrics and final model
    print("Training...")
    print(f"MSE Loss: {mse:.2f}")
    print(f"R^2: {r2_score(sample_Y, final_pred)}")
    print(f"Model: y_pred = {w1:.2f}log(1 + X1) + {w2:.2f}sqrt(X2) + {w3:.2f}(X3)^2 + {b:.2f}")
    
    # Plot the R^2 vs. Epochs
    plt.figure(figsize=(12,5))
    plt.subplot(1,2,1)
    plt.plot(range(1,epochs+1), r2, marker='o', color='blue')
    plt.title('Epochs vs R^2')
    plt.xlabel('Epochs')
    plt.ylabel('R^2')
    
    # Plot the MSE vs. Epochs
    plt.subplot(1,2,2)
    plt.plot(range(1,epochs+1), loss, marker='o', color='red')
    plt.title('Epochs vs MSE')
    plt.xlabel('Epochs')
    plt.ylabel('MSE')
    plt.tight_layout()
    plt.show()

    return w1, w2, w3, b

def test(w1, w2, w3, b, X, Y):
    '''
    Function that tests the models using nonlinear prediction function and evaluates the model using MSE loss.
    '''
    prediction_val = prediction(w1, w2, w3, b, X) # Calculates the prediction
    mse = np.mean((Y-prediction_val)**2) # Calculates the MSE loss

    # Prints the test metrics
    print("\nTesting ...")
    print(f"MSE Loss: {mse:.2f}")
    print(f"Accuracy: {r2_score(Y, prediction_val)}")

def main():
    '''
    Main function that initalizes the program.
    '''
    # Initialize the weights and the bias (coeffients), learning rate, and epoch
    w1, w2, w3, b = 0, 0, 0, 0
    learning_rate = 0.01
    epochs = 1000

    # Train and test model using GD
    print("----- Gradient Descent Algorithm -----")
    gd_final_w1, gd_final_w2, gd_final_w3, gd_final_b = GD(w1, w2, w3, b, epochs, learning_rate, X_Fold1, y_Fold1)
    test(gd_final_w1, gd_final_w2, gd_final_w3, gd_final_b, X_Fold2, y_Fold2)

    # Train and test model using SDG
    print("\n----- Stochastic Gradient Descent Algorithm -----")
    sgd_final_w1, sgd_final_w2, sgd_final_w3, sgd_final_b = SGD(w1, w2, w3, b, epochs, learning_rate, X_Fold1, y_Fold1)
    test(sgd_final_w1, sgd_final_w2, sgd_final_w3, sgd_final_b, X_Fold2, y_Fold2)
    
main() # Initalize program