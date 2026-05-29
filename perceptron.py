import random
learn_rate=0.1
x_train=[(1,1,1),(1,1,-1),(1,-1,-1),(1,-1,1)]
y_train=[-1,1,1,1]
max_epochs = 100
w = [random.uniform(-0.8, 0.8) for _ in range(3)]
def predict(w,x):
    z = 0
    for i in range (0,len(w)):
        z+=x[i]*w[i]
    if z>=0 : 
        return 1
    else :
        return -1
    
def learn(x_train,y_train,w):
    correct=False
    epoch = 0
    while not correct and epoch < max_epochs :
        epoch += 1
        correct = True
        for i in range(0,len(x_train)):
            pred = predict(w,x_train[i])
            err =  y_train[i] - pred
            if err != 0:
                correct = False
                for j in range(0,len(w)):
                    w[j]+=learn_rate*err*x_train[i][j]
        print(f"Epoch {epoch} complete. Current weights: {w}")
    if correct:
        print(f"Success! Model converged in {epoch} epochs.")
    else:
        print("Training stopped: Maximum epochs reached.")

if __name__ == "__main__":
    # 1. Print initial state
    print(f"Initial Weights [Bias, W1, W2]: {w}\n")

    # 2. Train the perceptron
    learn(x_train, y_train, w)

    # 3. Test the trained model
    print("\n--- Final Testing (NAND Gate Verification) ---")
    print(f"Final Weights: {w}\n")
    print("Input 1 | Input 2 | Expected | Predicted | Status")
    print("-" * 52)

    for i in range(len(x_train)):
        bias, in1, in2 = x_train[i]
        expected = y_train[i]
        predicted = predict(w, x_train[i])

        # Check if the prediction matches reality
        status = "PASSED " if expected == predicted else "FAILED "

        # Formatting outputs for readability: 1 becomes 'True', -1 becomes 'False'
        in1_str = " True" if in1 == 1 else "False"
        in2_str = " True" if in2 == 1 else "False"
        exp_str = "False" if expected == -1 else " True"
        pred_str = "False" if predicted == -1 else " True"

        print(
            f" {in1_str}  |  {in2_str}  |   {exp_str}   |   {pred_str}   | {status}"
        )
            



