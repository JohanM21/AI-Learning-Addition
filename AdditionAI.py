import random
import math
import numpy as np
                                                #LINEAR AI

                                                #STEP 1 : DATA GENERATION



            #Step 1.1 : Generate Training data (80% of the data) and Test data (20% of the data)


Addition_Result = []
Addition_Achives = []

Addition_Result.clear()
Addition_Achives.clear()

for i in range(0, 1000, 1):
    x = random.random()
    y = random.random()
    if i < 900:
        Addition_Achives.append([x, y])
        Addition_Result.append(x+y)
    else:                                  #Testing data
         a = random.randint(10, 100)
         b = random.randint(10, 100)
         Addition_Achives.append([a, b])
         Addition_Result.append(a + b)


                                                #STEP 2 : ALGORITHM CREATION


            #Step 2.1 : Create 3 variables that will represent the brain of the AI

Weight1 = random.random()
Weight2 = random.random()
Bias = random.random()


            #Step 2.2 : Set the Hyperparameters. Its the learning rate of the AI. It will be applied on its weight when it makes a mistake

Learning_Rate = 0.001


            #Step 2.3 : Define the forward pass function. A function that takes ur two inputs and uses the weights to make a guess


Guess = []

Error_Calculation = []


for epoch in range(0, 500, 1):  #AI needs to train a lot 

    Guess.clear()
    Error_Calculation.clear()
    AverageTrainingError = 0


    for i in range(0, 800, 1):
        #AI Prediction Formula = (Input 1 * Weight1) + (Input 2 * Weight2) + Bias
        Guess.append((Addition_Achives[i][0] * Weight1) + (Addition_Achives[i][1] * Weight2) + Bias)

                #Step 2.4 : Calculate the Error Calculation (loss)

        Error_Calculation.append(Guess[i] - Addition_Result[i])
        #Guess - Result will give the error. Hence, if the error is positive, it means that the AI is overshooting. Hence, you must substract the weights.
        #If the error is negative, it means the AI is undershooting. Hence, you should increase the weights
        AverageTrainingError = AverageTrainingError + abs(Error_Calculation[i]) #Calculate directly the average of error for monitoring. Absolute error because otherwise, a negative error would cancel a positive error and corrupt the average of errors



                #Step 2.5 :  Backpropagation : Updating logic of the weights and bias based on the Error Calculation

        
        #Weight 1 = Weight 1 - (LearningRate * Error * Input 1).  Learning rate is the weight accorded to a mistake so that it adjust the AI weights proportionnally.
        Weight1 = Weight1 - (Learning_Rate * Error_Calculation[i] * Addition_Achives[i][0])

        #Weight 2 = Weight 2 - (LeaningRate * Error * Input 2)
        Weight2 = Weight2 - (Learning_Rate * Error_Calculation[i] * Addition_Achives[i][1])
    

        #Bias = Bias - (LearningRate * Error)
        Bias = Bias - (Learning_Rate * Error_Calculation[i]) 


                #Step 2.6 Get the Average of errors
 
    print(f"Average Training Error Score Number {epoch} = {AverageTrainingError / 800}")



                                                #STEP 3 : TESTING TIME

        
                #3.1 : Execute the test in the same run as the training phase. No weights / bias correction

AverageTestError = 0

for i in range(800, 1000, 1):
        #AI Prediction Formula = (Input 1 * Weight1) + (Input 2 * Weight2) + Bias
        Guess1 = ((Addition_Achives[i][0] * Weight1) + (Addition_Achives[i][1] * Weight2) + Bias)

        #Calculate the Error Calculation (loss)
        Error_Calculation1 = (Guess1 - Addition_Result[i])
        #Guess - Result will give the error. Hence, if the error is positive, it means that the AI is overshooting. Hence, you must substract the weights.
        #If the error is negative, it means the AI is undershooting. Hence, you should increase the weights
        AverageTestError = AverageTestError + abs(Error_Calculation1) #Calculate directly the average of error for monitoring. Absolute error because otherwise, a negative error would cancel a positive error and corrupt the average of errors

        if i == 850 or i == 950:
             print(f"Calcul number {i} : {Addition_Achives[i]} = {Addition_Result[i]}. AI Prediction : {Guess1}")


print(f"Average Test Error Score Number {i} = {AverageTestError / 200}")

print(f"Weight 1 = {Weight1}, Weight 2 = {Weight2}, Bias = {Bias}")