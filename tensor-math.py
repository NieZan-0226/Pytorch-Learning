import torch
import numpy as np

tensor_a = torch.tensor([1,2,3,4])
tensor_b = torch.tensor([5,6,7,8])

# Addition
print(tensor_a + tensor_b)
# Addition Longhand
print(torch.add(tensor_a, tensor_b))
# Another way to write longhand
# Reassignment
# tensor_a = tensor_a + tensor_b
print(tensor_a.add(tensor_b))

# Subtraction
print(tensor_b - tensor_a)
# Sub function
print(torch.sub(tensor_b, tensor_a))

# Multiplication
print(tensor_a * tensor_b)
# Mul Longhand
print(torch.mul(tensor_a, tensor_b))

# Division
print(tensor_b / tensor_a)
# Div Longhand
print(torch.div(tensor_b, tensor_a))

# Remainder Moudulus
print(tensor_b % tensor_a)
# Remainder Longhand
print(torch.remainder(tensor_b, tensor_a))

# Exponent / power
print(tensor_a ** tensor_b)
# Exponent / power Longhand
print(torch.pow(tensor_a, tensor_b))
