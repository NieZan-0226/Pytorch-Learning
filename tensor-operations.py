# tesnor run with GPU and numpy run with CPU
# In deep learning we use tensor, numpy for Machine learning
import torch
mytorch = torch.arange(10)
print("Mytorch", mytorch)
mytorch = mytorch.reshape(2,5)
print("Mytorch", mytorch)

# Reshape if we don't know the number of items using -1
mytorch2 = torch.arange(15)
print("Mytorch2", mytorch2)
# mytorch2 = mytorch2.reshape(3,-1)
mytorch2 = mytorch2.reshape(-1,5)
print("Mytorch2", mytorch2)

mytorch3 = torch.arange(10)
print("Mytorch3", mytorch3)

# view and reshape are very similar
mytorch4 = mytorch3.view(2,5)
print("Mytorch4", mytorch4)

# with reshape and view, they will update
mytorch5 = torch.arange(10)
print("Mytorhc5", mytorch5)

mytorch6 = mytorch5.reshape(2,5)
print("Mytorch6", mytorch6)
mytorch5[1] = 4141
print("Mytorhc5.v2", mytorch5)
print("Mytorch6.v2", mytorch6)

# Slices
mytorch7 = torch.arange(10)
print("Mytorch7", mytorch7)

# Grab a specific item
print(mytorch7[7])

# Grab a slice
mytorhc8 = mytorch7.reshape(5,2)
print(mytorhc8)
print(mytorhc8[:,1])

# Return column
print(mytorhc8[:,1:])
