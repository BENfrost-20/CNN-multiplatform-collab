# Seed logic

We need to choice what to do with the seed of random number generators

- Unitialized seed

- Hybrid approach: Fixed seed for the inital search and variable seed when fine tuning


# Train / Test / Val split
I think it's best to not create a test set. Use all data on train and val without wasting data on test

# Static augmentation vs Dynamic augmentation
For now we ve implemented only static augmentation. We just augment data when we create the dataset and not each time we fetch a batch


# Things to try

## Class activation maps
They seems really usefull we should implement it