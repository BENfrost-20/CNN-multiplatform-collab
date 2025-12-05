# Seed logic

We need to choice what to do with the seed of random number generators

- Unitialized seed

- Hybrid approach: Fixed seed for the inital search and variable seed when fine tuning


# Train / Test / Val split
I think it's best to not create a test set. Use all data on train and val without wasting data on test

# Static augmentation vs Dynamic augmentation
For now we ve implemented only static augmentation. We just augment data when we create the dataset and not each time we fetch a batch




# Data preprocessing


There are a series of problems in the imgs of the dataset:
- There are "filtered shreks" -> best solution is to remove them
- There are "caccole" -> Possible solution:
    Randomly add other caccole
    Try and obfuscate where they are
- There are some imgs with added black padding
- There are some imgs with a black gradient on the border
- There are some imgs with "white substance" on them
- There are some imgs that have copy of them self in the same img
- Imgs have colored filaments or spots on them


Artifact,Risk Level,Recommended Action
Filtered Shreks,High (OOD),Delete. Do not attempt to use.
Caccole / Spots,Critical (Bias),Augment. Do not obfuscate. Synthetically add similar noise to all classes to force the model to ignore it.
Black Padding,Medium (Resolution),Crop. Write a script to crop to the non-black content before training.
Self-Copies,High (Confusion),Crop/Delete. The model cannot handle multi-scale duplicates effectively.
Gradients,Medium (Bias),Augment. Use heavy brightness/contrast and histogram equalization augmentations.
Overlapped images with masks. Masks have same size as images but they also contain caccole.

# TODO:

## (Probably) Manual fixes
- [ ] Find the mirrored imgs and but them in a list

# Automated fixes:
- [x] Black padding / gradients -> FIXED with smart_crop_black_borders
- [x] Extract green blob from an img
- [ ] Automaticly add green blobs
- [ ] Find the shrek and scrape them from the dataset


CHOICE: 

There's a tradeoff between img size and batch size
bigger imgs -> bigger memory consumption -> the batch must be smaller to fit in the memory
PRO bigger imgs -> We conserve more deatail about the cell that could be essential to perform classification
PRO bigger batch size -> Having bigger batch size makes training more stable



# Phikon is a dead end
Phikon works on biopsy strip looked at at around 20x 40x zoom

We're likely working at around 2.5x - 5x











# IDEAs after resnet18 traing
We're overfitting like crazy and learning nothing
We need to use every pixel of information we get -> probably resizing imgs is wrong
We need to use every overfitting mitigation we can get:
- Data augmentation
- Dropout
- Reg strategies

NOTE: There are not healty examples 


# Tilying of the imgs


# What is ResNet? How is Resnet18 constructed??





# Things to try

## Class activation maps
They seems really usefull we should implement it