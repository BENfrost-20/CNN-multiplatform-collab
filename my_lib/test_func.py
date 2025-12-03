import os
import pandas as pd

def hello():
    print("hello")

import os
import pandas as pd

# Function to create a DataFrame from image files in a directory
# Each subfolder in train_path is a class label
def create_dataframe(path):
    data = []
    for label in os.listdir(path):
        label_folder = os.path.join(path, label)
        if os.path.isdir(label_folder):
            for filename in os.listdir(label_folder):
                if filename.lower().endswith((".png", ".jpg", ".jpeg")):
                    img_path = os.path.join(label_folder, filename)
                    data.append({"image": img_path, "label": label})
    # Convert to DataFrame for easy handling
    return pd.DataFrame(data)
