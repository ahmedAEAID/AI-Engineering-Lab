from pathlib import Path
import os
import requests
import zipfile
from tqdm.auto import tqdm

def get_data():
  data_path = "data/"
  image_path = data_path + "pizza_steak_sushi"
  if os.path.exists(image_path):
    print("Data already exists")
  else:
    print("Downloading data...")
    os.makedirs(image_path, exist_ok=True)
    with open(image_path + "pizza_steak_sushi.zip", "wb") as f:
      request = requests.get("https://github.com/mrdbourke/pytorch-deep-learning/raw/main/data/pizza_steak_sushi.zip")
      print("Downloading pizza, steak, sushi data...")
      f.write(request.content)

    with zipfile.ZipFile(image_path + "pizza_steak_sushi.zip", "r") as zip_ref:
      zip_ref.extractall(image_path)

    os.remove(image_path + "pizza_steak_sushi.zip")

if __name__ == "__main__":
  get_data()
