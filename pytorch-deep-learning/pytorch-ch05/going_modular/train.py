
import torch
from torchvision import transforms
import data_setup, engine, model_builder, utils
from timeit import default_timer as timer
import argparse
import os

parser = argparse.ArgumentParser(description="Get some hyperparameters.")

parser.add_argument("--num_epochs", default=10, type=int, help="the number of epochs to train for")
parser.add_argument("--batch_size", default=32, type=int, help="number of samples per batch")
parser.add_argument("--hidden_units", default=10, type=int, help="number of hidden units in hidden layers")
parser.add_argument("--learning_rate", default=0.001, type=float, help="learning rate to use for model")
parser.add_argument("--train_dir", default="data/pizza_steak_sushi/train", type=str, help="directory file path to training data in standard image classification format")
parser.add_argument("--test_dir", default="data/pizza_steak_sushi/test", type=str, help="directory file path to testing data in standard image classification format")
parser.add_argument("--device", default="cuda", type=str, help="device type")
parser.add_argument("--model_name", default="model_saved.pth", type=str, help="name of model")

args = parser.parse_args()
epochs = args.num_epochs
batch_size = args.batch_size
hidden_units = args.hidden_units
learning_rate = args.learning_rate
train_dir = args.train_dir
test_dir = args.test_dir
device = args.device
model_name = args.model_name

data_transform = transforms.Compose([
    transforms.Resize((64, 64)),
    transforms.ToTensor()
])

train_dataloader, test_dataloader, class_names = data_setup.create_dataloaders(
    train_dir=train_dir,
    test_dir=test_dir,
    transform=data_transform,
    transform_target=data_transform,
    batch_size=batch_size
)

model = model_builder.TinyVGG(
    input_shape=3,
    hidden_units=hidden_units,
    output_shape=len(class_names)
).to(device)

loss_fn = torch.nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(model.parameters(),lr=learning_rate)

start_time = timer()
engine.train(
    model=model,
    train_dataloader=train_dataloader,
    test_dataloader=test_dataloader,
    loss_fn=loss_fn,
    optimizer=optimizer,
    epochs=epochs,
    device=device
)

end_time = timer()
print(f"[INFO] Total training time: {end_time-start_time:.3f} seconds")
utils.save_model(
    model=model,
    target_dir="models",
    model_name=model_name
)
