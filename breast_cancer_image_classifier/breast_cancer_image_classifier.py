#import libraries 
import numpy as np
from medmnist import BreastMNIST
import torchvision.transforms as transforms
import torch.utils.data as data
import torch
import torch.nn as nn
from sklearn.metrics import confusion_matrix, roc_auc_score, roc_curve


#initialise transform for the images
transform = transforms.Compose([transforms.ToTensor()]) # convert images to tensors

#split the dataset into train, validation, and test sets
train_ds = BreastMNIST(split='train',transform=transform, download=True)
val_ds = BreastMNIST(split='val',transform=transform, download=True)
test_ds = BreastMNIST(split="test",transform=transform, download=True)

#look at the data
#print(len(train_ds), len(val_ds), len(test_ds)) # size of each dataset
#img, label = train_ds[0] # first image and label in the training dataset
#print(img.size, img.mode, label) # size and mode of the image
#print(np.unique(train_ds.labels, return_counts=True)) # tells us how many unique labels there are and how many of each label there are
#print(train_ds.info["label"]) # info on label (0: malignant, 1: benign)

#create dataloaders for the dataset
train_loader = data.DataLoader(train_ds, batch_size=32, shuffle=True)
val_loader = data.DataLoader(val_ds, batch_size=32, shuffle=False)
test_loader = data.DataLoader(test_ds, batch_size=32, shuffle=False)

#check size and shape and value of a batch of images and labels from the training dataloader
imgs, labels = next(iter(train_loader)) # get a batch of images and labels from the training dataloader
#print(imgs.shape, imgs.dtype)
#print(imgs.min().item(), imgs.max().item())
#print(labels.shape, labels.dtype)

#define model
class CNNModule(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(1, 8, kernel_size=3, padding=1)
        self.conv2 = nn.Conv2d(8, 16, kernel_size=3, padding=1)
        self.pool = nn.MaxPool2d(2)
        self.fc = nn.Linear(16*7*7, 1)
    
    #write the forward pass of the model
    def forward(self, x):
        #print("Input shape:", x.shape)
        x = self.pool(torch.relu(self.conv1(x))) #apply the first convolutional layer, relu activation, and max pooling
        #print("After block1 shape:", x.shape)
        x = self.pool(torch.relu(self.conv2(x))) #apply the second convolutional layer, relu activation, and max pooling
        #print("After block2 shape:", x.shape)
        x = x.flatten(1) #flatten the output of the convolutional layers to feed into the fully connected layer
        #print("After flatten shape:", x.shape)
        return self.fc(x) #apply the fully connected layer to get the final output
    
#create an instance of the model and pass a batch of images through it to check the output shape   
model = CNNModule()
out = model(imgs)
#print(out.shape)
#print(sum(p.numel() for p in model.parameters()))

criterion = nn.BCEWithLogitsLoss() #binary cross entropy loss with logits
optimizer = torch.optim.Adam(model.parameters(), lr=0.001) #adam optimizer with learning rate of 0.001

n_epochs = 100
best_val_loss = float("inf")
best_epoch = 0
best_state = None
  
for epoch in range(n_epochs):
    model.train() #set model to training mode
    running_loss = 0.0

    for imgs, labels in train_loader:
        labels = labels.float()
        logits = model(imgs)
        loss = criterion(logits, labels)

        optimizer.zero_grad() #zero the gradients
        loss.backward()
        optimizer.step()

        running_loss += loss.item() * imgs.size(0)

    epoch_loss = running_loss / len(train_ds)
    #if (epoch + 1) % 10 == 0 or epoch == 0:
        #print(f"Epoch {epoch+1}, Training Loss: {epoch_loss:.4f}")


    model.eval()
    val_running = 0.0
    with torch.no_grad():
        for imgs, labels in val_loader:
            val_running += criterion(model(imgs), labels.float()).item() * imgs.shape[0]
    val_loss = val_running / len(val_ds)

    if val_loss < best_val_loss:
        best_val_loss = val_loss
        best_epoch = epoch + 1
        best_state = {k: v.clone() for k, v in model.state_dict().items()}

    #if (epoch + 1) % 10 == 0:
        #print(f"Epoch {epoch+1}: train {epoch_loss:.4f}  val {val_loss:.4f}")

model.load_state_dict(best_state)
#print("best epoch:", best_epoch, " best val loss:", round(best_val_loss, 4))


#evaluate data function  (general evaluation)  
def evaluate(data_loader):
    model.eval() #set model to evaluation mode
    all_prob, all_label = [], [] #define lists for the probabilities and labels for each batch in the data loader
    with torch.no_grad():
        for imgs, labels in data_loader:
            all_prob.append(torch.sigmoid(model(imgs))) #apply the sigmoid function to the output of the model to get probabilities between 0 and 1
            all_label.append(labels) #append the labels to the list of labels

        prob = torch.cat(all_prob).numpy().ravel() #concatenate the list of probabilities and convert to a numpy array and flatten to 1D
        label = torch.cat(all_label).numpy().ravel()
        pred = (prob > 0.5).astype(int) #convert probabilities to binary predictions based on a threshold of 0.5

        cm = confusion_matrix(label, pred)
        acc = (pred == label).mean() #calculate the accuracy of the predictions (.mean() gives the proportion of correct predictions)
        mal_caught = cm[0,0] / cm[0].sum()
        ben_caught = cm[1,1] / cm[1].sum()
        auc = roc_auc_score(label, prob) #calculate the area under the receiver operating characteristic curve (AUC) to evaluate the model's ability to distinguish between classes
        return acc, mal_caught, ben_caught, auc, cm
    
#for name, loader in [("Train", train_loader), ("Val", val_loader), ("Test", test_loader)]:
    #acc, mal, ben, auc, cm = evaluate(loader)
    #print(f"{name} - Accuracy: {acc:.4f}, Malignant caught: {mal:.4f}, Benign caught: {ben:.4f}, AUC: {auc:.4f}")

#find right cutoff
def get_probs(loader):
    model.eval()
    probs, trues = [], []
    with torch.no_grad():
        for imgs, labels in loader:
            probs.append(torch.sigmoid(model(imgs)))
            trues.append(labels)
    return torch.cat(probs).numpy().ravel(), torch.cat(trues).numpy().ravel()

val_prob, val_true = get_probs(val_loader)
fpr, tpr, thr = roc_curve(val_true, val_prob)
best_thr = thr[(tpr - fpr).argmax()]
print("chosen cutoff:", round(float(best_thr), 3))

test_prob, test_true = get_probs(test_loader)
for t in [0.5, best_thr]:
    pred = (test_prob > t).astype(int)
    cm = confusion_matrix(test_true, pred, labels=[0, 1])
    print(round(float(t), 3), "acc", round((pred == test_true).mean(), 3),
          "malignant caught", round(cm[0, 0] / cm[0].sum(), 3),
          "benign caught", round(cm[1, 1] / cm[1].sum(), 3))










