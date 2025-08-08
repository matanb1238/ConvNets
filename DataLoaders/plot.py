import matplotlib.pyplot as plt

# Get one batch
images, labels = next(iter(train_loader))

# Show first image in the batch
plt.imshow(images[0].squeeze(), cmap="gray")
plt.title(f"Label: {labels[0]}")
plt.show()
