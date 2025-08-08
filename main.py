import tensorflow as tf
import numpy as np
import matplotlib.pyplot as plt

# Generate synthetic image data (replace with your actual dataset loading)
num_samples = 100
img_height, img_width = 28, 28
num_classes = 2  # Example: Impressionist vs. Photorealistic

# Create synthetic images and labels
images = np.random.rand(num_samples, img_height, img_width, 1)
labels = np.random.randint(0, num_classes, num_samples)

# One-hot encode labels
labels = tf.keras.utils.to_categorical(labels, num_classes=num_classes)

# Define a simple CNN model
model = tf.keras.models.Sequential([
    tf.keras.layers.Conv2D(32, (3, 3), activation='relu', input_shape=(img_height, img_width, 1)),
    tf.keras.layers.MaxPooling2D((2, 2)),
    tf.keras.layers.Conv2D(64, (3, 3), activation='relu'),
    tf.keras.layers.MaxPooling2D((2, 2)),
    tf.keras.layers.Flatten(),
    tf.keras.layers.Dense(128, activation='relu'),
    tf.keras.layers.Dense(num_classes, activation='softmax')
])

# Compile the model
model.compile(optimizer='adam',
              loss='categorical_crossentropy',
              metrics=['accuracy'])

# Train the model (using a small number of epochs for demonstration)
model.fit(images, labels, epochs=5)

# Evaluate the model
loss, accuracy = model.evaluate(images, labels)
print(f"Loss: {loss:.4f}")
print(f"Accuracy: {accuracy:.4f}")

# Plot a sample image and its prediction (optional)
sample_index = 0
sample_image = images[sample_index]
prediction = model.predict(np.expand_dims(sample_image, axis=0))
predicted_class = np.argmax(prediction)

plt.imshow(sample_image.squeeze(), cmap='gray')
plt.title(f"Predicted Class: {predicted_class}")
plt.show()

#Note: This is a minimal example.  Real-world applications require significantly more data, model complexity, and hyperparameter tuning.  Error handling and data preprocessing are also crucial for production-ready code.