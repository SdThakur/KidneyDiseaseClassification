import os
import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.applications.vgg16 import VGG16
from tensorflow.keras.layers import Dense, Flatten, Dropout, GlobalAveragePooling2D
from tensorflow.keras.models import Model
from tensorflow.keras.optimizers import Adam
import numpy as np

print("Num GPUs Available: ", len(tf.config.list_physical_devices('GPU')))

data_dir = "artifacts/data_ingestion/kidney-ct-scan-image"
img_size = (224, 224)
batch_size = 16

datagen = ImageDataGenerator(
    rescale=1./255,
    validation_split=0.2,
    horizontal_flip=True,
    rotation_range=15,
    zoom_range=0.1
)

train_gen = datagen.flow_from_directory(
    data_dir,
    target_size=img_size,
    batch_size=batch_size,
    class_mode='categorical',
    subset='training',
    shuffle=True
)

val_gen = datagen.flow_from_directory(
    data_dir,
    target_size=img_size,
    batch_size=batch_size,
    class_mode='categorical',
    subset='validation',
    shuffle=False
)

print("Class indices:", train_gen.class_indices)

# Base model VGG16 matching exact architecture
base_model = VGG16(weights='imagenet', include_top=False, input_shape=(224, 224, 3))
for layer in base_model.layers:
    layer.trainable = False

x = Flatten()(base_model.output)
predictions = Dense(2, activation='softmax')(x)

model = Model(inputs=base_model.input, outputs=predictions)

model.compile(
    optimizer=Adam(learning_rate=0.0001),
    loss='categorical_crossentropy',
    metrics=['accuracy']
)

print("Training model for 5 epochs...")
history = model.fit(
    train_gen,
    validation_data=val_gen,
    epochs=5,
    verbose=1
)

val_loss, val_acc = model.evaluate(val_gen)
print(f"Final Validation Accuracy: {val_acc:.4f}, Loss: {val_loss:.4f}")

# Save the trained model
os.makedirs("model", exist_ok=True)
model.save("model/model.h5")
print("Saved trained model to model/model.h5")

# Evaluate on user's input image
test_img = tf.keras.preprocessing.image.load_img("inputImage.jpg", target_size=img_size)
arr = np.expand_dims(tf.keras.preprocessing.image.img_to_array(test_img) / 255.0, 0)
pred = model.predict(arr)
print("User uploaded image prediction (0=Normal, 1=Tumor):", pred)
print("Predicted class:", "Tumor" if np.argmax(pred) == 1 else "Normal", "Confidence:", np.max(pred))
