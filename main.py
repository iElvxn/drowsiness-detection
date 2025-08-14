import os
os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'
os.environ['CUDA_VISIBLE_DEVICES'] = '0'
os.environ["TF_FORCE_GPU_ALLOW_GROWTH"] = "true"

import matplotlib.pyplot as plt
plt.style.use('dark_background')

import tensorflow
from tensorflow.keras.models import Sequential
from tensorflow.keras.callbacks import ModelCheckpoint
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Dense, Flatten, Dropout, BatchNormalization
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.models import Model
from tensorflow.keras.layers import Dense, Flatten, GlobalAveragePooling2D
from tensorflow.keras.regularizers import l2

print("Num GPUs Available: ", len(tensorflow.config.list_physical_devices('GPU')))

def plot_imgs(directory):
    numPlots = 10
    all_item_dirs = os.listdir(directory)
    item_files = [os.path.join(directory, file) for file in all_item_dirs][:10]
  
    plt.figure(figsize=(20, 20))
  
    for i, img_path in enumerate(item_files):
        plt.subplot(10, 10, i+1)
    
        img = plt.imread(img_path)
        plt.tight_layout()         
        plt.imshow(img, cmap='gray') 
    #plt.show()

data_path = './data/dataset2/train'
test_path = './data/dataset2/test'
directories = ['/Closed', '/Open']

#show some images from each class
for j in directories:
    plot_imgs(data_path+j)

batch_size = 32  # Smaller batch size for MobileNet
train_datagen = ImageDataGenerator(
    rescale=1./255,
    horizontal_flip=True,
    zoom_range=0.2,           # Increased
    rotation_range=20,        # Increased from 10
    width_shift_range=0.2,    # Increased from 0.1
    height_shift_range=0.2,   # Increased from 0.1
    shear_range=0.15,         # Increased from 0.1
    brightness_range=[0.7, 1.3],  # More range
    channel_shift_range=20,   # NEW: Color variations
    fill_mode='nearest',
    validation_split=0.2
)
test_datagen = ImageDataGenerator(rescale = 1./255)

# Data generators with error handling
img_size = 224 
try:
    train_set = train_datagen.flow_from_directory(
        data_path,
        target_size=(img_size, img_size),
        batch_size=batch_size,
        color_mode='rgb',
        class_mode='binary',  # For binary classification
        subset='training',
        classes=['closed', 'open']  # Ensure these match your folder names
    )

    val_set = train_datagen.flow_from_directory(
        data_path,
        target_size=(img_size, img_size),
        batch_size=batch_size,
        color_mode='rgb',
        class_mode='binary',
        subset='validation',
        classes=['closed', 'open']
    )
    
    test_set = test_datagen.flow_from_directory(
        test_path,
        target_size=(img_size, img_size),
        batch_size=batch_size,
        color_mode='rgb',
        class_mode='binary',
        classes=['closed', 'open']
    )
    
    
    print(f"Training samples: {train_set.n}")
    print(f"Validation samples: {val_set.n}")  # FIXED: Show validation samples
    print(f"Test samples: {test_set.n}")
    print(f"Classes found: {train_set.class_indices}")
    
except Exception as e:
    print(f"Error creating data generators: {e}")
    print("Please check your data directory structure")
    
# Model definition
classes_num = 2

# Create MobileNet model
base_model = MobileNetV2(weights='imagenet', include_top=False, input_shape=(224, 224, 3), alpha=1)

for layer in base_model.layers[:-25]:
    layer.trainable = False

model = Sequential([
    base_model,
    GlobalAveragePooling2D(),
    
    # Well-balanced head
    Dense(128, activation='relu', kernel_regularizer=l2(0.01)),
    BatchNormalization(),
    Dropout(0.5),
    
    Dense(64, activation='relu', kernel_regularizer=l2(0.01)),
    Dropout(0.4),
    
    Dense(1, activation='sigmoid')  # Single output for binary classification
])

model.compile(
    optimizer=Adam(learning_rate=0.0001),
    loss='binary_crossentropy',
    metrics=['accuracy']
)

print(model.summary())

# ENABLE the callbacks - they're crucial!
callbacks_list = [
    ModelCheckpoint(
        'mobilenet_drowsiness_best.h5', 
        monitor='val_accuracy', 
        verbose=1,
        save_best_only=True, 
        mode='max'
    ),
    ReduceLROnPlateau(             # NEW: Reduce learning rate when stuck
        monitor='val_loss',
        factor=0.5,
        patience=2,
        min_lr=1e-7,
        verbose=1
    )
]

num_epochs = 30  # Reduced epochs for transfer learning

training_steps = train_set.n // train_set.batch_size
validation_steps = val_set.n // val_set.batch_size 

history = model.fit(
    train_set,
    epochs=num_epochs,
    steps_per_epoch=training_steps,
    validation_data=val_set,  
    validation_steps=validation_steps,
    callbacks=callbacks_list,
    verbose=1
)

# Evaluate on training set
loss, accuracy = model.evaluate(train_set)
print(f"Training Loss: {loss:.4f}")
print(f"Training Accuracy: {accuracy*100:.2f}%")

# Evaluate on test set  
loss, accuracy = model.evaluate(test_set)
print(f"Test Loss: {loss:.4f}")
print(f"Test Accuracy: {accuracy*100:.2f}%")

# Save final model
model.save("mobilenet_drowsiness_final.h5")
print("Model saved successfully!")