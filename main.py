import os
os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'

import matplotlib.pyplot as plt
plt.style.use('dark_background')

import tensorflow
from tensorflow.keras.models import Sequential
from tensorflow.keras.callbacks import ModelCheckpoint
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Dense, Flatten, Dropout
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.optimizers import Adam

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

data_path = './data/dataset_new/train'
test_path = './data/dataset_new/test'
directories = ['/Closed', '/Open', '/no_yawn', '/yawn']

#show some images from each class
for j in directories:
    plot_imgs(data_path+j)

batch_size = 128
train_datagen = ImageDataGenerator(
    horizontal_flip = True,
    rescale = 1./255,zoom_range = 0.2,
    validation_split = 0.1
    )
test_datagen = ImageDataGenerator(rescale = 1./255)

# Data generators with error handling
img_size = 256
try:
    train_set = train_datagen.flow_from_directory(
        data_path,
        target_size=(img_size, img_size),
        batch_size=batch_size,
        color_mode='grayscale',
        class_mode='categorical',
        subset='training'
    )
    
    test_set = test_datagen.flow_from_directory(
        test_path,
        target_size=(img_size, img_size),
        batch_size=batch_size,
        color_mode='grayscale',
        class_mode='categorical'
    )
   
    
    print(f"Training samples: {train_set.n}")
    print(f"Validation samples: {test_set.n}")
    print(f"Classes found: {train_set.class_indices}")
    
except Exception as e:
    print(f"Error creating data generators: {e}")
    print("Please check your data directory structure")
    
# Model definition
classes_num = 4

model = Sequential()
model.add(Conv2D(32, (3,3), padding = 'same', input_shape = (img_size,img_size,1), activation = 'relu'))
model.add(MaxPooling2D(pool_size = (2,2)))

model.add(Conv2D(64, (3,3), padding = 'same', activation = 'relu'))
model.add(MaxPooling2D(pool_size = (2,2)))

model.add(Conv2D(128,(3,3), padding='same', activation='relu'))
model.add(MaxPooling2D(pool_size=(2,2))) 

model.add(Flatten())

model.add(Dense(64, activation = 'relu'))

model.add(Dense(classes_num, activation = 'softmax'))

print(model.summary())

initial_learning_rate = 0.001
optimizer = Adam(learning_rate=initial_learning_rate)

model.compile(
    loss='categorical_crossentropy',
    optimizer=optimizer,
    metrics=['accuracy']
)

model_path="yawn_detection2.h5"

checkpoint = ModelCheckpoint(model_path, monitor='val_accuracy', verbose=1, 
                              save_best_only=True, mode='max')

callbacks_list = [checkpoint]

num_epochs = 20
training_steps=train_set.n//train_set.batch_size
validation_steps =test_set.n//test_set.batch_size

history = model.fit(
        train_set,
        epochs=num_epochs,
        steps_per_epoch=training_steps,
        validation_data=test_set,
        validation_steps=validation_steps,
        callbacks=callbacks_list,
        verbose=1
    )

# Save final model
model.save("drowsiness_detection_final.h5")
print(f"Model saved successfully!")