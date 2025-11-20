#!/usr/bin/env python
# coding: utf-8

# In[1]:


import numpy as np
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
import tensorflow as tf
import warnings
import cv2
import os
from sklearn.metrics import classification_report, confusion_matrix, ConfusionMatrixDisplay
warnings.filterwarnings('ignore')
import os
os.system('pip install visualkeras')

import visualkeras


# In[2]:


# generating dataset from directory

# Generating train dataset
data = tf.keras.utils.image_dataset_from_directory(directory = r'D:\KRCT-College\DP-3\Batch-10\Eye_Disease_Detection\dataset',
                                                   color_mode = 'rgb',
                                                   batch_size = 64,
                                                   image_size = (224,224),
                                                   shuffle=True,
                                                   seed = 2022)


# ## Displaying data distribution

# In[3]:


labels = np.concatenate([y for x,y in data], axis=0)


# In[4]:


values = pd.value_counts(labels)
values = values.sort_index()


# In[5]:


values


# ### Checking labels

# In[6]:


# getting class names
class_names = data.class_names
for idx, name in enumerate(class_names):
  print(f"{idx} = {name}", end=", ")


# ### The data is well distributed among the classes and is balanced

# In[7]:


plt.figure(figsize=(12,8))
plt.pie(values,autopct='%1.1f%%', explode = [0.02,0.02,0.02, 0.02], textprops = {"fontsize":15})
plt.legend(labels=data.class_names)
plt.show()


# ## Getting a data generator to explore the data

# In[8]:


data_iterator = data.as_numpy_iterator()


# In[9]:


batch = data_iterator.next()


# ### Each batch contains 64 images, each image is 224x224

# In[10]:


batch[0].shape


# ## Displaying some images

# In[11]:


plt.figure(figsize=(10, 10))
for images, labels in data.take(1):
    for i in range(9):
        ax = plt.subplot(3, 3, i + 1)
        plt.imshow(images[i].numpy().astype("uint8"))
        plt.title(class_names[labels[i]])
        plt.axis("off")


# -----------
# # Preprocessing images

# ## Standardize the data

# In[12]:


data = data.map(lambda x, y: (x/255, y))


# In[13]:


sample = data.as_numpy_iterator().next()


# In[14]:


print(sample[0].min())
print(sample[0].max())


# ## Spliting the data

# In[15]:


print("Total number of batchs = ",len(data))


# In[16]:


train_size = int(0.7 * len(data)) +1
val_size = int(0.2 * len(data))
test_size = int(0.1 * len(data))


# In[17]:


train = data.take(train_size)
remaining = data.skip(train_size)
val = remaining.take(val_size)
test = remaining.skip(val_size)


# In[18]:


print(f"# train batchs = {len(train)}, # validate batchs = {len(val)}, # test batch = {len(test)}")
len(train) + len(val) + len(test)


# ## Preparing test set

# In[19]:


test_iter = test.as_numpy_iterator()


# In[20]:


test_set = {"images":np.empty((0,224,224,3)), "labels":np.empty(0)}
while True:
  try:
    batch = test_iter.next()
    test_set['images'] = np.concatenate((test_set['images'], batch[0]))
    test_set['labels'] = np.concatenate((test_set['labels'], batch[1]))
  except:
    break


# In[21]:


y_true = test_set['labels']


# In[22]:


from keras.models import Sequential
from keras.layers import Dense, Conv2D, MaxPool2D, Dropout, Flatten, BatchNormalization
from keras.applications.efficientnet import EfficientNetB3
from tensorflow.keras import regularizers
from tensorflow.keras.optimizers import Adam, Adamax
from tensorflow.keras.models import save_model


# In[23]:


# Displaying history loss/accuracy
colors = plt.rcParams['axes.prop_cycle'].by_key()['color']
def plot_his(history):
    plt.figure(figsize=(15,12))
    metrics = ['accuracy', 'loss']
    for i, metric in enumerate(metrics):
        plt.subplot(220+1+i)
        plt.plot(history.epoch, history.history[metric], color=colors[0], label='Train')
        plt.plot(history.epoch, history.history['val_'+metric],
                 color=colors[1], linestyle="--", label='Val')
        plt.xlabel('Epoch')
        plt.ylabel(metric)
        plt.legend()
    plt.show()


# In[24]:


def create_baselineCNN():
    model = Sequential([
        Conv2D(filters = 64, kernel_size=3, activation = 'relu',padding='same', input_shape=(224,224,3)),
        Conv2D(filters = 64, kernel_size=3, activation = 'relu',padding='same'),
        BatchNormalization(),
        MaxPool2D(2),
        Dropout(0.3),

        Conv2D(filters = 128, kernel_size=3,padding='same', activation = 'relu',),
        Conv2D(filters = 128, kernel_size=3,padding='same', activation = 'relu',),
        BatchNormalization(),
        MaxPool2D(2),
        Dropout(0.3),

        Conv2D(filters = 128, kernel_size=3,padding='same', activation = 'relu',),
        Conv2D(filters = 128, kernel_size=3,padding='same', activation = 'relu',),
        BatchNormalization(),
        Conv2D(filters = 128, kernel_size=3,padding='same', activation = 'relu',),
        BatchNormalization(),
        MaxPool2D(2),
        Dropout(0.3),

        Flatten(),
        Dense(64, activation = 'relu'),
        Dropout(0.3),
        BatchNormalization(),
        Dense(128, activation = 'relu'),
        Dropout(0.3),
        BatchNormalization(),
        Dense(4, activation='softmax')
    ])
    model.compile(loss=tf.keras.losses.SparseCategoricalCrossentropy(from_logits=True), optimizer='adam', metrics=['accuracy'])
    return model


# In[25]:


model1 = create_baselineCNN()


# In[26]:


model1.summary()

visualkeras.layered_view(model1,legend=True)


# ## Model training
# #### **We will train the Nerual network with 60 epochs and give it an earlystop callback if the accuracy didn't improve much for 20 epochs**

# In[27]:


from keras import callbacks
early_stop = callbacks.EarlyStopping(
        monitor="val_accuracy",
        patience=20,
        verbose=1,
        mode="max",
        restore_best_weights=True,
     )

history = model1.fit(
    train,
    validation_data=val,
    epochs = 60,
    callbacks=[early_stop],
)


# In[28]:


model1.save("base_cnn_model.h5")


# In[ ]:





# In[29]:


plot_his(history)


# In[31]:


y_pred = np.argmax(model1.predict(test_set['images']), 1)


# In[32]:


print(classification_report(y_true, y_pred, target_names = class_names))


# In[33]:


cm = confusion_matrix(y_true, y_pred)
plt.figure(figsize=(12, 8))
sns.heatmap(cm, annot=True, vmin=0, fmt='g', cmap='Blues', cbar=False)
plt.xticks(np.arange(4)+.5, class_names, rotation=90)
plt.yticks(np.arange(4)+.5, class_names, rotation=0)
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.title("Confusion Matrix")


# In[ ]:


def make_model():
    effnet = EfficientNetB3(include_top=False, weights="imagenet",input_shape=(224,224,3), pooling='max')
    effnet.trainable=False

    for layer in effnet.layers[83:]:
      layer.trainable=True

    x = effnet.output
    x = BatchNormalization()(x)
    x = Dense(1024, kernel_regularizer=regularizers.l2(0.016),  # Fix here
          activity_regularizer=regularizers.l1(0.006),
          bias_regularizer=regularizers.l1(0.006),
          activation='relu')(x)
    x = Dropout(rate=.45, seed=2022)(x)
    output=Dense(4, activation='softmax')(x)

    model= tf.keras.Model(inputs=effnet.input, outputs=output)
    model.compile(optimizer = 'adamax', loss='sparse_categorical_crossentropy', metrics=['accuracy'])
    return model


# In[35]:


model = make_model()


# ## Train the Model

# In[36]:


from keras import callbacks
early_stop = callbacks.EarlyStopping(
        monitor="val_accuracy",
        patience=10,
        verbose=1,
        mode="max",
        restore_best_weights=True,
     )

history = model.fit(
    train,
    validation_data=val,
    epochs = 45,
    callbacks=[early_stop],
)


# In[37]:


plot_his(history)


# In[38]:


# Save the model in HDF5 format
model.save('eye_disease_model.h5')



# ## Evaluating the model on test set

# In[39]:


y_pred = np.argmax(model.predict(test_set['images']), 1)


# In[40]:


print(classification_report(y_true, y_pred, target_names = class_names))


# In[41]:


cm = confusion_matrix(y_true, y_pred)
plt.figure(figsize=(12, 8))
sns.heatmap(cm, annot=True, vmin=0, fmt='g', cmap='Blues', cbar=False)
plt.xticks(np.arange(4)+.5, class_names, rotation=90)
plt.yticks(np.arange(4)+.5, class_names, rotation=0)
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.title("Confusion Matrix")


# In[ ]:




