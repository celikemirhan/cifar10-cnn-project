import numpy as np
import matplotlib.pyplot as plt
from tensorflow.keras.datasets import cifar10
from tensorflow.keras.utils import to_categorical
from tensorflow.keras.models import Sequential # sıralı model
from tensorflow.keras.layers import Conv2D,MaxPooling2D #Feature Extraction
from tensorflow.keras.layers import Dense,Flatten,Dropout #classification
from tensorflow.keras.optimizers import RMSprop
from tensorflow.keras.preprocessing.image import ImageDataGenerator

from sklearn.metrics import classification_report

import warnings

warnings.filterwarnings("ignore")

class_labels = ["Airplane","Automobile","Bird","Cat","Deer","Dog","Frog","Horse","Ship","Truck"]
(x_train,y_train),(x_test,y_test) = cifar10.load_data()
fig,axes = plt.subplots(1,5,figsize= (15,10))

for i in range(5):
    axes[i].imshow(x_train[i])
    label = class_labels[int(y_train[i])]
    axes[i].set_title(label)
    axes[i].axis("off")
plt.show()

#veri seti islemleri preprocess



x_train = x_train.astype("float32")/255
x_test = x_test.astype("float32")/255

y_train = to_categorical(y_train,10)
y_test= to_categorical(y_test,10)




#veri arttırımı

datagen = ImageDataGenerator(rotation_range = 20,
                             width_shift_range = 0.2,
                             height_shift_range = 0.2,
                             shear_range = 0.2,
                             zoom_range = 0.2,
                             horizontal_flip = True,
                             fill_mode = "nearest"
                             )

datagen.fit(x_train)



#create compile train model

model = Sequential()

#CONV -> RELU -> CONV -> RELU -> POOLİNG -> DROPOUT Feature Extraction 
model.add(Conv2D(32,(3,3),padding = "same",activation = "relu",input_shape = x_train.shape[1:]))
model.add(Conv2D(32,(3,3),activation ="relu"))
model.add(MaxPooling2D(pool_size = (2,2)))
model.add(Dropout(0.25)) #baglantilari yüzde 25 kapat


#CONV -> RELU -> CONV -> RELU -> POOLİNG -> DROPOUT Feature Extraction 

model.add(Conv2D(64,(3,3),padding = "same",activation ="relu"))
model.add(Conv2D(64,(3,3),activation ="relu"))
model.add(MaxPooling2D(pool_size = (2,2)))
model.add(Dropout(0.25))


# FLATTEN -> DENSE -> RELU -> DROPOUT -> DENSE

model.add(Flatten())#vektor 
model.add(Dense(512,activation = "relu"))
model.add(Dropout(0.5))
model.add(Dense(10,activation = "softmax"))

model.summary()

#derleme

model.compile(optimizer = RMSprop(learning_rate = 0.0001,decay = 1e-6),loss = "categorical_crossentropy",metrics = ["accuracy"])

#training

model.fit(datagen.flow(x_train,y_train,batch_size = 64),epochs = 50,validation_data = (x_test,y_test))

#test

y_pred  =  model.predict(x_test)
y_pred_class = np.argmax(y_pred,axis = 1)
y_true = np.argmax(y_test,axis = 1)

report = classification_report(y_true, y_pred_class,target_names=class_labels)

print(report)
