import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.models import Model
from tensorflow.keras.layers import Dense, GlobalAveragePooling2D, Dropout
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.optimizers import Adam
import os

# --- 1. KONFIGURASI ---
TRAIN_DIR = 'train'
TEST_DIR = 'test'
# MobileNetV2 butuh gambar ukuran minimal segini agar optimal
IMG_SHAPE = (160, 160) 
BATCH_SIZE = 32

# --- 2. DATA PREPROCESSING (TRANSFER LEARNING) ---
# Kita pakai 'preprocess_input' bawaan MobileNet supaya gambar kita
# diterjemahkan dengan cara yang sama seperti saat MobileNet belajar dulu.

train_datagen = ImageDataGenerator(
    preprocessing_function=tf.keras.applications.mobilenet_v2.preprocess_input,
    rotation_range=20,
    width_shift_range=0.2,
    height_shift_range=0.2,
    shear_range=0.2,
    zoom_range=0.2,
    horizontal_flip=True,
    fill_mode='nearest'
)

test_datagen = ImageDataGenerator(
    preprocessing_function=tf.keras.applications.mobilenet_v2.preprocess_input
)

train_generator = train_datagen.flow_from_directory(
    TRAIN_DIR,
    target_size=IMG_SHAPE,
    batch_size=BATCH_SIZE,
    class_mode='categorical'
)

validation_generator = test_datagen.flow_from_directory(
    TEST_DIR,
    target_size=IMG_SHAPE,
    batch_size=BATCH_SIZE,
    class_mode='categorical'
)

# --- 3. MEMBANGUN MODEL (JURUS RAHASIA) ---

# Ambil Base Model MobileNetV2 (Otak utamanya)
# include_top=False artinya kita buang bagian klasifikasi aslinya (1000 benda umum),
# kita cuma ambil kemampuan dia melihat bentuk/tekstur.
base_model = MobileNetV2(input_shape=IMG_SHAPE + (3,),
                         include_top=False,
                         weights='imagenet')

# Bekukan base_model supaya ilmunya tidak hilang/rusak saat kita train
base_model.trainable = False

# Buat "Kepala" baru khusus untuk Kucing kamu
x = base_model.output
x = GlobalAveragePooling2D()(x)
x = Dense(256, activation='relu')(x) # Layer berpikir
x = Dropout(0.2)(x)                  # Mencegah menghafal mati
predictions = Dense(len(train_generator.class_indices), activation='softmax')(x)

model = Model(inputs=base_model.input, outputs=predictions)

# --- 4. COMPILE & TRAIN ---
# Kita pakai learning rate kecil (0.0001) biar belajarnya teliti
model.compile(optimizer=Adam(learning_rate=0.0001),
              loss='categorical_crossentropy',
              metrics=['accuracy'])

print("\nSedang melatih model dengan Transfer Learning... (Tunggu ya!)")
history = model.fit(
    train_generator,
    epochs=20,  # 20 Epoch biasanya sudah CUKUP untuk tembus akurasi tinggi
    validation_data=validation_generator,
    verbose=1
)

# --- 5. SIMPAN MODEL ---
model.save('model_kucing_pro.keras') # Kita simpan dengan nama baru
print("\nSelesai! Model disimpan sebagai 'model_kucing_pro.keras'")