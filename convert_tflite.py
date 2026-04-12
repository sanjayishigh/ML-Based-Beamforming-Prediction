import tensorflow as tf
import os

models_dir = './models'
for fn in os.listdir(models_dir):
    if fn.endswith('.keras'):
        path = os.path.join(models_dir, fn)
        print(f"Converting {path}...")
        model = tf.keras.models.load_model(path)
        converter = tf.lite.TFLiteConverter.from_keras_model(model)
        tflite_model = converter.convert()
        tflite_path = path.replace('.keras', '.tflite')
        with open(tflite_path, 'wb') as f:
            f.write(tflite_model)
        print(f"Saved {tflite_path}")
