### Generate Model


import tensorflow as tf
import json
import subprocess
import sys
import re
from math import isfinite
from textwrap import dedent
import numpy as np
import mltk
from time import perf_counter
from tempfile import TemporaryDirectory
from pathlib import Path


def estimate_macs(k, c, input_shape, num_class):
    """Count depthwise, pointwise and dense MACs in BuildModelwithSpecs."""
    if len(input_shape) != 2 or any(dim is None for dim in input_shape):
        return None
    length, channels = map(int, input_shape)
    filters = int(k)
    macs = length * channels * (3 + filters)
    for _ in range(c):
        if length <= 1 or filters <= 1:
            break
        length //= 2
        channels, filters = filters, int(filters * 1.5)
        macs += length * channels * (3 + filters)
    dense_units = int(filters * 1.5)
    return macs + dense_units * (filters + num_class)


def get_ondevice_hardware_attributes(m, ds, model_path, timings=None):
        start = perf_counter()
        
        def representative_dataset():
            for input_value in tf.data.Dataset.from_tensor_slices(ds[0]).batch(1).take(100):
                yield [tf.dtypes.cast(input_value, tf.float32)]

       

        converter = tf.lite.TFLiteConverter.from_keras_model(m)
        converter.optimizations = [tf.lite.Optimize.DEFAULT]
        converter.representative_dataset = representative_dataset
        converter.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
        #converter.inference_input_type = tf.uint8
        #converter.inference_output_type = tf.uint8
        tflite_quant_model = converter.convert()

        with open(model_path, 'wb') as f:
            f.write(tflite_quant_model)

        command = ["mltk", "profile", str(model_path)]
        if timings is not None:
            timings["conversion"] += perf_counter() - start
        log = ""
        try:
            completed_process = subprocess.run(command, check=True, capture_output=True, text=True)
            log = completed_process.stdout
            print(log)

        except subprocess.CalledProcessError as e:
            print("Error:", e)

        return log



def parse_ondevice_hardware_attributes(log):

    ram_value = re.search(r'RAM, Runtime Memory Size \(bytes\): (\d+\.\d+)(k|M)', log)
    flash_value = re.search(r'Flash, Model File Size \(bytes\): (\d+\.\d+)(k|M)', log)
    mac_value = re.search(r'Multiply-Accumulate Count: (\d+\.\d+)(k|M)', log)

    
    ram = flash = macc = -1

    if ram_value:
        ram_size, ram_unit = ram_value.group(1), ram_value.group(2)
        ram = float(ram_size)
        if ram_unit == 'M':
            ram *= 1000000
        elif ram_unit == 'k':
            ram *= 1000

    if flash_value:
        flash_size, flash_unit = flash_value.group(1), flash_value.group(2)
        flash = float(flash_size)
        if flash_unit == 'M':
            flash *= 1000000
        elif flash_unit == 'k':
            flash *= 1000

    if mac_value:
        mac_size, mac_unit = mac_value.group(1), mac_value.group(2)
        macc = float(mac_size)
        if mac_unit == 'M':
            macc *= 1000000
        elif mac_unit == 'k':
            macc *= 1000


    return ram, flash, macc 

def has_valid_profile(specs):
    return all(isfinite(value) and value >= 0 for value in specs.values())


def profile_at_ram_limit(ram_limit, model_path):
    # Run the simulator in a child process so a native crash can't stop the search.
    profile_code = dedent("""
        import json
        import sys
        from mltk.core import profile_model

        report = profile_model(
            sys.argv[1], runtime_buffer_size=int(sys.argv[2]), post_process=False
        )
        print(json.dumps([
            int(report.runtime_memory_bytes), int(report.flatbuffer_size), int(report.macs)
        ]))
    """)
    try:
        result = subprocess.run(
            [sys.executable, "-c", profile_code, str(model_path), str(int(ram_limit))],
            check=True, capture_output=True, text=True, timeout=30,
        )
        return tuple(json.loads(result.stdout.strip().rpartition("\n")[2]))
    except (subprocess.CalledProcessError, subprocess.TimeoutExpired, json.JSONDecodeError) as error:
        print(f"Profiler retry failed: {error}")
        return -1, -1, -1


def evaluate_hardware_requirements(model, ds, ram_limit=None, timings=None):
    start = perf_counter()
    previous_conversion = timings["conversion"] if timings is not None else 0
    with TemporaryDirectory() as folder:
        model_path = Path(folder) / "test.tflite"
        log = get_ondevice_hardware_attributes(model, ds, model_path, timings)
        ram, flash, macc = parse_ondevice_hardware_attributes(log)
        if ram_limit is not None and not has_valid_profile({"ram": ram, "flash": flash, "macc": macc}):
            print(f"Retrying profile with a {int(ram_limit)}-byte RAM arena")
            ram, flash, macc = profile_at_ram_limit(ram_limit, model_path)
            print(f"Profiler retry readings: RAM={ram}, flash={flash}, MACs={macc}")
    if timings is not None:
        timings["profiling"] += perf_counter() - start - (timings["conversion"] - previous_conversion)
    return ram, flash, macc





def BuildModelwithSpecs(k,c,num_class = 2 , ds = None ,  input_shape = (1,60,6),learning_rate = 0.0001 , lossf=1, *, ram_limit=None, timings=None):


    start = perf_counter()
    print("@          k,c,num_class : ",k,c,num_class)

    kernel_size = 3
    pool_size = 2
    

    non_strideable = False


    inputs = tf.keras.Input(input_shape)

    
    # convolutional base
    n = k
    multiplier = 1.5

    # first convolutional layer
    x = tf.keras.layers.SeparableConv1D(n, kernel_size, activation='relu', padding='same')(inputs)

   
    

    # adding cells
    for i in range(1, c + 1) :
        if x.shape[1] <= 1 or x.shape[2] <= 1 :
            non_strideable = True
            break

        n = int(n * multiplier)
        
        x = tf.keras.layers.MaxPool1D(pool_size=2)(x)
        x =  tf.keras.layers.SeparableConv1D(n, kernel_size, activation='relu', padding='same')(x)
        
    # classifier
    x = tf.keras.layers.GlobalAveragePooling1D()(x)
    n = int(n * multiplier)
    x = tf.keras.layers.Dense(n, activation='relu')(x)
    outputs = tf.keras.layers.Dense(num_class, activation='softmax')(x)

    # model building
    model = tf.keras.Model(inputs=inputs, outputs=outputs)

    opt = tf.keras.optimizers.Adam(learning_rate=learning_rate)
    loss = 'sparse_categorical_crossentropy'
    if lossf == 1 : # category
        loss = 'categorical_crossentropy'

    model.compile(optimizer=opt,
            loss=loss ,
            metrics=['accuracy'])

    model.summary()

    if timings is not None:
        timings["building"] += perf_counter() - start
    ram, flash, macc = evaluate_hardware_requirements(model, ds, ram_limit, timings)

    return model, ram, flash, macc 



#def ModelTraning(model,train_data, val_data, epochs=3):
def ModelTraning(
    model, train_ds, val_ds=None, epochs=3, *, validation_history=None, stop_after_epoch=None
):
    
    hist = []
    file_path = "best_model.h5"
    checkpoint = tf.keras.callbacks.ModelCheckpoint(file_path, monitor='val_accuracy', verbose=1, save_best_only=True, mode='max')
    #early =  tf.keras.callbacks.EarlyStopping(monitor="val_accuracy", mode="max", patience=5, verbose=2)
    redonplat =  tf.keras.callbacks.ReduceLROnPlateau(monitor="val_accuracy", mode="max", patience=3, verbose=2)
    if val_ds is None:
        validation = {"validation_split": 0.15}
        callbacks = []
    else:
        validation = {"validation_data": (val_ds[0], val_ds[1])}
        callbacks = [checkpoint, redonplat]

    if stop_after_epoch is not None:
        epoch_scores = []

        def check_for_stop(epoch, logs):
            epoch_scores.append(logs["val_accuracy"])
            if stop_after_epoch(epoch_scores):
                model.stop_training = True

        callbacks.append(tf.keras.callbacks.LambdaCallback(on_epoch_end=check_for_stop))

    hist = model.fit(
        train_ds[0], train_ds[1], epochs=epochs, verbose=True,
        callbacks=callbacks or None, **validation,
    )
    validation_accuracy = hist.history['val_accuracy']
    if validation_history is not None:
        validation_history.extend(validation_accuracy)
    max_val_acc = np.around(np.amax(validation_accuracy), decimals=3)
    return max_val_acc



def CheckFeasible(constraints_specs,current_specs):
    if not has_valid_profile(current_specs):
        return False
    ram = current_specs["ram"] <= constraints_specs["ram"]
    flash = current_specs["flash"] <= constraints_specs["flash"] 
    macc = current_specs["macc"] <= constraints_specs["macc"]
    return ram and flash and macc
