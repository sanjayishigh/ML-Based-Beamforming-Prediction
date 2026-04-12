import deepmimo as dm
import numpy as np

SCENARIO = "city_16_sanfrancisco_3p5"
print("Loading channels_cache...")
cache = np.load("channels_cache.npz")
print("Loading DeepMIMO dataset...")
dataset = dm.load(SCENARIO)

data_to_save = {}
for i in range(len(dataset)):
    data_to_save[f'bs_{i}'] = cache[f'bs_{i}']
    data_to_save[f'bs_{i}_tx_pos'] = dataset[i].tx_pos
    data_to_save[f'bs_{i}_rx_pos'] = dataset[i].rx_pos

print("Saving light_cache.npz...")
np.savez_compressed("light_cache.npz", **data_to_save)
print("Done!")
