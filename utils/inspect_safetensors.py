from safetensors.torch import load_file
import itertools

checkpoint_path = "./models/sd_xl_base_1.0.safetensors"

# 只读取前 100 个 key
print("Loading keys...")
state_dict = load_file(checkpoint_path)
keys = list(state_dict.keys())

print(f"Total keys: {len(keys)}")
print("First 20 keys:")
for k in keys[:20]:
    print(k)

# 寻找看起来像 text encoder 的 key
print("\nSearching for text encoder keys...")
te1_keys = [k for k in keys if "conditioner.embedders.0" in k]
te2_keys = [k for k in keys if "conditioner.embedders.1" in k]

print(f"TE1 keys count: {len(te1_keys)}")
if te1_keys:
    print(f"Example TE1 key: {te1_keys[0]}")

print(f"TE2 keys count: {len(te2_keys)}")
if te2_keys:
    print(f"Example TE2 key: {te2_keys[0]}")
