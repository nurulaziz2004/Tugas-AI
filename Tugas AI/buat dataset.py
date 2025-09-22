import os
import random
import time
import pandas as pd

# Lokasi file dataset
current_folder = os.getcwd()
path_dataset = os.path.join(current_folder, "dataset_motor_realtime.csv")

# Jumlah data yang ingin dikumpulkan
max_data = 2000   # bisa dianggap simulasi 2000 detik sensor
interval = 0.01   # jeda antar data (detik) → kecil biar cepat, bisa diset lebih besar

# Buat header jika file belum ada
if not os.path.exists(path_dataset):
    with open(path_dataset, "w") as f:
        f.write("tegangan,arus,suhu,label\n")

# Fungsi simulasi sensor
def generate_sensor_data():
    # Tegangan normal di sekitar 220 ±10
    tegangan = random.gauss(220, 5)
    # Arus normal di sekitar 3A ±2
    arus = random.gauss(3, 1.5)
    # Suhu normal di sekitar 40°C ±10
    suhu = random.gauss(40, 8)

    # Tambahkan kemungkinan gangguan
    if random.random() < 0.05:   # 5% gangguan tegangan
        tegangan += random.uniform(-30, 30)
    if random.random() < 0.05:   # 5% lonjakan arus
        arus += random.uniform(5, 15)
    if random.random() < 0.05:   # 5% overheat
        suhu += random.uniform(20, 50)

    # Tentukan label: 0=Sehat, 1=Bermasalah
    if (tegangan < 210 or tegangan > 230) or (arus > 8.0) or (suhu > 80.0):
        label = 1
    else:
        label = 0

    return round(tegangan, 2), round(arus, 2), round(suhu, 2), label

# Loop simulasi data
for i in range(max_data):
    tegangan, arus, suhu, label = generate_sensor_data()
    data_baris = f"{tegangan},{arus},{suhu},{label}\n"

    with open(path_dataset, "a") as f:
        f.write(data_baris)

    print(f"Data {i+1}/{max_data} → {data_baris.strip()}")

    # jeda antar data (supaya terasa realtime)
    time.sleep(interval)

print("\nDataset realtime selesai disimpan di:", path_dataset)
