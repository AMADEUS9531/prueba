# Laboratorio 3 - Adquisición de EMG con BITalino

## EMG - Biceps Braquial

En esta sección se presentan las gráficas de la señal EMG adquirida del músculo bíceps braquial en dos condiciones experimentales:

1. Reposo  
2. Movimiento fuerte con oposición

Para cada condición se muestra:
- Señal EMG original
- Señal EMG filtrada
- Densidad espectral de potencia mediante Welch
- Espectro de frecuencias mediante FFT

## 1. Reposo

import numpy as np
import matplotlib.pyplot as plt
from scipy.signal import butter, filtfilt, welch, iirnotch

# Función filtro pasa-banda
def filtro_pasabanda(senal, f_muestreo, frec_baja=20.0, frec_alta=450.0, orden=4):
    nyquist = 0.5 * f_muestreo
    bajo = frec_baja / nyquist
    alto = frec_alta / nyquist
    b, a = butter(orden, [bajo, alto], btype="band")
    return filtfilt(b, a, senal)

# Función filtro notch (60 Hz)
def filtro_notch(senal, f_muestreo, frec_notch=60.0, Q=30.0):
    nyquist = 0.5 * f_muestreo
    w0 = frec_notch / nyquist
    b, a = iirnotch(w0, Q)
    return filtfilt(b, a, senal)

# Cargar archivo
ruta = r"C:\Users\ASUS\Desktop\INTRODUCCIÓN A  SEÑALES\Biceps\biceps_reposo.txt"
datos = np.loadtxt(ruta, comments="#")
emg_reposo = datos[:, -1]   # señal EMG en la última columna

# Variables de la señal
fs = 1000
tiempo_reposo = np.linspace(0, len(emg_reposo) / fs, len(emg_reposo))

# Señal original
plt.figure(figsize=(10, 4))
plt.plot(tiempo_reposo, emg_reposo, color="#00008B", linewidth=0.4)
plt.title("Señal EMG original - Biceps reposo")
plt.xlabel("Tiempo (s)")
plt.ylabel("Amplitud (uV)")
plt.grid()
plt.show()

# Aplicación de filtros
emg_reposo_filtrada = filtro_pasabanda(emg_reposo, fs)
emg_reposo_filtrada = filtro_notch(emg_reposo_filtrada, fs, frec_notch=60.0, Q=30.0)

# Señal filtrada
plt.figure(figsize=(10, 4))
plt.plot(tiempo_reposo, emg_reposo_filtrada, color="#006400", linewidth=0.4)
plt.title("Señal EMG filtrada - Biceps reposo")
plt.xlabel("Tiempo (s)")
plt.ylabel("Amplitud (uV)")
plt.grid()
plt.show()

# Welch
frecs_reposo, psd_reposo = welch(emg_reposo_filtrada, fs, nperseg=1024)
plt.figure(figsize=(10, 4))
plt.semilogy(frecs_reposo, psd_reposo, color="purple")
plt.title("Densidad espectral de potencia (Welch) - Biceps reposo")
plt.xlabel("Frecuencia (Hz)")
plt.ylabel("PSD (uV²/Hz)")
plt.xlim(0, 500)
plt.grid()
plt.show()

# FFT
fft_vals_reposo = np.fft.rfft(emg_reposo_filtrada)
fft_freqs_reposo = np.fft.rfftfreq(len(emg_reposo_filtrada), 1/fs)

plt.figure(figsize=(10, 4))
plt.plot(fft_freqs_reposo, np.abs(fft_vals_reposo), color="darkred", linewidth=0.6)
plt.title("Espectro de frecuencias (FFT) - Biceps reposo")
plt.xlabel("Frecuencia (Hz)")
plt.ylabel("Amplitud")
plt.xlim(0, 500)
plt.grid()
plt.show()



## 2. Movimiento fuerte con oposición


import numpy as np
import matplotlib.pyplot as plt
from scipy.signal import butter, filtfilt, welch, iirnotch

# Función filtro pasa-banda
def filtro_pasabanda(senal, f_muestreo, frec_baja=20.0, frec_alta=450.0, orden=4):
    nyquist = 0.5 * f_muestreo
    bajo = frec_baja / nyquist
    alto = frec_alta / nyquist
    b, a = butter(orden, [bajo, alto], btype="band")
    return filtfilt(b, a, senal)

# Función filtro notch (60 Hz)
def filtro_notch(senal, f_muestreo, frec_notch=60.0, Q=30.0):
    nyquist = 0.5 * f_muestreo
    w0 = frec_notch / nyquist
    b, a = iirnotch(w0, Q)
    return filtfilt(b, a, senal)

# Cargar archivo
ruta = r"C:\Users\ASUS\Desktop\INTRODUCCIÓN A  SEÑALES\Biceps\biceps_oposicion.txt"
datos = np.loadtxt(ruta, comments="#")
emg_oposicion = datos[:, -1]   # señal EMG en la última columna

# Variables de la señal
fs = 1000
tiempo_oposicion = np.linspace(0, len(emg_oposicion) / fs, len(emg_oposicion))

# Señal original
plt.figure(figsize=(10, 4))
plt.plot(tiempo_oposicion, emg_oposicion, color="#00008B", linewidth=0.4)
plt.title("Señal EMG original - Biceps movimiento fuerte con oposición")
plt.xlabel("Tiempo (s)")
plt.ylabel("Amplitud (uV)")
plt.grid()
plt.show()

# Aplicación de filtros
emg_oposicion_filtrada = filtro_pasabanda(emg_oposicion, fs)
emg_oposicion_filtrada = filtro_notch(emg_oposicion_filtrada, fs, frec_notch=60.0, Q=30.0)

# Señal filtrada
plt.figure(figsize=(10, 4))
plt.plot(tiempo_oposicion, emg_oposicion_filtrada, color="#006400", linewidth=0.4)
plt.title("Señal EMG filtrada - Biceps movimiento fuerte con oposición")
plt.xlabel("Tiempo (s)")
plt.ylabel("Amplitud (uV)")
plt.grid()
plt.show()

# Welch
frecs_oposicion, psd_oposicion = welch(emg_oposicion_filtrada, fs, nperseg=1024)

plt.figure(figsize=(10, 4))
plt.semilogy(frecs_oposicion, psd_oposicion, color="purple")
plt.title("Densidad espectral de potencia (Welch) - Biceps movimiento fuerte con oposición")
plt.xlabel("Frecuencia (Hz)")
plt.ylabel("PSD (uV²/Hz)")
plt.xlim(0, 500)
plt.grid()
plt.show()

# FFT
fft_vals_oposicion = np.fft.rfft(emg_oposicion_filtrada)
fft_freqs_oposicion = np.fft.rfftfreq(len(emg_oposicion_filtrada), 1/fs)
fft_amp_oposicion = np.abs(fft_vals_oposicion)

plt.figure(figsize=(10, 4))
plt.plot(fft_freqs_oposicion, fft_amp_oposicion, linewidth=0.6, color="orange")
plt.title("Espectro de frecuencias (FFT) - Biceps movimiento fuerte con oposición")
plt.xlabel("Frecuencia (Hz)")
plt.ylabel("Amplitud")
plt.xlim(0, 500)
plt.grid()
plt.show()
