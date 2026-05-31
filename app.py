import json
import os
import time
import numpy as np
import sounddevice as sd
import torch
from transformers import AutoFeatureExtractor, AutoModelForAudioXVector

class BaseDatosVoces:
    """Maneja la persistencia de los vectores de voz en JSON."""
    def __init__(self, archivo_path="huellas_voz_db.json"):
        self.archivo_path = archivo_path
        self.usuarios = self.cargar_base_datos()

    def cargar_base_datos(self):
        if os.path.exists(self.archivo_path):
            try:
                with open(self.archivo_path, 'r') as f:
                    return json.load(f)
            except json.JSONDecodeError:
                print("[Advertencia] Archivo JSON corrupto. Se creará uno nuevo.")
        return []

    def guardar_base_datos(self):
        with open(self.archivo_path, 'w') as f:
            json.dump(self.usuarios, f, indent=4)

    def registrar_usuario(self, nombre, huella_voz):
        nuevo_id = len(self.usuarios) + 1
        nuevo_usuario = {
            "id": nuevo_id,
            "nombre": nombre,
            "huella_voz": huella_voz.tolist()
        }
        self.usuarios.append(nuevo_usuario)
        self.guardar_base_datos()
        print(f"\n[ÉXITO] Nuevo usuario registrado: {nombre} (ID: {nuevo_id})")
        return nuevo_usuario

class CodificadorVoz:
    """Maneja la IA usando un modelo estrictamente biométrico (X-Vectors)."""
    def __init__(self):
        print("Cargando modelo biométrico (UniSpeech-SAT X-Vector)...")
        # Este modelo está entrenado ESPECÍFICAMENTE para verificación de hablantes (Speaker Verification - sv)
        self.modelo_id = "microsoft/unispeech-sat-base-plus-sv"
        self.extractor = AutoFeatureExtractor.from_pretrained(self.modelo_id)
        self.model = AutoModelForAudioXVector.from_pretrained(self.modelo_id)
        print("Modelo cargado correctamente.\n")

    def obtener_huella(self, audio_array, fs=16000):
        """Extrae el X-Vector (huella dactilar de la voz)."""
        inputs = self.extractor(audio_array, sampling_rate=fs, return_tensors="pt", padding=True)
        
        with torch.no_grad():
            outputs = self.model(**inputs)
            # A diferencia del modelo anterior, este tiene una salida dedicada llamada 'embeddings'
            # que aísla la identidad matemática del hablante.
            embedding = outputs.embeddings.squeeze().numpy()
            
        return embedding

    @staticmethod
    def calcular_similitud(huella1, huella2):
        """Compara dos huellas usando similitud de coseno."""
        h1, h2 = np.array(huella1), np.array(huella2)
        norma = np.linalg.norm(h1) * np.linalg.norm(h2)
        if norma == 0: return 0.0
        return float(np.dot(h1, h2) / norma)
    
class GestorAudio:
    """Captura el audio en vivo y detecta si hay voz o es solo silencio."""
    def __init__(self, frecuencia=16000, duracion=3):
        self.frecuencia = frecuencia
        self.duracion = duracion
        self.UMBRAL_VOLUMEN = 0.02 # Si el volumen promedio es menor a esto, es silencio

    def grabar_audio(self):
        print("\r[Micro] Escuchando (habla ahora)...", end="")
        # Grabamos directamente en formato float32 (el que usa la IA) para evitar conversiones
        grabacion = sd.rec(int(self.duracion * self.frecuencia), samplerate=self.frecuencia, channels=1, dtype='float32')
        sd.wait()
        
        audio_plano = grabacion.flatten()
        volumen_promedio = np.mean(np.abs(audio_plano))
        
        # Filtro antidistorsión y silencio
        if volumen_promedio < self.UMBRAL_VOLUMEN:
            return None # No hay suficiente ruido para que sea una voz
            
        return audio_plano

class ReconocedorVozManejador:
    def __init__(self):
        self.bd = BaseDatosVoces()
        self.ia = CodificadorVoz()
        self.micro = GestorAudio(duracion=3)
        # Umbral recomendado para X-Vectors
        self.UMBRAL_SIMILITUD = 0.65 

    def identificar_o_registrar(self):
        audio_array = self.micro.grabar_audio()
        
        if audio_array is None:
            print("\r[Micro] Silencio detectado. Esperando...    ", end="")
            return

        print("\n[IA] Procesando huella de voz...")
        huella_actual = self.ia.obtener_huella(audio_array)
        
        mejor_similitud = -1
        usuario_detectado = None

        for usuario in self.bd.usuarios:
            similitud = self.ia.calcular_similitud(huella_actual, usuario["huella_voz"])
            if similitud > mejor_similitud:
                mejor_similitud = similitud
                usuario_detectado = usuario

        # Lógica de decisión MODIFICADA para mostrarte los datos reales
        if mejor_similitud >= self.UMBRAL_SIMILITUD and usuario_detectado:
            print(f"-> VERIFICADO: Está hablando {usuario_detectado['nombre']} (Certeza: {mejor_similitud:.4f})")
        else:
            # Ahora te dirá EXACTAMENTE qué grado de similitud obtuvo con la mejor coincidencia
            print(f"-> Voz DESCONOCIDA. (La mejor coincidencia fue {mejor_similitud:.4f}, pero requiere {self.UMBRAL_SIMILITUD})")
            nuevo_nombre = f"usuario_{len(self.bd.usuarios) + 1}"
            self.bd.registrar_usuario(nuevo_nombre, huella_actual)

    def ejecutar_bucle_en_vivo(self):
        print("\n=== SISTEMA DE RECONOCIMIENTO EN VIVO ===")
        print("-> Listo para registrar o identificar.")
        print("-> Presiona Ctrl+C para salir.\n")
        try:
            while True:
                self.identificar_o_registrar()
                time.sleep(0.2)
        except KeyboardInterrupt:
            print("\n\n[Sistema] Detenido por el usuario. Datos guardados en JSON.")

if __name__ == "__main__":
    manejador = ReconocedorVozManejador()
    manejador.ejecutar_bucle_en_vivo()