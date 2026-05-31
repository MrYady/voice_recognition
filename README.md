# voice_recognition
Sistema biométrico de reconocimiento de voz en tiempo real con Python. Utiliza IA (X-Vectors) para identificar hablantes mediante su huella vocal única.
Arquitectura del Software
El código se divide en cuatro clases principales con responsabilidades aisladas:

BaseDatosVoces: Se encarga de la carga, validación, serialización y escritura del archivo JSON que actúa como base de datos local.

CodificadorVoz: Gestiona el ciclo de vida del modelo de IA. Convierte señales de audio continuas en vectores X-Vector únicos y expone el método matemático de similitud.

GestorAudio: Controla la interfaz del hardware del micrófono (sounddevice), normaliza las muestras a la frecuencia requerida (16kHz) y descarta tramos que no superen el nivel de energía umbral.

ReconocedorVozManejador: Orquestador principal que ejecuta el bucle continuo del programa, evalúa las condiciones de aceptación y toma la decisión de verificar o registrar una identidad.

📋 Requisitos del Entorno
Dependencias de Hardware y Sistema Operativo
Micrófono funcional configurado como dispositivo de captura predeterminado.

Windows Note (Modo Desarrollador): Es altamente recomendable activar el "Modo Desarrollador" en la configuración de Windows para permitir que la caché de Hugging Face gestione correctamente las referencias a los pesos del modelo sin requerir privilegios de administrador elevados.

Librerías de Python
El entorno virtual requiere las siguientes librerías instaladas de forma estricta:

Bash
pip install sounddevice numpy torch transformers

⚙️ Configuración y Calibración
Dentro de la clase ReconocedorVozManejador y GestorAudio, existen parámetros clave que se pueden ajustar según el entorno acústico:

self.UMBRAL_SIMILITUD = 0.85: Define la tolerancia del sistema. Valores entre 0.82 y 0.88 son óptimos para el modelo UniSpeech-SAT. Si el sistema te registra múltiples veces como usuario nuevo, reduce ligeramente este valor.

self.UMBRAL_VOLUMEN = 0.02: Sensibilidad del micrófono para ignorar el ruido ambiental pasivo (como el sonido de ventiladores). Incrementa este valor si el sistema intenta procesar el silencio.

duracion = 3: Tiempo en segundos de cada ventana de escucha en vivo. 3 segundos provee el balance ideal entre velocidad de respuesta y cantidad de información fonética para la IA.

🚀 Instrucciones de Uso
Clona este repositorio en tu máquina local:

Bash
git clone [https://github.com/tu-usuario/reconocimiento-voz-biometrico.git](https://github.com/tu-usuario/reconocimiento-voz-biometrico.git)
cd reconocimiento-voz-biometrico
Asegúrate de que tu entorno virtual esté activo e instala las dependencias obligatorias.

Ejecuta el script principal:

Bash
python app.py
Flujo del programa:

Al iniciar, verás mensajes confirmando la carga del extractor y los pesos de la red neuronal.

El programa imprimirá [Micro] Escuchando (habla ahora)....

Al hablar por primera vez, el sistema detectará que la base de datos está vacía (o no contiene tu firma) y creará de manera automática el registro usuario_1.

En las siguientes iteraciones, si continúas hablando, el sistema imprimirá la certeza matemática y confirmará tu identidad con la etiqueta: -> VERIFICADO: Está hablando usuario_1.

Para detener de manera segura el bucle de escucha, presiona Ctrl + C en tu terminal. Todos los cambios pendientes se guardarán de forma íntegra en el archivo JSON.
"""
