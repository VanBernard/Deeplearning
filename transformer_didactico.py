import torch
import torch.nn as nn
import math

# ======================================================================================
# 1. BLOQUE DE CONSTRUCCIÓN: ATENCIÓN MULTI-CABEZA (MULTI-HEAD ATTENTION)
# ======================================================================================
# La atención es el mecanismo que permite al modelo ponderar la importancia de diferentes
# palabras en la secuencia de entrada al procesar una palabra específica.
# La "Atención Multi-Cabeza" lo hace en paralelo múltiples veces, permitiendo que el modelo
# se enfoque en diferentes partes de la secuencia para diferentes propósitos.

class AtencionMultiCabeza(nn.Module):
    def __init__(self, d_model, num_cabezas):
        """
        Args:
            d_model (int): La dimensionalidad del modelo (el tamaño de los embeddings).
            num_cabezas (int): El número de cabezas de atención.
        """
        super(AtencionMultiCabeza, self).__init__()
        # Aseguramos que la dimensionalidad del modelo sea divisible por el número de cabezas
        assert d_model % num_cabezas == 0, "d_model debe ser divisible por num_cabezas"

        self.d_model = d_model
        self.num_cabezas = num_cabezas
        self.d_k = d_model // num_cabezas  # Dimensión de cada cabeza

        # Capas lineales para transformar las entradas: Query, Key, Value
        self.W_q = nn.Linear(d_model, d_model) # Capa para la Consulta (Query)
        self.W_k = nn.Linear(d_model, d_model) # Capa para la Clave (Key)
        self.W_v = nn.Linear(d_model, d_model) # Capa para el Valor (Value)
        self.W_o = nn.Linear(d_model, d_model) # Capa de salida

    def atencion_escalada_producto_punto(self, Q, K, V, mascara=None):
        """
        Calcula la atención usando la fórmula: Attention(Q, K, V) = softmax( (Q * K^T) / sqrt(d_k) ) * V
        """
        # (batch_size, num_cabezas, seq_len, d_k) @ (batch_size, num_cabezas, d_k, seq_len) -> (batch_size, num_cabezas, seq_len, seq_len)
        scores = torch.matmul(Q, K.transpose(-2, -1)) / math.sqrt(self.d_k)

        # Aplicamos una máscara si se proporciona.
        # La máscara se usa para evitar que el modelo "vea" posiciones futuras en la secuencia (en el decodificador)
        # o para ignorar el padding.
        if mascara is not None:
            scores = scores.masked_fill(mascara == 0, -1e9) # Rellenamos con un valor muy pequeño

        # Aplicamos softmax para obtener los pesos de atención (ponderaciones)
        pesos_atencion = torch.softmax(scores, dim=-1)

        # (batch_size, num_cabezas, seq_len, seq_len) @ (batch_size, num_cabezas, seq_len, d_k) -> (batch_size, num_cabezas, seq_len, d_k)
        output = torch.matmul(pesos_atencion, V)
        return output

    def forward(self, Q, K, V, mascara=None):
        batch_size = Q.size(0)

        # 1. Proyectar Q, K, V a través de las capas lineales
        # (batch_size, seq_len, d_model) -> (batch_size, seq_len, d_model)
        Q = self.W_q(Q)
        K = self.W_k(K)
        V = self.W_v(V)

        # 2. Reorganizar para múltiples cabezas
        # (batch_size, seq_len, d_model) -> (batch_size, num_cabezas, seq_len, d_k)
        Q = Q.view(batch_size, -1, self.num_cabezas, self.d_k).transpose(1, 2)
        K = K.view(batch_size, -1, self.num_cabezas, self.d_k).transpose(1, 2)
        V = V.view(batch_size, -1, self.num_cabezas, self.d_k).transpose(1, 2)

        # 3. Calcular la atención
        # context tiene la forma (batch_size, num_cabezas, seq_len, d_k)
        context = self.atencion_escalada_producto_punto(Q, K, V, mascara)

        # 4. Concatenar las cabezas y pasar por la capa de salida
        # (batch_size, num_cabezas, seq_len, d_k) -> (batch_size, seq_len, d_model)
        context = context.transpose(1, 2).contiguous().view(batch_size, -1, self.d_model)
        output = self.W_o(context)

        return output

# ======================================================================================
# 2. BLOQUE DE CONSTRUCCIÓN: RED CON ALIMENTACIÓN ADELANTE (POSITION-WISE FEED-FORWARD)
# ======================================================================================
# Después de la atención, cada posición en la secuencia pasa a través de una red neuronal
# simple (dos capas lineales con una activación ReLU en medio). Es "position-wise" porque
# la misma red se aplica a cada posición de forma independiente.

class RedConAlimentacionAdelante(nn.Module):
    def __init__(self, d_model, d_ff):
        """
        Args:
            d_model (int): Dimensionalidad del modelo.
            d_ff (int): Dimensión interna de la capa oculta. Típicamente es 4 * d_model.
        """
        super(RedConAlimentacionAdelante, self).__init__()
        self.capa_lineal_1 = nn.Linear(d_model, d_ff)
        self.capa_lineal_2 = nn.Linear(d_ff, d_model)
        self.relu = nn.ReLU()

    def forward(self, x):
        # (batch_size, seq_len, d_model) -> (batch_size, seq_len, d_ff) -> (batch_size, seq_len, d_model)
        return self.capa_lineal_2(self.relu(self.capa_lineal_1(x)))

# ======================================================================================
# 3. BLOQUE DE CONSTRUCCIÓN: CODIFICACIÓN POSICIONAL (POSITIONAL ENCODING)
# ======================================================================================
# Los Transformers no tienen una noción inherente del orden de la secuencia (a diferencia de las RNN).
# Para solucionar esto, inyectamos información sobre la posición de cada token en la secuencia.
# Usamos funciones sinusoidales (seno y coseno) de diferentes frecuencias.

class CodificacionPosicional(nn.Module):
    def __init__(self, d_model, max_len=5000):
        """
        Args:
            d_model (int): Dimensionalidad del modelo.
            max_len (int): Longitud máxima de la secuencia que el modelo puede manejar.
        """
        super(CodificacionPosicional, self).__init__()
        pe = torch.zeros(max_len, d_model)
        posicion = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1) # (max_len, 1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))

        pe[:, 0::2] = torch.sin(posicion * div_term) # Columnas pares
        pe[:, 1::2] = torch.cos(posicion * div_term) # Columnas impares

        # Añadimos una dimensión de batch para que sea compatible con las entradas
        pe = pe.unsqueeze(0) # (1, max_len, d_model)

        # `register_buffer` hace que `pe` sea parte del estado del módulo, pero no un parámetro a entrenar.
        self.register_buffer('pe', pe)

    def forward(self, x):
        # x tiene forma (batch_size, seq_len, d_model)
        # Añadimos la codificación posicional a la entrada
        # self.pe[:, :x.size(1)] selecciona las codificaciones para la longitud de la secuencia actual
        x = x + self.pe[:, :x.size(1)]
        return x

# ======================================================================================
# 4. COMPONIENDO: LA CAPA DEL CODIFICADOR (ENCODER LAYER)
# ======================================================================================
# Una capa del codificador consta de dos sub-capas principales:
# 1. Mecanismo de atención multi-cabeza.
# 2. Red con alimentación adelante (Feed-Forward).
# Alrededor de cada una de estas sub-capas, hay una conexión residual y una normalización de capa.

class CapaCodificador(nn.Module):
    def __init__(self, d_model, num_cabezas, d_ff, dropout=0.1):
        super(CapaCodificador, self).__init__()
        self.atencion_multi_cabeza = AtencionMultiCabeza(d_model, num_cabezas)
        self.ffn = RedConAlimentacionAdelante(d_model, d_ff)

        # Normalización de capa: normaliza las salidas de una capa para estabilizar el entrenamiento.
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, mascara):
        # 1. Sub-capa de atención multi-cabeza
        # La entrada x se usa como Q, K y V (atención sobre sí misma)
        atencion_output = self.atencion_multi_cabeza(x, x, x, mascara)
        # Conexión residual (sumar la entrada original) y normalización
        x = self.norm1(x + self.dropout(atencion_output))

        # 2. Sub-capa de red con alimentación adelante
        ffn_output = self.ffn(x)
        # Conexión residual y normalización
        x = self.norm2(x + self.dropout(ffn_output))

        return x

# ======================================================================================
# 5. COMPONIENDO: LA CAPA DEL DECODIFICADOR (DECODER LAYER)
# ======================================================================================
# La capa del decodificador es similar, pero tiene tres sub-capas:
# 1. Atención multi-cabeza "enmascarada" (para no ver el futuro).
# 2. Atención multi-cabeza sobre la salida del codificador.
# 3. Red con alimentación adelante.
# También con conexiones residuales y normalización.

class CapaDecodificador(nn.Module):
    def __init__(self, d_model, num_cabezas, d_ff, dropout=0.1):
        super(CapaDecodificador, self).__init__()
        self.atencion_propia = AtencionMultiCabeza(d_model, num_cabezas)
        self.atencion_cruzada = AtencionMultiCabeza(d_model, num_cabezas)
        self.ffn = RedConAlimentacionAdelante(d_model, d_ff)

        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.norm3 = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, memoria_codificador, mascara_fuente, mascara_objetivo):
        # 1. Sub-capa de atención propia (enmascarada)
        # El decodificador se atiende a sí mismo para construir la secuencia de salida.
        atencion_output = self.atencion_propia(x, x, x, mascara_objetivo)
        x = self.norm1(x + self.dropout(atencion_output))

        # 2. Sub-capa de atención cruzada
        # Q viene del decodificador, K y V vienen de la salida del codificador (memoria_codificador).
        # Aquí es donde el decodificador "mira" la secuencia de entrada para decidir qué generar.
        atencion_output = self.atencion_cruzada(x, memoria_codificador, memoria_codificador, mascara_fuente)
        x = self.norm2(x + self.dropout(atencion_output))

        # 3. Sub-capa de red con alimentación adelante
        ffn_output = self.ffn(x)
        x = self.norm3(x + self.dropout(ffn_output))

        return x

# ======================================================================================
# 6. EL MODELO TRANSFORMER COMPLETO
# ======================================================================================
# Juntamos todas las piezas: embeddings, codificación posicional, el codificador (pila de
# capas de codificador) y el decodificador (pila de capas de decodificador).

class Transformer(nn.Module):
    def __init__(self, vocab_size_fuente, vocab_size_objetivo, d_model, num_cabezas, num_capas, d_ff, max_len=5000, dropout=0.1):
        super(Transformer, self).__init__()

        # Capas de Embedding: convierten los índices de palabras en vectores densos.
        self.embedding_fuente = nn.Embedding(vocab_size_fuente, d_model)
        self.embedding_objetivo = nn.Embedding(vocab_size_objetivo, d_model)
        self.codificacion_posicional = CodificacionPosicional(d_model, max_len)

        # Pila de N capas de codificador
        self.codificador = nn.ModuleList([CapaCodificador(d_model, num_cabezas, d_ff, dropout) for _ in range(num_capas)])
        # Pila de N capas de decodificador
        self.decodificador = nn.ModuleList([CapaDecodificador(d_model, num_cabezas, d_ff, dropout) for _ in range(num_capas)])

        # Capa lineal final para proyectar la salida del decodificador al tamaño del vocabulario objetivo.
        self.capa_final = nn.Linear(d_model, vocab_size_objetivo)
        self.dropout = nn.Dropout(dropout)

    def generar_mascara(self, fuente, objetivo):
        # Máscara para el padding de la fuente (para que el modelo no atienda a los tokens <pad>)
        # (batch_size, 1, 1, seq_len_fuente)
        mascara_fuente = (fuente != 0).unsqueeze(1).unsqueeze(2)

        # Máscara para el padding del objetivo
        # (batch_size, 1, seq_len_objetivo, 1)
        mascara_objetivo = (objetivo != 0).unsqueeze(1).unsqueeze(2)

        # Máscara subsiguiente para el objetivo (para evitar que atienda a posiciones futuras)
        # (batch_size, 1, seq_len_objetivo, seq_len_objetivo)
        seq_len = objetivo.size(1)
        mascara_subsiguiente = (1 - torch.triu(torch.ones(1, seq_len, seq_len), diagonal=1)).bool()
        mascara_objetivo = mascara_objetivo & mascara_subsiguiente

        return mascara_fuente, mascara_objetivo

    def forward(self, tensor_fuente, tensor_objetivo):
        mascara_fuente, mascara_objetivo = self.generar_mascara(tensor_fuente, tensor_objetivo)

        # Procesamiento de la secuencia de entrada (fuente) por el codificador
        # 1. Embedding y Codificación Posicional
        salida_fuente = self.dropout(self.codificacion_posicional(self.embedding_fuente(tensor_fuente)))
        # 2. Pasar por todas las capas del codificador
        for capa in self.codificador:
            salida_fuente = capa(salida_fuente, mascara_fuente)

        # Procesamiento de la secuencia de salida (objetivo) por el decodificador
        # 1. Embedding y Codificación Posicional
        salida_objetivo = self.dropout(self.codificacion_posicional(self.embedding_objetivo(tensor_objetivo)))
        # 2. Pasar por todas las capas del decodificador
        for capa in self.decodificador:
            salida_objetivo = capa(salida_objetivo, salida_fuente, mascara_fuente, mascara_objetivo)

        # Capa final para obtener las probabilidades de la siguiente palabra
        salida = self.capa_final(salida_objetivo)
        return salida

# ======================================================================================
# 7. EJEMPLO DE USO
# ======================================================================================

if __name__ == "__main__":
    # --- Hiperparámetros ---
    # Estos valores son pequeños para que el ejemplo se ejecute rápidamente.
    # En un modelo real, serían mucho más grandes.
    vocab_size_fuente = 1000   # Tamaño del vocabulario de entrada (ej: 1000 palabras únicas)
    vocab_size_objetivo = 1200 # Tamaño del vocabulario de salida
    d_model = 512              # Dimensión de los embeddings (debe ser divisible por num_cabezas)
    num_cabezas = 8            # Número de cabezas de atención
    num_capas = 6              # Número de capas de codificador y decodificador
    d_ff = 2048                # Dimensión oculta en la red Feed-Forward
    max_len = 100              # Longitud máxima de las secuencias
    dropout = 0.1

    # --- Creación del Modelo ---
    print("Creando el modelo Transformer...")
    modelo = Transformer(vocab_size_fuente, vocab_size_objetivo, d_model, num_cabezas, num_capas, d_ff, max_len, dropout)
    print("Modelo creado con éxito.")
    print(f"Número total de parámetros: {sum(p.numel() for p in modelo.parameters() if p.requires_grad):,}")


    # --- Datos de Ejemplo ---
    # Imaginemos que tenemos una tarea de traducción.
    # Creamos un lote (batch) de datos falsos.
    # El token 0 se usará para el padding (relleno).
    batch_size = 2
    longitud_secuencia_fuente = 15
    longitud_secuencia_objetivo = 18

    # (batch_size, seq_len)
    # Secuencia de entrada (ej: una frase en español)
    tensor_fuente = torch.randint(1, vocab_size_fuente, (batch_size, longitud_secuencia_fuente))
    # Secuencia de salida (ej: la misma frase en inglés)
    tensor_objetivo = torch.randint(1, vocab_size_objetivo, (batch_size, longitud_secuencia_objetivo))

    # Asegurémonos de que haya algunos tokens de padding para probar la máscara
    tensor_fuente[0, -3:] = 0
    tensor_objetivo[0, -4:] = 0

    print("\n--- Datos de Ejemplo ---")
    print(f"Forma del tensor de fuente: {tensor_fuente.shape}")
    print(f"Forma del tensor de objetivo: {tensor_objetivo.shape}")
    print("Tensor de fuente (primer elemento del batch, con padding al final):")
    print(tensor_fuente[0])

    # --- Inferencia (paso hacia adelante) ---
    print("\n--- Realizando un paso hacia adelante (forward pass) ---")
    # Ponemos el modelo en modo de evaluación (esto desactiva el dropout)
    modelo.eval()
    with torch.no_grad(): # No necesitamos calcular gradientes para la inferencia
        salida = modelo(tensor_fuente, tensor_objetivo)

    print("\n--- Resultados ---")
    print(f"Forma de la salida del modelo: {salida.shape}")
    print("La forma de salida es (batch_size, longitud_secuencia_objetivo, vocab_size_objetivo).")
    print("Esto representa, para cada palabra en la secuencia de salida, una distribución de probabilidad sobre el vocabulario objetivo para la *siguiente* palabra.")

    # Vemos la predicción para la primera palabra de la primera secuencia del batch
    primera_prediccion = salida[0, 0]
    palabra_predicha_indice = torch.argmax(primera_prediccion)
    print(f"\nEjemplo de predicción para la primera posición:")
    print(f"  - El modelo predice que el token con más probabilidad es el índice: {palabra_predicha_indice.item()}")
    print("¡El ejemplo se ha ejecutado correctamente!")
