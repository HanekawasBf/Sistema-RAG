import sys
import numpy as np
import faiss
import torch
from langchain_text_splitters import RecursiveCharacterTextSplitter
from sentence_transformers import SentenceTransformer
from transformers import AutoTokenizer, AutoModelForCausalLM

# Archivo de conocimiento: se puede pasar como argumento
# Ejemplo: python rag.py conocimiento_escuela.txt
ARCHIVO = sys.argv[1] if len(sys.argv) > 1 else "conocimiento_rapido.txt"

# ---------- PREPARACION (una sola vez) ----------

# 1. Cargar el documento
with open(ARCHIVO, encoding="utf-8") as f:
    texto = f.read()

# 2. Dividir en fragmentos con traslape
splitter = RecursiveCharacterTextSplitter(chunk_size=200, chunk_overlap=20)
chunks = splitter.split_text(texto)
print(f"Archivo: {ARCHIVO}")
print(f"Tenemos {len(chunks)} fragmentos:")
for i, chunk in enumerate(chunks):
    print(f"--- Fragmento {i + 1} ---\n{chunk}\n")

# 3. Convertir cada fragmento en un vector
model = SentenceTransformer("paraphrase-multilingual-MiniLM-L12-v2")
chunk_embeddings = model.encode(chunks)
print(f"Forma de los embeddings: {chunk_embeddings.shape}")

# 4. Guardar los vectores en un indice FAISS
d = chunk_embeddings.shape[1]
index = faiss.IndexFlatL2(d)
index.add(np.array(chunk_embeddings).astype("float32"))
print(f"Indice FAISS creado con {index.ntotal} vectores.\n")

# ---------- RESPUESTA A CADA PREGUNTA ----------


NOMBRE_LLM = "Qwen/Qwen2.5-0.5B-Instruct"
tokenizer = AutoTokenizer.from_pretrained(NOMBRE_LLM)
llm = AutoModelForCausalLM.from_pretrained(NOMBRE_LLM)


def responder(pregunta, k=3):
    # 1. RECUPERAR
    emb_pregunta = model.encode([pregunta]).astype("float32")
    distancias, indices = index.search(emb_pregunta, k)
    fragmentos = [chunks[i] for i in indices[0]]
    contexto = "\n\n".join(fragmentos)

    # 2. AUMENTAR
    instruccion = (
        "Responde la pregunta usando solamente el contexto. "
        'Si la respuesta no está en el contexto, responde exactamente: '
        '"No tengo esa información."'
    )
    mensajes = [
        {"role": "system", "content": instruccion},
        {"role": "user", "content": f"Contexto:\n{contexto}\n\nPregunta: {pregunta}"},
    ]
    prompt = tokenizer.apply_chat_template(
        mensajes, tokenize=False, add_generation_prompt=True
    )

    # 3. GENERAR
    entradas = tokenizer(prompt, return_tensors="pt")
    with torch.no_grad():
        salida = llm.generate(**entradas, max_new_tokens=150, do_sample=False)
    nuevos = salida[0][entradas["input_ids"].shape[1]:]
    respuesta = tokenizer.decode(nuevos, skip_special_tokens=True)

    print(f"--- CONTEXTO ---\n{contexto}\n")
    return respuesta.strip()


if __name__ == "__main__":
    print("Escribe tu pregunta (Enter vacío para salir).")
    while True:
        pregunta = input("\nPregunta: ").strip()
        if pregunta == "":
            break
        print(f"Respuesta: {responder(pregunta)}")