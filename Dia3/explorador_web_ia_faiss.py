import requests
from bs4 import BeautifulSoup
import streamlit as st
import faiss
import numpy as np

from langchain_ollama import OllamaLLM
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_text_splitters import CharacterTextSplitter


modelo_ia = OllamaLLM(model="mistral")


embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)


indice = faiss.IndexFlatL2(384)
almacen_vectores = {}


def extraer_sitio_web(url):
    try:
        st.write(f"🌍 Explorando sitio: {url}")
        headers = {"User-Agent": "Mozilla/5.0"}
        respuesta = requests.get(url, headers=headers)

        if respuesta.status_code != 200:
            return f"⚠️ No se pudo obtener {url}"

        sopa = BeautifulSoup(respuesta.text, "html.parser")
        parrafos = sopa.find_all("p")

        texto = " ".join([p.get_text() for p in parrafos])
        return texto[:5000]

    except Exception as e:
        return f"❌ Error: {str(e)}"


def guardar_en_faiss(texto, url):
    global indice, almacen_vectores

    st.write("📥 Guardando información en FAISS...")

    divisor = CharacterTextSplitter(chunk_size=500, chunk_overlap=100)
    fragmentos = divisor.split_text(texto)

    vectores = embeddings.embed_documents(fragmentos)
    vectores = np.array(vectores, dtype=np.float32)

    indice.add(vectores)

    almacen_vectores[len(almacen_vectores)] = (url, fragmentos)

    return "✅ Datos almacenados correctamente"


def recuperar_y_responder(pregunta):
    global indice, almacen_vectores

    vector_pregunta = np.array(
        embeddings.embed_query(pregunta),
        dtype=np.float32
    ).reshape(1, -1)

    D, I = indice.search(vector_pregunta, k=2)

    contexto = ""

    for idx in I[0]:
        if idx in almacen_vectores:
            contexto += " ".join(almacen_vectores[idx][1]) + "\n\n"

    if not contexto:
        return "🤖 No se encontraron datos relevantes."

    prompt = f"""
Basándote en el siguiente contexto responde la pregunta:

{contexto}

Pregunta: {pregunta}
Respuesta:
"""

    return modelo_ia.invoke(prompt)


st.title("🤖 Rastreador Web con IA (FAISS + Mistral)")
st.write("Introduce una URL y luego haz preguntas sobre su contenido")

url = st.text_input("🔗 URL del sitio web:")

if url:
    contenido = extraer_sitio_web(url)

    if "Error" in contenido or "No se pudo obtener" in contenido:
        st.error(contenido)
    else:
        resultado = guardar_en_faiss(contenido, url)
        st.success(resultado)

pregunta = st.text_input("❓ Haz una pregunta:")

if pregunta:
    respuesta = recuperar_y_responder(pregunta)
    st.subheader("🤖 Respuesta IA")
    st.write(respuesta)