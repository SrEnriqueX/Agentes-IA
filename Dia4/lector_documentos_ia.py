import streamlit as st
import faiss
import numpy as np
from pypdf import PdfReader
from langchain_ollama import OllamaLLM
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_text_splitters import CharacterTextSplitter
from langchain_core.documents import Document

llm = OllamaLLM(model="mistral")

embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

indice = faiss.IndexFlatL2(384)
almacenar_vector = {}
texto_resumen= ""

def extraer_texto_pdf(subir_archivo):
    leer_pdf = PdfReader(subir_archivo)
    texto = ""
    for pagina in leer_pdf.pages:
        texto += pagina.extract_text() + "\n"
    return texto

def almacenar_faiss(texto,archivo):
    global indice, almacenar_vector
    st.write(f"📥 Almacenando documento '{archivo}' en FAISS...")
    divisor = CharacterTextSplitter(chunk_size=500, chunk_overlap=100)
    textos = divisor.split_text(texto)

    vectores = embeddings.embed_documents(textos)
    vectores = np.array(vectores,dtype=np.float32)

    indice.add(vectores)
    almacenar_vector[len(almacenar_vector)] = (archivo, textos)

    return "✅ Datos almacenados correctament!"

def generar_resumen(texto):
    global texto_resumen
    st.write("📝 Generando resumen IA...")
    texto_resumen = llm.invoke(f"Resume el siguiente documento:\n\n{texto[:3000]}")
    return texto_resumen


def recuperar_y_responder(consulta):
    global indice, almacenar_vector

    vector_consulta = np.array(
        embeddings.embed_query(consulta),
        dtype=np.float32
    ).reshape(1, -1)

    D, I = indice.search(vector_consulta, k=2)

    contexto = ""

    for idx in I[0]:
        if idx in almacenar_vector:
            contexto += " ".join(almacenar_vector[idx][1]) + "\n\n"

    if not contexto:
        return "🤖 No se encontraron datos relevantes en los documentos almacenados."
    
    return llm.invoke(f"Con base en el contexto del siguiente documento, responda la pregunta:\n\n{contexto}\n\nPregunta: {consulta}\nRespuesta:")

def descargar_resumen_archivo():
    if texto_resumen:
        st.download_button(
            label="📤 Descargar resumen",
            data=texto_resumen,
            file_name="Resumen_IA.txt",
            mime="text/plain"
        )


st.title("📄 Lector de documentos AI y bot de preguntas y respuestas")
#st.write("📥 Sube un PDF y haz preguntas basadas en su contenido")
st.write("📥 cargue un PDF y obtenga un resumen y preguntas y respuestas generados por IA")

archivo_subido= st.file_uploader("📁 Cargar un documento PDF", type=["pdf"])
if archivo_subido:
    texto = extraer_texto_pdf(archivo_subido)
    almacenar_mensajes= almacenar_faiss(texto,archivo_subido.name)
    st.write(almacenar_mensajes)

    resumen = generar_resumen(texto)
    st.subheader("Resumen generado por IA")
    st.write(resumen)

    descargar_resumen_archivo()

consulta = st.text_input("❓ Haga una pregunta basada en el documento que subió:")
if consulta:
    respuesta = recuperar_y_responder(consulta)
    st.subheader("🤖 Respuesta IA¨: ")
    st.write(respuesta)