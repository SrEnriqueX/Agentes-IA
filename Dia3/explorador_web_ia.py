import requests
from bs4 import BeautifulSoup
import streamlit as st
from langchain_ollama import OllamaLLM

llm = OllamaLLM(model="mistral")

def explorador_web(url):
    try:
        st.write(f"🌍 Explorando Sitio Web: {url}")
        encabezados= {"User-Agent": "Mozilla/5.0"}
        respuesta = requests.get(url,headers=encabezados)
        if respuesta.status_code !=200:
            return f"❌ No se pudo obtener {url}"
        extraer_contenido_texto=BeautifulSoup(respuesta.text, "html.parser")
        parrafo=extraer_contenido_texto.find_all("p")
        texto= " ".join([p.get_text() for p in parrafo])
        return texto[:2000]
    except Exception as e:
        return f" Error: {str(e)}"

def resumir_contenido(contenido):
    st.write("✍️ Resumiendo contenido...")
    return llm.invoke(f"Resuma el siguiento contenido:\n\n{contenido[:1000]}")
st.title("🤖 Rastreador web impulsado por IA")
st.write("Introduce la URL de un sitio web a continuación y obtén una versión resumida!")

url = st.text_input("🔗 Ingresar una url del sitio web")
if url:
    contenido = explorador_web(url)
    if "⚠️ FALLO " in contenido or "❌ ERROR " in contenido:
        st.write(contenido)
    else:
        resumen = resumir_contenido(contenido)
        st.subheader("📄 Resumen del sitio web")
        st.write(resumen)

