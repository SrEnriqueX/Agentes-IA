# 🤖 AGENTES-IA

Este repositorio contiene una colección de proyectos de Inteligencia Artificial desarrollados en Python, usando modelos locales con Ollama, LangChain, FAISS y Streamlit.

El objetivo es aprender a construir distintos tipos de agentes IA paso a paso.

---

## 📁 Estructura del proyecto

## 📌 Dia 1 - ChatBot con memoria
Archivo: `Dia1/agente_ia_basico.py`

- Chatbot IA con memoria conversacional
- Uso de Streamlit para interfaz web
- Historial de mensajes
- Modelo: Mistral (Ollama)

---

## 📌 Dia 2 - Asistente de voz IA
Archivo: `Dia2/asistente_voz_ia.py`

- Reconocimiento de voz (SpeechRecognition)
- Respuesta por voz (pyttsx3)
- Chat con memoria usando IA
- Interacción completamente por audio

---

## 📌 Dia 3 - Explorador web con IA

### 🔹 explorador_web_ia.py
- Extrae contenido de páginas web
- Genera resúmenes con IA
- Usa BeautifulSoup y Requests

### 🔹 explorador_web_ia_faiss.py
- Web scraping + IA
- Convierte texto en embeddings
- Búsqueda semántica con FAISS
- Sistema tipo RAG (preguntas sobre páginas web)

---

## 📌 Dia 4 - Lector de documentos IA
Archivo: `Dia4/lector_documentos_ia.py`

- Lectura de archivos PDF
- Resumen automático con IA
- Preguntas sobre documentos
- Sistema RAG con FAISS
- Descarga de resúmenes

---

# 🧠 Tecnologías usadas

- Python
- Streamlit
- Ollama (Mistral)
- LangChain
- FAISS
- HuggingFace Embeddings
- BeautifulSoup
- Requests
- PyPDF
- SpeechRecognition
- pyttsx3
- NumPy

---

# 🚀 ¿Qué se aprende con este proyecto?

- Creación de agentes de IA
- Chatbots con memoria
- Procesamiento de voz
- Web scraping inteligente
- Sistemas RAG (Retrieval-Augmented Generation)
- Búsqueda semántica con embeddings
- Manejo de documentos PDF con IA
- Interfaces web con Streamlit

---
# 🚀 Instalación y ejecución

## 1. Instalar dependencias

```bash
pip install -r requirements.txt
```
## 2. Descargar Ollama

https://ollama.com/

## 3. Ejecutar modelo

```bash
ollama run mistral
```

