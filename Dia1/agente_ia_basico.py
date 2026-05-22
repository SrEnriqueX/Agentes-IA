import streamlit as st
from langchain_community.chat_message_histories import ChatMessageHistory
from langchain_core.prompts import PromptTemplate
from langchain_ollama import OllamaLLM

llm = OllamaLLM(model="mistral")


if "historial_chat" not in st.session_state:
    st.session_state.historial_chat = ChatMessageHistory()

prompt = PromptTemplate(
    input_variables=["historia_chat", "pregunta"],
    template="Conversación anterior:\n{historia_chat}\n\nUsuario: {pregunta}\nIA:"
)

def ejecutar_chat(pregunta):

    texto_historial_chat = "\n".join(
        [f"{msg.type.capitalize()}: {msg.content}" for msg in st.session_state.historial_chat.messages]
    )

    respuesta = llm.invoke(
        prompt.format(
            historia_chat=texto_historial_chat,
            pregunta=pregunta
        )
    )

    texto_respuesta = respuesta.content if hasattr(respuesta, "content") else str(respuesta)

    st.session_state.historial_chat.add_user_message(pregunta)
    st.session_state.historial_chat.add_ai_message(texto_respuesta)

    return texto_respuesta


st.title("🤖 ChatBot IA con memoria")
st.write("Pregúntame cualquier cosa!")

entrada_usuario = st.text_input("Tu pregunta:")

if entrada_usuario:
    respuesta = ejecutar_chat(entrada_usuario)
    st.write(f"**Tú:** {entrada_usuario}")
    st.write(f"**IA:** {respuesta}")

st.subheader("📄 Historial del Chat")

for msg in st.session_state.historial_chat.messages:
    st.write(f"**{msg.type.capitalize()}**: {msg.content}")


