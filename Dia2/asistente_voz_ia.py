import speech_recognition as sr
import pyttsx3

from langchain_community.chat_message_histories import ChatMessageHistory
from langchain_core.prompts import PromptTemplate
from langchain_ollama import OllamaLLM


llm = OllamaLLM(model="mistral")


historial_chat = ChatMessageHistory()


motor_voz = pyttsx3.init()
motor_voz.setProperty("rate", 160)


reconocedor_voz = sr.Recognizer()


def hablar(texto):
    motor_voz.say(str(texto))
    motor_voz.runAndWait()


def escuchar():

    with sr.Microphone() as source:

        print("\nEscuchando...")

        reconocedor_voz.adjust_for_ambient_noise(source)

        audio = reconocedor_voz.listen(source)

    try:
        consulta = reconocedor_voz.recognize_google(
            audio,
            language="es-PE"
        )

        print(f"Usted dijo: {consulta}")

        return consulta.lower()

    except sr.UnknownValueError:

        print("No entendí lo que dijiste.")

        return ""

    except sr.RequestError:

        print("Servicio de voz no disponible.")

        return ""


prompt = PromptTemplate(
    input_variables=["historia_chat", "pregunta"],
    template="""
Conversación anterior:
{historia_chat}

Usuario: {pregunta}
IA:
"""
)


def ejecutar_chat(pregunta):

    texto_historial_chat = "\n".join(
        [
            f"{msg.type.capitalize()}: {msg.content}"
            for msg in historial_chat.messages
        ]
    )

    respuesta = llm.invoke(
        prompt.format(
            historia_chat=texto_historial_chat,
            pregunta=pregunta
        )
    )

    texto_respuesta = str(respuesta)

    historial_chat.add_user_message(pregunta)
    historial_chat.add_ai_message(texto_respuesta)

    return texto_respuesta


hablar("🤖 Hola. Soy tu asistente IA. ¿Cómo puedo ayudarte hoy?")

while True:

    consulta = escuchar()

    if "salir" in consulta or "detener" in consulta:

        hablar("Adiós. Que tengas un excelente día.")

        break

    if consulta:

        respuesta = ejecutar_chat(consulta)

        print(f"\nRespuesta IA: {respuesta}")

        hablar(respuesta)