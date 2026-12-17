from langchain_google_genai import GoogleGenerativeAI
from langchain_core.messages import  AIMessage, HumanMessage, SystemMessage
import streamlit as st 
from dotenv import load_dotenv
from langchain_core.prompts import PromptTemplate


env = load_dotenv()

# APP configuraration 
st.set_page_config(page_title='ChatBot', page_icon='🤖')
st.title('Chatbot')
st.markdown('Chatbot con streamlit y langchain')

#Llamada al LLM
with st.sidebar:
    st.header('Parametros y modelo')
    temperature = st.slider('Temperatura',0.0, 1.0, 0.5, 0.1)
    model = st.selectbox('Modelo', ['gemini-3.8-flash', 'gemini-3.6-flash','gemini-3.5-flash-lite'])
    llm = GoogleGenerativeAI(model=model, temperature=temperature)




#Inicializar historial de mensajes 
if 'mensaje' not in st.session_state:
    st.session_state.mensaje = []

prompt_template = PromptTemplate(
    input_variables=["mensaje", "historial"],
    template="""Eres un asistente útil y amigable. 
Historial de conversación:

{historial} 

Responde de manera clara y concisa a la siguiente pregunta: {mensaje}""")

cadena = prompt_template | llm

#Mostrar mensajes previos 
for msg in st.session_state.mensaje:
    if isinstance(msg, SystemMessage):
        #No muestra el mensaje por pantalla
        continue
    # Definimos el rol y mostramos el mensaje 
    role = 'assistant' if isinstance(msg, AIMessage) else 'user'
    with st.chat_message(role):
        st.markdown(msg.content)    

if st.button('New chat'):
    st.session_state.mensaje = []
    st.rerun()

#Cuadro de entrada de texto
pregunta = st.chat_input('How can I help you?')


if pregunta:
    #Mostarr pregunta del usuario
    with st.chat_message("user"):
        st.markdown(pregunta)

    #Generar y mostrar respuesta 
    try:
        with st.chat_message("assistant"):
            response_placeholder = st.empty()
            full_response = ""
            for chunk in cadena.stream({"mensaje": pregunta, "historial": st.session_state.mensaje}):
                full_response += chunk
                response_placeholder.markdown(full_response + "▌")  # El cursor parpadeante
            
            response_placeholder.markdown(full_response)
        
        # Almacenar los mensajes
        st.session_state.mensaje.append(HumanMessage(content=pregunta))
        st.session_state.mensaje.append(AIMessage(content=full_response))
        
    except Exception as e:
        # errores podrían ocurrir 
        st.error(f"Error: {str(e)}")
        st.info("Verifica que tu API Key de OpenAI esté configurada correctamente.")