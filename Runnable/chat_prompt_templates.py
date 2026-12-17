from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
import streamlit as st 
from dotenv import load_dotenv
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder

env = load_dotenv()

# APP configuration 
st.set_page_config(page_title='ChatBot', page_icon='🤖')
st.title('Chatbot')
st.markdown('Chatbot con streamlit y langchain')

# Llamada al LLM
with st.sidebar:
    st.header('Parametros y modelo')
    temperature = st.slider('Temperatura', 0.0, 1.0, 0.5, 0.1)
    model = st.selectbox('Modelo', ['gemini-3.5-flash', 'gemini-3.5-flash-lite', 'gemini-3.5-pro'])
    personalidad = st.selectbox(
        "Personalidad del Asistente",
        [
            "Útil y amigable",
            "Profesional y formal", 
            "Casual y relajado",
            "Experto técnico",
            "Creativo y divertido"
        ])
    
    system_messages = {
        "Útil y amigable": "Eres un asistente útil y amigable llamado ChatBot Pro. Responde de manera clara y concisa.",
        "Profesional y formal": "Eres un asistente profesional y formal. Proporciona respuestas precisas y bien estructuradas.",
        "Casual y relajado": "Eres un asistente casual y relajado. Habla de forma natural y amigable, como un buen amigo.",
        "Experto técnico": "Eres un asistente experto técnico. Proporciona respuestas detalladas con precisión técnica.",
        "Creativo y divertido": "Eres un asistente creativo y divertido. Usa analogías, ejemplos creativos y mantén un tono alegre."
    }
    llm = ChatGoogleGenerativeAI(model=model, temperature=temperature)

# Inicializar historial de mensajes 
if 'mensaje' not in st.session_state:
    st.session_state.mensaje = []

prompt_template = ChatPromptTemplate.from_messages([
    ('system', system_messages[personalidad]),
    MessagesPlaceholder(variable_name="historial"),
    ('human', "{mensaje}")
])

cadena = prompt_template | llm

# Mostrar mensajes previos 
for msg in st.session_state.mensaje:
    if isinstance(msg, SystemMessage):
        continue
    role = 'assistant' if isinstance(msg, AIMessage) else 'user'
    with st.chat_message(role):
        st.markdown(msg.content)    

if st.button('New chat'):
    st.session_state.mensaje = []
    st.rerun()

# Cuadro de entrada de texto
pregunta = st.chat_input('How can I help you?')

if pregunta:
    with st.chat_message("user"):
        st.markdown(pregunta)

    try:
        with st.chat_message("assistant"):
            response_placeholder = st.empty()
            full_response = ""
            for chunk in cadena.stream({"mensaje": pregunta, "historial": st.session_state.mensaje}):
                full_response += chunk.text
                response_placeholder.markdown(full_response + "▌")
            
            response_placeholder.markdown(full_response)
        
        st.session_state.mensaje.append(HumanMessage(content=pregunta))
        st.session_state.mensaje.append(AIMessage(content=full_response))
        
    except Exception as e:
        st.error(f"Error: {str(e)}")
        st.info("Verifica que tu GOOGLE_API_KEY esté configurada correctamente en el archivo .env.")
