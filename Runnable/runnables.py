from langchain_core.runnables import RunnableLambda, RunnableParallel
from langchain_google_genai import GoogleGenerativeAI
import json
from dotenv import load_dotenv

env = load_dotenv()

llm = GoogleGenerativeAI(model="gemini-3.5-flash-lite", temperature=0.5)

"""Limpia el texto eliminando espacios extras y limitando longitud"""
def preprocess_text(text):
    text = text.strip()[:500]
    return text

preprocessor = RunnableLambda(preprocess_text)


#Crear una función que genere un resumen del texto.
def summary(text):
    prompt = f'Resume este texto {text}'
    response = llm.invoke(prompt)
    return response

summary_branch = RunnableLambda(summary)

def analyze_sentiment(text):
    prompt = f"""Analiza el sentimiento del siguiente texto.
    Responde ÚNICAMENTE en formato JSON válido:
    {{"sentimiento": "positivo|negativo|neutro", "razon": "justificación breve"}}
    Texto: {text}"""
    response = llm.invoke(prompt)
    try:
        return json.loads(response)
    except json.JSONDecodeError:
        return {"sentimiento": "neutro", "razon": "Error en análisis"}

analyze_sentiment_branch = RunnableLambda(analyze_sentiment)


def merge_results(data):
    """Combina los resultados de ambas ramas en un formato unificado"""
    return {
        "resumen": data["Resumen"],
        "sentimiento": data["Analisis_de_sentimiento"]["sentimiento"],
        "razon": data["Analisis_de_sentimiento"]["razon"]
    }    

merge_results_branch = RunnableLambda(merge_results)

Parallel = RunnableParallel({
    'Resumen':summary_branch,
    'Analisis_de_sentimiento':analyze_sentiment_branch
})

chain = preprocessor | Parallel | merge_results_branch

reviews = [
    "¡Me encanta este producto! Funciona perfectamente y llegó muy rápido.",
    "El servicio al cliente fue terrible, nadie me ayudó con mi problema.",
    "El clima está nublado hoy, probablemente llueva más tarde."
]

result = chain.batch(reviews)

print(result)