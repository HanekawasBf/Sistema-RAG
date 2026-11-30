# Sistema RAG

**Nombre:** Ortega Plaza Diego

**Carrera:** Ing. en Desarrollo de Software

**Clase:** Ciencia de Datos

**Profesor:** Jose Armando Gutierrez

**Fecha:** 29/11/2026

## Propósito

Los modelos de lenguaje (LLM) no conocen los documentos propios de una persona o empresa, y cuando se les pregunta por ellos tienden a inventar respuestas que suenan correctas pero son falsas.

Este proyecto construye un sistema de **Generación Aumentada por Recuperación (RAG)** que resuelve ese problema: en lugar de depender solo de lo que el modelo "sabe", el sistema le entrega los fragmentos relevantes del documento para que responda con base en ellos.

El sistema responde preguntas usando únicamente el contenido de un archivo de texto. Si la información no está en el documento, debe responder que no la tiene en lugar de inventarla.

## Cómo funciona

**Preparación de los datos (una sola vez al iniciar):**

1. Se carga el archivo de texto con el conocimiento propio.
2. Se divide en fragmentos pequeños con algo de traslape, para no cortar las ideas a la mitad.
3. Cada fragmento se convierte en un vector numérico que representa su significado.
4. Los vectores se guardan en un índice FAISS que permite buscar por similitud.

**Respuesta a cada pregunta:**

1. **Recuperar:** la pregunta se convierte en vector y se buscan los 3 fragmentos más parecidos en el índice.
2. **Aumentar:** esos fragmentos se juntan con la pregunta en una instrucción que le pide al modelo responder solo con ese contexto.
3. **Generar:** el modelo de lenguaje redacta la respuesta.

## Tecnologías

| Herramienta | Para qué se usa |
|---|---|
| `langchain-text-splitters` | Dividir el texto en fragmentos (`RecursiveCharacterTextSplitter`) |
| `sentence-transformers` | Embeddings con el modelo `paraphrase-multilingual-MiniLM-L12-v2`  |
| `faiss-cpu` | Índice vectorial y búsqueda por similitud |
| `transformers` + `torch` | Modelo generador `Qwen/Qwen2.5-0.5B-Instruct` |

## Archivos

| Archivo | Descripción |
|---|---|
| `rag.py` | Programa principal |
| `conocimiento_rapido.txt` | Texto corto de prueba (políticas de una empresa) |
| `conocimiento_escuela.txt` | Texto de ejemplo para la demostración (reglamento de un laboratorio de cómputo) |
| `requirements.txt` | Librerías necesarias |

## Requisitos

- Python 3.10
- Conexión a internet la primera vez, para descargar los modelos

## Instalación (Windows)

```
py -V:3.10 -m venv venv
venv\Scripts\activate
python --version
pip install -r requirements.txt
```

`python --version` debe mostrar 3.10.x.

## Uso

Con el entorno virtual activo:

```
python rag.py
python rag.py conocimiento_escuela.txt
```

El primer comando usa `conocimiento_rapido.txt`. El segundo usa el archivo que se le indique. Para usar otro texto basta con crear un `.txt` y pasarlo como argumento.

Al iniciar, el programa imprime los fragmentos, la forma de los embeddings y el índice creado. Después se escriben preguntas una por una, y con Enter vacío se sale.

## Ejemplo de ejecución

Con `conocimiento_rapido.txt`:

| Pregunta | Respuesta |
|---|---|
| ¿Qué días hay que ir a la oficina? | Los martes, miércoles y jueves. |
| que dias es opcional el trabajo remoto? | lunes y viernes |
| cuantos dias hay de vacaciones? | 20 |
| las vacaciones son pagadas? | Sí, las vacaciones son pagadas. |

Antes de responder, el programa muestra el **contexto** (los fragmentos recuperados) usado para generar la respuesta.

## Limitaciones

- El modelo generador es pequeño (0.5B parámetros) para que corra en una computadora normal. A veces responde de forma incompleta o incorrecta aunque el fragmento recuperado sea el correcto. Por ejemplo "¿qué lenguaje se usa para desarrollo móvil?" respondió "React" y la respuesta del texto es React Native.
- Cada pregunta se procesa sola, sin memoria de las anteriores, así que las preguntas de seguimiento como "¿y para celulares?" pueden fallar.
- Solo lee archivos `.txt` y el índice vive en memoria: se reconstruye cada vez que se ejecuta el programa.

## Notas

- Los documentos no se envían a ningún servicio externo: la búsqueda y la generación se ejecutan en la computadora local.
- Para actualizar el conocimiento basta con cambiar el archivo de texto y volver a ejecutar el programa.
