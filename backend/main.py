from fastapi import FastAPI, UploadFile, File
import io 
from PyPDF2 import PdfReader
from chunking import chunk_text
from embedding_service import generate_embedding
from vector_store import store_embeddings, search_embeddings
from rag_service import (
    search_relevant_products,
    generate_answer,
    recommend_products
)



app = FastAPI()

@app.get("/")
def home():
    return {
        "message": "E-Commerce AI Assistant API is running"
    }
@app.post("/process-document") 
async def process_document( file: UploadFile = File(...)): 
 
    contents = await file.read() 
 
    reader = PdfReader( 
        io.BytesIO(contents) 
    ) 
 
    text = "" 
 
    for page in reader.pages: 
 
        page_text = page.extract_text() 
        if page_text: 
            text += page_text 

    chunks = chunk_text(text)

    embeddings = []

    for chunk in chunks:

        embedding = generate_embedding(chunk)
        embeddings.append(embedding)

    store_embeddings(chunks, embeddings)

    return { 
        "file": file.filename,
        "chunks": chunks,
        "embeddings": len(embeddings)
          }
@app.post("/search")
def search_products(question: str):

    relevant_products = search_relevant_products(question)

    return {
        "question": question,
        "results": relevant_products
    }
@app.post("/ask")
def ask_question(question: str):

    relevant_products = search_relevant_products(
        question
    )

    context = "\n\n".join(relevant_products)

    answer = generate_answer(
        question,
        context
    )

    return {
        "question": question,
        "answer": answer
    }
@app.post("/recommend")
def recommend(user_requirement: str):

    result = recommend_products(
        user_requirement
    )

    return result