from fastapi import FastAPI
from pydantic import BaseModel

app = FastAPI(
    title="Lesson 23 API",
    description="FastAPI Fundamentals Assignment"
)

# 2. Pydantic model to define and validate request data
class EchoRequest(BaseModel):
    title: str
    message: str
    is_active: bool = True

# 1a. GET / - Returns a short description
@app.get("/")
def get_description():
    return {"description": "Welcome to the Lesson 23 FastAPI application."}

# 1b. GET /health - Returns a status message
@app.get("/health")
def health_check():
    return {"status": "ok"}

# 1c. POST /echo - Accepts JSON, validates it, and returns it
@app.post("/echo")
def echo_payload(payload: EchoRequest):
    # FastAPI automatically parses the JSON, validates it against EchoRequest, 
    # and returns a 422 Unprocessable Entity error if the data is invalid.
    return payload