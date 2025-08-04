import os
from openai import AzureOpenAI,OpenAI
from dotenv import load_dotenv
from pydantic import BaseModel
load_dotenv()
AZURE_OPENAI_API_KEY = os.getenv("AZURE_OPENAI_API_KEY")
AZURE_OPENAI_ENDPOINT = os.getenv("AZURE_OPENAI_ENDPOINT")

client = AzureOpenAI(
    api_key=AZURE_OPENAI_API_KEY,
    azure_endpoint=AZURE_OPENAI_ENDPOINT,
    api_version="2025-03-01-preview",
)

def ai_request(messages,text_format=None):
    try:
        if text_format is not None:
            response = client.responses.parse(
            model="o4-mini",
            input=messages,
            text_format=text_format,
            )
            return response.output_parsed
        else:
            response = client.responses.parse(
            model="o4-mini",
            input=messages,
            )
            return response.output_text
    except Exception as e:
        print(f"Error in GPT-4O request: {e}")
        return "error"
    
class Book(BaseModel):
    title: str
    author: str
    published_year: int

class BookList(BaseModel):
    books: list[Book]

def main():
    messages = [
        {"role": "system", "content": "You are a helpful assistant."},
        {"role": "user", "content": "What is the capital of France?"}
    ]

    response = ai_request(messages)
    print("Response:", response)


    messages = [
        {"role": "system", "content": "You are a helpful assistant."},
        {"role": "user", "content": "Please generate a list of books with their titles, authors, and published years."}
    ]

    response = ai_request(messages, text_format=BookList)
    for book in response.books:
        print(f"Title: {book.title}, Author: {book.author}, Year: {book.published_year}")


if __name__ == "__main__":
    main()