import dotenv
import os
from openai import OpenAI
dotenv.load_dotenv()
llm = OpenAI(api_key=os.getenv('GROQ_API_KEY'),base_url='https://api.groq.com/openai/v1')
messages=[
    {'role':'system',
     'content':'''You are a helpful assistant.
     Your name is AI Chatbot.
     Introduce yourself in the first message.
     Give short and helpful answers.'''}
]
def bot(message):
   messages.append({
        'role':'user',
        'content':message
    })
   respnse = llm.chat.completions.create(model='openai/gpt-oss-20b',messages=messages)
   response_text=respnse.choices[0].message.content
   messages.append({
        'role':'assistant',
        'content':response_text
   })
   return response_text

def chat():
    while True:
           user_input = input("Ask Something: (type q to terminate): ").strip().lower()
           if user_input == 'q':
            break
           bont_answer = bot(user_input)
           print(bont_answer)
def main():
   chat()
if __name__ == '__main__':
    main()
# foundation models have variaty of knowledge vast range of data like math code etc we don't need to use in real world applicagtions because we don't need all wide range of data
# Prompt Engineering is used when we have specific thing to adapt.To make the model more specific we need to adapt to our requirements.Most of the cases this solution is enough but we have other solutions like RAG,Fine tuning when prompt engineering is not enough
