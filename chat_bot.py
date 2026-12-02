import dotenv
import os
from openai import OpenAI
dotenv.load_dotenv()
from transformers import AutoTokenizer
class ChatBot:
    def __init__(self):
        self.llm = OpenAI(api_key=os.getenv('GROQ_API_KEY'),base_url='https://api.groq.com/openai/v1')
        self.messages=[
            {'role':'system',
            'content':'''You are a helpful assistant.
            Your name is AI Chatbot.
            Introduce yourself in the first message.
            Give short and helpful answers.'''}
        ]
        self.total_tokens = 0
        self.input_tokens = 0
        self.output_tokens = 0
    def bot(self,message):

            self.messages.append({
                    'role':'user',
                    'content':message
                })
            respnse = self.llm.chat.completions.create(model='openai/gpt-oss-20b',messages=self.messages)
            response_text=respnse.choices[0].message.content
            self.messages.append({
                    'role':'assistant',
                    'content':response_text
            })

            self.total_tokens += respnse.usage.total_tokens
            self.input_tokens += respnse.usage.prompt_tokens
            self.output_tokens += respnse.usage.completion_tokens
            return response_text

    def chat(self):
        encodings=AutoTokenizer.from_pretrained('meta-llama/Llama-3.1-8B')
        while True:
            user_input = input("Ask Something: (type q to terminate): ").strip().lower()
            if user_input == 'q':
                break
            token_limit = len(encodings.encode(user_input))
            if token_limit>10:
                 print('Your limit exceed.Please try to shorter one')
                 continue
            if self.total_tokens > 300:
                 print('Unfortunately You have reached the daily limit.Please Try again tomorrow.')
                 break
            bot_answer = self.bot(user_input)
            print(bot_answer)

    def report(self):
         for message in self.messages:
              print(message)

         print(self.total_tokens)
         print(f"${(self.input_tokens * 0.05 + self.output_tokens*0.08)/1_000_000}")


def main():
    bot= ChatBot()
    bot.chat()
    bot.report()


if __name__ == '__main__':
    main()
#Foundation models possess a vast range of general knowledge—covering topics like math, coding, and science—that we often don't need in full for specific real-world applications. To tailor a model to our exact requirements, we start with Prompt Engineering. While this approach is sufficient for most use cases, we can turn to advanced techniques like RAG (Retrieval-Augmented Generation) or Fine-Tuning when prompt engineering alone isn't enough.
