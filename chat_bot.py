import os
import dotenv
import time
import tiktoken
from transformers import AutoTokenizer
from openai import OpenAI

dotenv.load_dotenv()


class ChatBot:
    def __init__(self) -> None:
        self.llm = OpenAI(
            api_key=os.getenv('GROQ_API_KEY'),
            base_url='https://api.groq.com/openai/v1'
        )

        self.messages = [
            {
                'role': 'system',
                'content': '''You are a helpful assistant, your name is Alexa.
                Introduce yourself in the first message, give short and helpful
                answers.'''
            }
        ]

        self.total_tokens = 0
        self.input_tokens = 0
        self.output_tokens = 0

    def bot(self, message):
        self.messages.append({
            'role': 'user',
            'content': message
        })

        response = self.llm.chat.completions.create(
            model='openai/gpt-oss-20b',
            messages=self.messages,
            stream=True
        )
        # getting the responses one by one,
        # means we can iterate over the response and show it to user instead of getting

        response_text = ''

        for chunk in response:
            if chunk.choices:
                delta = chunk.choices[0].delta.content
                if delta:
                    print(delta, end='', flush=True)
                    response_text += delta
                    time.sleep(0.05)

            if chunk.usage:
                self.total_tokens += chunk.usage.total_tokens
                self.input_tokens += chunk.usage.prompt_tokens
                self.output_tokens += chunk.usage.completion_tokens

        print()

        self.messages.append({
            'role': 'assistant',
            'content': response_text
        })

        return response_text

    def chat(self):
        encoding = AutoTokenizer.from_pretrained('meta-llama/Llama-3.1-8B')
        while True:
            user_input = input(
                "Ask something: (type 'q' to terminate): ").strip().lower()

            if user_input == 'q':
                print("Bye")
                break

            token_count = len(encoding.encode(user_input))

            if token_count > 10:
                print("Prompt exceeded the limit. Try a shorter one, please")
                continue

            if self.total_tokens > 300:
                print("Unfortunately, you exceeded the total token limit for today.")
                break

            bot_answer = self.bot(user_input)

    def report(self) -> None:
        for message in self.messages:
            print(message)

        print(f"Consumed tokens: {self.total_tokens}")

        print(
            f"Total cost: $ {(self.input_tokens * 0.05 + self.output_tokens * 0.08) / 1_000_000}")


def main():
    bot = ChatBot()
    bot.chat()
    bot.report()


if __name__ == '__main__':
    main()
