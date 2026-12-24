import os
import dotenv
import time
from openai import OpenAI
from transformers import AutoTokenizer
from openai import OpenAI

dotenv.load_dotenv()


class ChatBot:
    """Interactive terminal chatbot using Groq's OpenAI-compatible streaming API."""

    def __init__(self) -> None:
        """Initialize the Groq OpenAI client, system prompt, message history, and token counters."""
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

    def bot(self, message: str) -> str:
        """Send the user's message to the model, stream the reply to stdout, record usage, and save the reply."""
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

    def chat(self) -> None:
        """Run the interactive chat loop, enforcing per-prompt and total token limits until exit."""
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
        """Print the full conversation history, total tokens consumed, and estimated API cost."""
        for message in self.messages:
            print(message)

        print(f"Consumed tokens: {self.total_tokens}")

        print(
            f"Total cost: $ {(self.input_tokens * 0.05 + self.output_tokens * 0.08) / 1_000_000}")


def main() -> None:
    """Create a ChatBot instance, run the interactive chat session, and print the final report."""
    bot = ChatBot()
    bot.chat()
    bot.report()


if __name__ == '__main__':
    main()


# Overall Workflow:
# 1. Startup & Environment: Loads environment variables (including GROQ_API_KEY)
#    from `.env` via `dotenv.load_dotenv()`.
# 2. Initialization (`ChatBot.__init__`): Creates an OpenAI client pointed at
#    Groq's API endpoint, seeds `self.messages` with the system persona ("Alexa"),
#    and initializes token counters (`total_tokens`, `input_tokens`, `output_tokens`).
# 3. Interactive Loop (`ChatBot.chat`): Loads the Llama 3.1 tokenizer and repeatedly
#    prompts the user for input. Typing 'q' exits the loop. Each prompt is tokenized
#    to reject inputs over 10 tokens, and the session stops if `total_tokens` exceeds 300.
# 4. Streaming Response (`ChatBot.bot`): Appends the user prompt to `self.messages`,
#    requests a streamed completion from `openai/gpt-oss-20b`, prints each chunk
#    gradually to the terminal, accumulates token usage from chunks, and appends the
#    assistant's full response back into `self.messages` to preserve context.
# 5. Summary Report (`ChatBot.report`): After the chat loop ends, prints every
#    recorded message, the total consumed tokens, and the estimated cost in USD.
