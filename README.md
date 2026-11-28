# AI Chatbot

A command-line chatbot that keeps a short conversation with Groq’s OpenAI-compatible API.

## What it does

- Loads `GROQ_API_KEY` from a local `.env` file
- Sends each message with a system prompt that asks for short, helpful answers
- Remembers earlier turns in the same session
- Exits when you type `q`

## Requirements

- Python 3.11
- [Pipenv](https://pipenv.pypa.io/)
- A [Groq](https://console.groq.com/) API key

## Setup

```bash
pipenv install
```

Create a `.env` file in the project root:

```
GROQ_API_KEY=your_groq_api_key
```

## Run

```bash
pipenv run python chat_bot.py
```

Type a question at the `Ask Something` prompt. Type `q` to quit.
