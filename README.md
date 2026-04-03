# ReAct Agent with FastAPI & Groq

A minimal, single-page web application demonstrating a ReAct (Reasoning and Acting) agent loop using FastAPI and the Groq API. The agent uses native tool calling to solve queries that require external knowledge or computation.

## Features

- **FastAPI Backend**: Lightweight server handling the agent loop.
- **Groq LLM Integration**: Uses Groq's fast inference for the reasoning engine.
- **Native Tool Calling**: Includes built-in tools for:
  - 🧮 **Calculator**: Evaluates mathematical expressions safely.
  - 🕒 **Server Time**: Fetches current local or UTC time.
  - 🔍 **Web Search**: Uses DuckDuckGo to search the web for real-time facts.
- **Trace UI**: A simple frontend that shows the agent's step-by-step reasoning and tool execution trace.
- **Conversation memory** 

## Setup

1. **Clone the repository and navigate to the project directory.**
2. **Create a virtual environment and install dependencies:**
  ```bash
   python -m venv venv
   source venv/bin/activate
   pip install -r requirements.txt
  ```

## Configuration

Copy `.env.example` to `.env` to configure the application:

```bash
cp .env.example .env
```

Edit the `.env` file with your settings:


| Variable          | Description                                                                                 | Default                   |
| ----------------- | ------------------------------------------------------------------------------------------- | ------------------------- |
| `GROQ_API_KEY`    | **Required**. Your Groq API key. Get one at [console.groq.com](https://console.groq.com/).  | *(empty)*                 |
| `GROQ_MODEL`      | The Groq model to use for the reasoning engine.                                             | `llama-3.3-70b-versatile` |
| `MAX_REACT_STEPS` | Maximum number of LLM round-trips (tool calls) allowed per query to prevent infinite loops. | `5`                       |


## Running the App

Start the FastAPI server using Uvicorn:

```bash
uvicorn main:app --reload
```

Open your browser and navigate to [http://localhost:8000](http://localhost:8000) to interact with the agent.