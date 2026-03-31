# Autoresearch.ai

A classic multi-agent intelligent research and report generation pipeline built with **LangGraph**, **Groq (Llama-3.3)**, and **Tavily**. 

Autoresearch.ai automatically breaks down complex topics into sub-questions, parallelizes internet sweeps using custom Researcher agents, evaluates its own findings via a Critic agent (requesting more info if knowledge gaps exist), and synthesizes everything into a cleanly structured Markdown report, rendered on a beautiful FastAPI web interface.

## Architecture Pipeline
- **Planner Agent:** Ingests a top-level query and constructs 3-5 sub-questions.
- **Researcher Agents:** Spin up concurrently, executing real-time web scrapes via Tavily Search.
- **Critic Agent:** An AI quality gate that reviews the aggregated findings. If gaps exist, it generates new follow-up questions and redirects the state back to the Researchers.
- **Writer Agent:** Assembles the final, holistic findings into a detailed executive report.

## Setup & Installation
1. Clone the repository and navigate to the project directory:
   ```bash
   cd Autoresearch.ai
   ```
2. Set up a virtual environment:
   ```bash
   python -m venv .venv
   source .venv/bin/activate       # On Mac/Linux
   .\.venv\Scripts\activate        # On Windows
   ```
3. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

## Configuration
Create a `.env` file in the root directory and populate it with your API keys:
```env
GROQ_API_KEY=your_groq_api_key_here
TAVILY_API_KEY=your_tavily_api_key_here
```

## Usage
Run the main orchestrator script directly from your terminal and pass your custom research query:
```bash
python main.py "How is AGI fundamentally different from LLMs?"
```
The script will stream its operations to the console and output the final structured report upon completion.
