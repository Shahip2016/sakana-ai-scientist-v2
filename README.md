<p align="center">
  <h1 align="center">🔬 AI Scientist v2</h1>
  <p align="center">
    <strong>Fully Automated Scientific Discovery Pipeline</strong>
  </p>
  <p align="center">
    <a href="#-features"><img src="https://img.shields.io/badge/Agentic-Discovery-blueviolet?style=for-the-badge" alt="Features"></a>
    <a href="#-installation"><img src="https://img.shields.io/badge/Python-3.10+-blue?style=for-the-badge&logo=python" alt="Python"></a>
    <a href="#-models"><img src="https://img.shields.io/badge/Multi--LLM-GPT--4o%20|%20Claude%20|%20Gemini-green?style=for-the-badge" alt="Models"></a>
  </p>
</p>

---

> An advanced AI agent framework for end-to-end scientific research, from literature review to paper generation.

## ✨ Features

- **Multi-Provider LLM Support**: Seamlessly switch between OpenAI, Anthropic (Claude), Google Gemini, AWS Bedrock, and local Ollama models.
- **Vision-Language Model (VLM) Integration**: Analyze plots, figures, and experimental results with VLM capabilities.
- **Semantic Scholar Integration**: Automated literature search, novelty checking, and citation gathering.
- **Automated Cost Tracking**: Monitor API usage and costs across all models.
- **Extensible Tool Framework**: Easily add new tools for web search, code execution, and more.

## 🏗️ Architecture

```mermaid
graph TD
    subgraph "AI Scientist Core"
        Config[Config] --> LLM[LLM Client]
        Config --> VLM[VLM Client]
        LLM --> TokenTracker[Token Tracker]
        VLM --> TokenTracker
    end

    subgraph "Tools"
        BaseTool[Base Tool] --> SemanticScholar[Semantic Scholar]
        BaseTool --> OtherTools[...]
    end

    LLM --> Agent[Agent Loop]
    VLM --> Agent
    SemanticScholar --> Agent
```

## 📦 Installation

### Prerequisites

- Python 3.10+
- `pip` or `uv` package manager

### Setup

1.  **Clone the repository:**
    ```bash
    git clone https://github.com/Shahip2016/sakana-ai-scientist-v2.git
    cd sakana-ai-scientist-v2
    ```

2.  **Create a virtual environment:**
    ```bash
    python -m venv .venv
    # Windows
    .\.venv\Scripts\activate
    # Linux/macOS
    source .venv/bin/activate
    ```

3.  **Install dependencies:**
    ```bash
    pip install -e .
    # Or for development
    pip install -e ".[dev]"
    ```

4.  **Configure API keys:**
    ```bash
    cp .env.example .env
    # Edit .env with your API keys
    ```

## ⚙️ Configuration

Create a `.env` file in the root directory with the following variables:

| Variable              | Description                        |
| --------------------- | ---------------------------------- |
| `OPENAI_API_KEY`      | Your OpenAI API key                |
| `ANTHROPIC_API_KEY`   | Your Anthropic API key             |
| `GEMINI_API_KEY`      | Your Google Gemini API key         |
| `S2_API_KEY`          | Semantic Scholar API key (optional)|
| `AWS_ACCESS_KEY_ID`   | AWS credentials for Bedrock        |
| `AWS_SECRET_ACCESS_KEY` | AWS credentials for Bedrock      |

## 🧠 Supported Models

| Provider   | Models                                                     |
| ---------- | ---------------------------------------------------------- |
| OpenAI     | `gpt-4o`, `gpt-4o-mini`, `o1`, `o3-mini`                   |
| Anthropic  | `claude-3-5-sonnet`, `claude-3-opus`, `claude-3-haiku`     |
| Google     | `gemini-2.0-flash`, `gemini-1.5-pro`                       |
| Ollama     | `llama3`, `qwen3`, `deepseek-r1` (local)                   |

## 🚀 Usage

```python
from ai_scientist.llm import get_response_from_llm

# Get a response from an LLM
response, usage = get_response_from_llm(
    messages=[{"role": "user", "content": "Hello, AI Scientist!"}],
    model="gpt-4o",
)
print(response)

# Check token usage
from ai_scientist.utils.token_tracker import token_tracker
print(token_tracker.get_summary())
```

### Literature Search

```python
from ai_scientist.tools.semantic_scholar import SemanticScholarSearchTool

tool = SemanticScholarSearchTool()
result = tool.execute(query="transformer neural networks", limit=5)
print(result.output)
```

## 📂 Project Structure

```
sakana-ai-scientist-v2/
├── ai_scientist/
│   ├── __init__.py
│   ├── config.py           # Central configuration
│   ├── llm.py              # LLM client (multi-provider)
│   ├── vlm.py              # VLM client (vision)
│   ├── tools/
│   │   ├── base_tool.py
│   │   └── semantic_scholar.py
│   └── utils/
│       └── token_tracker.py
├── pyproject.toml
├── requirements.txt
└── README.md
```

## 🤝 Contributing

Contributions are welcome! Please open an issue or submit a pull request.

1.  Fork the repository
2.  Create your feature branch (`git checkout -b feature/amazing-feature`)
3.  Commit your changes (`git commit -m 'Add some amazing feature'`)
4.  Push to the branch (`git push origin feature/amazing-feature`)
5.  Open a Pull Request

## 📜 License

This project is licensed under the MIT License.

---

<p align="center">
  Made with ❤️ by the AI research community
</p>
