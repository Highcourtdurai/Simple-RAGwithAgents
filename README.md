# 🤖 RAG with AI Agents — Agentic Retrieval-Augmented Generation

> **An Agentic RAG system** that combines Retrieval-Augmented Generation (RAG) with multi-agent AI orchestration — enabling autonomous, multi-step reasoning over a private Employee Handbook PDF using AutoGen agents that can plan, retrieve, reflect, and respond collaboratively.

---

## 📌 Project Overview

This project is a direct evolution beyond a standard RAG pipeline. While Simple-RAG answers one question at a time with a single retrieve-then-generate step, **Agentic RAG introduces AI agents** that can:

- **Reason autonomously** — decide *how* to approach a query, not just answer it
- **Use RAG as a tool** — agents invoke retrieval when they need document grounding
- **Collaborate** — multiple specialised agents (Retriever, Reasoner, Critic) work together
- **Handle multi-step queries** — break complex questions into sub-queries, retrieve separately, then synthesise
- **Self-correct** — an agent can critique another's response and request a revision

This is built using **Microsoft AutoGen** — one of the leading multi-agent frameworks — with an **Employee Handbook PDF** as the private knowledge source.

---

## 🎯 Problem Statement

> *Build an AI agent system that can autonomously reason over a private document — handling complex, multi-part questions by coordinating multiple agents to retrieve, analyse, and synthesise answers.*

**Why agents over simple RAG?**

Simple RAG is a single fixed pipeline: embed → retrieve → generate. It works well for single-hop questions but breaks on queries like:

- *"What is the leave policy, and does it differ for probationary employees?"* (two-hop)
- *"Summarise all policies related to remote work across different sections"* (multi-chunk synthesis)
- *"Is the IT security policy consistent with the remote work guidelines?"* (cross-section reasoning)

Agents handle these by **planning** their approach, **iterating** over multiple retrievals, and **verifying** their answers.

---

## 🏗️ System Architecture

```
User Query
     │
     ▼
┌─────────────────────────────────────────┐
│           AutoGen Agent Orchestrator     │
│                                         │
│  ┌──────────────┐  ┌──────────────────┐ │
│  │  User Proxy  │  │  Assistant Agent │ │
│  │  Agent       │◄─►  (RAG-enabled)   │ │
│  │              │  │                  │ │
│  │  Represents  │  │  Plans, reasons, │ │
│  │  the user,   │  │  invokes tools,  │ │
│  │  approves    │  │  generates       │ │
│  │  responses   │  │  responses       │ │
│  └──────────────┘  └────────┬─────────┘ │
│                             │           │
│                    ┌────────▼─────────┐ │
│                    │   RAG Tool       │ │
│                    │   (retrieval     │ │
│                    │    function)     │ │
│                    └────────┬─────────┘ │
└─────────────────────────────┼───────────┘
                              │
                              ▼
                   ┌──────────────────────┐
                   │   Vector Store       │
                   │   (Employee Handbook │
                   │    chunks + embeds)  │
                   └──────────────────────┘
                              │
                              ▼
                   Retrieved context chunks
                              │
                              ▼
                   LLM (via OAI_CONFIG_LIST)
                              │
                              ▼
                   Final grounded answer ✅
```

---

## 🗂️ Project Structure

```
Simple-RAGwithAgents/
│
├── AI_Agents.ipynb           # Multi-agent RAG pipeline notebook
├── Employee-Handbook.pdf     # Private knowledge source document
├── OAI_CONFIG_LIST.json      # AutoGen LLM configuration (model, API key, endpoint)
└── README.md
```

---

## 🔬 Technical Deep Dive

### 1. AutoGen Multi-Agent Framework

**Microsoft AutoGen** is a framework for building multi-agent AI systems where agents communicate with each other in a structured conversation loop to accomplish tasks.

**Core agents used in this project:**

| Agent | Role |
|---|---|
| **UserProxyAgent** | Represents the human user. Initiates conversations, can execute code, approves or rejects agent responses |
| **AssistantAgent** | The primary reasoning agent. Equipped with RAG as a tool — plans retrieval steps, synthesises answers, self-corrects |
| **RetrieveAssistantAgent** (AutoGen RAG variant) | Specialised agent with built-in document retrieval capabilities — directly queries the vector index |
| **RetrieveUserProxyAgent** | Manages the retrieval loop — fetches relevant chunks and passes them to the reasoning agent |

### 2. RAG as a Tool for Agents

Unlike Simple-RAG (where retrieval is a fixed pipeline step), here **retrieval is a callable tool** that agents invoke dynamically:

```python
# Agent decides WHEN and WHAT to retrieve
def retrieve_from_handbook(query: str) -> str:
    """Tool: retrieves relevant chunks from Employee Handbook"""
    docs = vectorstore.similarity_search(query, k=3)
    return "\n".join([doc.page_content for doc in docs])

# Agent is equipped with this tool
assistant = AssistantAgent(
    name="HR_Assistant",
    llm_config={"tools": [retrieve_from_handbook], ...}
)
```

The agent **decides autonomously** when to call the retrieval tool — it may call it once, multiple times with different sub-queries, or not at all if it already has sufficient context.

### 3. OAI_CONFIG_LIST.json — Model Configuration

AutoGen uses a JSON config file to manage LLM connections:

```json
[
  {
    "model": "gpt-4",
    "api_key": "your-api-key",
    "api_type": "openai"
  }
]
```

This design cleanly separates model configuration from agent logic — swapping from GPT-4 to GPT-3.5, Azure OpenAI, or a local model requires only editing the JSON, not changing the agent code.

### 4. Multi-Step Reasoning Flow

For a complex query, the agent conversation proceeds like this:

```
User: "What are the remote work policies and how do they align with
       the IT security requirements?"

Agent (Step 1): [Calls retrieve_from_handbook("remote work policy")]
                → Gets 3 chunks about remote work

Agent (Step 2): [Calls retrieve_from_handbook("IT security requirements")]
                → Gets 3 chunks about IT security

Agent (Step 3): [Synthesises both retrievals]
                → Identifies overlaps, gaps, and alignments

Agent (Step 4): [Generates final answer with source grounding]
                → "According to Section 4 of the handbook, remote work
                   allows... The IT security policy in Section 7 requires...
                   These are aligned in that... however there is a gap in..."
```

This is fundamentally more powerful than a single-shot RAG because it can **decompose** the question and **reason across multiple retrieved contexts**.

### 5. Agent Conversation Loop

AutoGen uses a **turn-based conversation** between agents:

```
UserProxyAgent  →  sends initial query
AssistantAgent  →  plans approach, calls retrieval tool
UserProxyAgent  →  reviews response (can approve or request revision)
AssistantAgent  →  refines if needed
...
UserProxyAgent  →  terminates when satisfied
```

The loop continues until the UserProxyAgent is satisfied or a max-turn limit is reached — preventing infinite loops.

---

## 📊 RAG vs Agentic RAG — Key Differences

| Dimension | Simple RAG | Agentic RAG |
|---|---|---|
| **Query handling** | Single retrieve → generate | Multi-step planning → retrieve → reason → verify |
| **Retrieval** | Fixed, one-shot | Dynamic, agent-controlled, can retry |
| **Multi-hop questions** | Struggles | Handles natively |
| **Self-correction** | None | Agent can critique and revise |
| **Complexity** | Low | Higher — but scales to harder tasks |
| **Transparency** | See retrieved chunks | See full agent reasoning trace |
| **Best for** | Simple factual Q&A | Complex, multi-part, cross-section queries |

---

## 🛠️ Tech Stack

| Category | Tools |
|---|---|
| Language | Python 3 |
| Agent Framework | Microsoft AutoGen (`pyautogen`) |
| LLM | OpenAI GPT-4 / GPT-3.5 (via `OAI_CONFIG_LIST.json`) |
| PDF Parsing | PyPDF2 / pdfplumber |
| Embeddings | Sentence Transformers / OpenAI Embeddings |
| Vector Store | ChromaDB / FAISS |
| Orchestration | LangChain + AutoGen |
| Environment | Jupyter Notebook |

---

## 🚀 How to Run Locally

```bash
# 1. Clone the repository
git clone https://github.com/Charu305/Simple-RAGwithAgents.git
cd Simple-RAGwithAgents

# 2. Install dependencies
pip install pyautogen langchain openai chromadb sentence-transformers pypdf2 jupyter

# 3. Configure your LLM in OAI_CONFIG_LIST.json
# Replace "your-api-key" with your actual OpenAI API key

# 4. Launch the notebook
jupyter notebook AI_Agents.ipynb
```

---

## 💬 Example Agent Interaction

```
User:  "What is the maternity leave policy and who is eligible?"

[Agent calls retrieve_from_handbook("maternity leave policy eligibility")]
[Retrieves 3 relevant chunks from Employee-Handbook.pdf]

Agent: According to the Employee Handbook (Section 6.2), maternity leave
       is available to all permanent employees who have completed at least
       6 months of continuous service. The policy provides...
       [full grounded answer with section references]

User:  "Does the paternity leave follow the same eligibility criteria?"

[Agent calls retrieve_from_handbook("paternity leave eligibility")]
[Retrieves paternity-specific chunks]
[Agent compares with previously retrieved maternity policy context]

Agent: Paternity leave has similar eligibility requirements in terms of
       service duration, however it differs in duration and...
       [cross-referenced, multi-hop answer]
```

---

## 💡 Key Learnings & Takeaways

- **Agents turn RAG from a pipeline into a reasoning system** — the fundamental shift is from "retrieve then answer" to "plan, retrieve intelligently, reason, verify, then answer." This handles real-world query complexity that simple RAG cannot.
- **AutoGen's conversation model is powerful** — modelling AI collaboration as a structured dialogue between agents maps naturally to how humans solve complex problems: ask, retrieve information, discuss, verify, conclude.
- **`OAI_CONFIG_LIST.json` is the right pattern for model management** — separating LLM configuration from agent logic makes the system portable across models and environments without code changes.
- **Multi-hop retrieval changes what questions you can answer** — questions that require connecting information from different sections of a document are only answerable when the agent can issue multiple, targeted retrieval calls based on intermediate reasoning.
- **Agentic systems require careful termination design** — without max-turn limits and clear termination conditions, agent loops can run indefinitely. The UserProxyAgent's approval mechanism is what makes the system controllable.
- **This is the direction enterprise AI is heading** — standalone LLM calls are being replaced by agent systems that can use tools, call APIs, read documents, and collaborate. Building one from scratch demonstrates readiness for modern GenAI engineering roles.

---

## 🔮 Potential Enhancements

- **Specialist agents** — separate Retriever, Critic, and Summariser agents for better task separation
- **Tool expansion** — equip agents with web search, calculator, or database query tools alongside RAG
- **Memory** — add persistent memory so agents remember context across sessions
- **Human-in-the-loop** — configurable approval checkpoints for sensitive decisions
- **Multi-document** — extend to query across multiple PDFs with agents routing to the right document

---

## 👩‍💻 Author

**Charunya**
🔗 [GitHub Profile](https://github.com/Charu305)

---

## 📄 License

This project is developed for educational and research purposes.
