# MARK 50 - Agentic RAG Question Answering System

## Overview

MARK 50 is a powerful intelligent question answering system built on the Retrieval-Augmented Generation (RAG) architecture. This system combines large language models, vector databases, and intelligent agent technology to process user-uploaded PDF documents, quickly locate relevant information through semantic search, and generate precise answers using AI models. The core strength of MARK 50 lies in its flexible document processing capabilities, supporting various configuration parameters and featuring advanced functions such as conversation history management and multi-file context fusion. Whether for enterprise knowledge base queries, academic research assistance, or daily information retrieval, MARK 50 delivers an efficient and accurate intelligent interaction experience.

## Key Features

### 1. Intelligent Document Processing Engine

MARK 50 is equipped with a powerful PDF processing engine that automatically recognizes and extracts text content from documents. The system adopts a dual-channel processing strategy: for standard text-based PDFs, PyPDF2 is used for fast text extraction; for scanned or image-based PDFs, the system automatically switches to OCR mode, utilizing pytesseract for optical character recognition. This intelligent switching mechanism ensures that all types of documents can be effectively processed, overcoming the limitations of traditional tools that can only handle text-based PDFs. Additionally, the system includes built-in text chunking optimization algorithms that support custom chunk sizes and overlap areas, allowing flexible adjustments based on document structure characteristics to achieve the best balance between semantic completeness and retrieval accuracy.

### 2. High-Performance Vector Retrieval System

The system's vector retrieval module is built on FAISS (Facebook AI Similarity Search), using the all-MiniLM-L6-v2 pre-trained model from Sentence-Transformer to generate semantic vectors. When users pose questions, the system performs semantic similarity search across uploaded documents, intelligently selecting the most relevant text passages as contextual references. The retrieval algorithm supports top-k result returns and uses distance metric sorting to ensure the most relevant content is returned. In multi-file scenarios, the system consolidates all candidate results and performs global sorting, selecting the optimal combination of passages to present to the AI model, thereby avoiding the limitations of single-file retrieval.

### 3. Persistent Storage and Caching Mechanism

To improve system performance and user experience, MARK 50 implements a comprehensive persistent storage solution. The system uses SQLite databases to store document metadata, text chunks, and vector data. Documents processed for the first time are cached in the database, and subsequent uses can load directly from cache without recalculating. Simultaneously, the system maintains a separate conversation history database (chatbot.db) using LangGraph's SqliteSaver mechanism for conversation state persistence. This means users' conversation histories, chat contexts, and dialogue states are completely preserved, allowing them to resume previous conversations at any time even after closing the browser or restarting the application.

### 4. Flexible Configuration System

The system provides extensive configuration options to meet personalized needs in different scenarios. Users can adjust chunking parameters including chunk size (200-5000 characters) and overlap area (0-1000 characters) to optimize retrieval effects. The OCR processing switch allows users to choose whether to enable optical character recognition for difficult-to-extract PDFs. The "Prefer answers only from selected files" option controls whether the AI can combine external knowledge to answer questions, which is particularly important for scenarios requiring strictly document-based content. Furthermore, the database management interface supports viewing all cached documents, manually loading historical records, or deleting unnecessary data, providing complete data lifecycle management capabilities.

### 5. Integrated Agent Tools

Beyond core RAG functionality, MARK 50 integrates various practical tools, giving the system stronger general-purpose question-answering capabilities. These tools include: web search tool (based on DuckDuckGo), calculator tool (supporting addition, subtraction, multiplication, and division), and stock price query tool (connected to Alpha Vantage API). When user questions exceed the scope of local documents, the system automatically calls appropriate tools to obtain real-time information, ensuring answer timeliness and accuracy. This "document retrieval + tool calling" hybrid architecture enables MARK 50 to both deeply understand private document content and handle queries requiring external data.

## Technical Architecture

### Frontend Interface Layer

The frontend is built using the Streamlit framework, providing a modern web interaction interface. The interface layout is divided into a sidebar and main chat area. The sidebar carries all configuration and management functions, including file upload, parameter settings, conversation management, and database management modules. The main area focuses on conversation interaction, using a standard chat message flow layout that supports message history display and real-time streaming responses. The system fully utilizes Streamlit's Session State mechanism to manage complex application states, including current conversation ID, selected file list, vector storage indexes, and other critical data.

### Core Logic Layer

The core logic layer consists of multiple collaborative modules that together complete the entire flow from user input to answer output. The message processing module is responsible for maintaining conversation history and constructing message sequences; the retrieval module is responsible for searching relevant document fragments from vector storage; the RAG prompt construction module organizes retrieval results into structured contextual prompts; the tool calling module handles scenarios requiring external tool intervention. These modules are orchestrated through LangGraph's state graph mechanism, implementing clear data flow control and error handling mechanisms.

### Data Persistence Layer

The data persistence layer consists of two SQLite databases serving different data needs. rag_store.db stores document processing results, including document hashes, chunked content, vector data, and metadata, supporting fast document loading and cache reuse. chatbot.db stores conversation checkpoint information, recording the state and message history of each conversation thread, supporting multi-conversation parallel management and history recovery. The collaborative work of both ensures system state consistency and data integrity.

## Quick Start Guide

### Environment Preparation

Before running MARK 50, ensure all necessary dependencies are installed. Use pip to install all dependencies listed in requirements.txt, including core frameworks such as langchain, langgraph, langchain_groq, and langchain_google_genai, as well as tools like streamlit, faiss-cpu, and sentence-transformers. For OCR functionality, Tesseract OCR engine and its Python bindings must also be installed. It is recommended to run in an independent Python virtual environment to avoid dependency conflicts. Additionally, corresponding API Keys need to be configured, including Groq API Key (for Llama models), Google API Key (for Gemini models), and Alpha Vantage API Key (for stock queries).

### Launching the Application

After installing all dependencies and configuring API Keys, execute the following command in the project root directory to launch the application:

```bash
streamlit run mark50.py
```

Upon successful launch, the browser will automatically open and display the application interface. On first run, the system automatically initializes required databases and configurations. If you need to specify ports or modify runtime parameters, use Streamlit's standard command-line options:

```bash
streamlit run mark50.py --server.port 8501 --server.headless true
```

### Basic Operation Flow

The standard flow for using MARK 50 is as follows: First, click the "Add File" button in the sidebar to open the file upload area; then, select the PDF document to upload and decide whether to enable the OCR option based on the document type; after upload, the document is automatically processed and vector indexed. At this point, you can select files to use for context retrieval in the "Select file(s) to use for context" dropdown; enter your question in the chat box, and the system will generate an answer based on the selected document content. To start a new conversation, click the "New Chat" button in the sidebar.

## Dependencies

The project requires the following Python packages with their version requirements:

- **langgraph** and **langchain**: Provide core graph execution and chain-calling capabilities
- **langchain_groq** and **langchain_google_genai**: Integrate Groq and Google large language model APIs respectively
- **streamlit**: Web frontend framework
- **langgraph-checkpoint-sqlite**: Provides SQLite persistence for conversation state
- **faiss-cpu**: Implements efficient vector similarity search
- **sentence-transformers**: Provides pre-trained sentence embedding models
- **PyPDF2** and **pdfplumber**: Used for PDF text extraction
- **pytesseract**: Implements OCR functionality
- **dotenv**: Used for environment variable management

All dependencies can be installed with a single pip command.

## File Structure

The project contains the following core files, each with specific responsibilities:

| File | Description |
|------|-------------|
| **mark50.py** | Main application containing complete Streamlit frontend, document processing, RAG workflow, and vector retrieval logic |
| **chatbot_backend_tool.py** | Tool-enhanced backend implementing LangGraph workflow and tool calling logic |
| **chatbot_backend.py** | Basic backend implementation, simplified version without tool calling functionality |
| **requirements.txt** | Python dependency package list |
| **screenshot/img.png** | Application interface screenshot |

## Application Interface

The application interface is designed to be clean and intuitive, with the following main functional areas:

| Area | Function Description |
|------|---------------------|
| **Sidebar Top** | Application title, Add File button, New Chat button |
| **Conversation History** | Displays all conversation records for the current session, supports conversation switching |
| **File Management** | PDF upload entry, parameter configuration options, list of uploaded files |
| **Database Management** | View historical documents, load cache, delete records |
| **Main Chat Area** | Message input box, conversation display area, retrieval result annotations |

### Screenshot Description

![MARK 50 Application Interface](screenshot/img.png)

The above image demonstrates the core interaction interface of MARK 50. The left sidebar provides a complete control panel including the file upload entry, list of uploaded documents, parameter configuration options, and conversation history management area. The main chat area uses streaming response to display AI answers and marks the document fragment sources below the answers. The entire interface design focuses on user experience, with all functional entrances clearly marked, allowing even first-time users to quickly get started.

## Typical Use Cases

### Enterprise Knowledge Base Q&A

MARK 50 is excellent for building internal enterprise knowledge base Q&A systems. Users can upload PDF files such as product manuals, technical documentation, and operational specifications. All employees can quickly retrieve needed information by asking questions in natural language. Based on RAG technology, the system can understand question intent and precisely locate relevant content in documents. Generated answers are not only accurate but also annotate information sources, helping users trace back to original documents. This approach greatly improves knowledge acquisition efficiency and reduces training costs.

### Academic Research Assistance

For researchers, MARK 50 can serve as an auxiliary tool for paper reading and literature analysis. After uploading a large number of academic papers in relevant fields, researchers can quickly extract key information by asking questions such as "What are the main contributions of this paper?" or "What methods did the authors use to validate their hypotheses?" The system's multi-document retrieval function is particularly suitable for cross-literature comparative analysis, capable of aggregating relevant information from multiple papers to assist researchers in forming a more comprehensive understanding.

### Contract and Legal Document Analysis

In the field of contracts and legal document management, MARK 50 can help users quickly locate contract clauses and identify potential risks. Simply upload the contract document and ask "Please find all clauses related to liability for breach," and the system will accurately return relevant passages. Further questions can be asked for specific details. This document-based Q&A approach is more intelligent than traditional keyword search, as it can understand the semantics of questions and return truly relevant contextual content.

## Advanced Configuration Options

### Chunking Parameter Optimization

Document chunking parameters have a significant impact on retrieval effects. Smaller chunk sizes (e.g., 500-800 characters) are suitable for fine-grained Q&A scenarios, reducing interference from irrelevant information but potentially losing contextual continuity. Larger chunk sizes (e.g., 1500-2000 characters) preserve more context, suitable for long documents requiring comprehensive understanding. The overlap area is used to alleviate information fragmentation at chunk boundaries; it is generally recommended to set it to 10%-20% of the chunk size. Users are advised to conduct multiple experiments based on specific document characteristics and query requirements to select the optimal parameter combination.

### Model Selection and Switching

The system currently supports Google Gemini and Groq Llama两类 large language models. Gemini 2.5 Pro has strong reasoning capabilities and a longer context window, suitable for in-depth analysis of complex questions; Llama models have advantages in response speed and cost control, suitable for large-scale usage scenarios. Users can modify model configuration in chatbot_backend_tool.py to switch between different backend services. When switching models, no frontend code modifications are required as the system automatically adapts to new API calling methods.

### Tool Function Extension

Beyond existing search, calculator, and stock query tools, the system architecture supports convenient extension of more custom tools. Developers only need to define new tool functions in chatbot_backend_tool.py (using the @tool decorator) and add functions to the tools list to allow the AI model to automatically call these functions. This extension mechanism allows MARK 50 to adapt to specific needs in various vertical domains, such as database queries, API calls, code execution, and more.

## Frequently Asked Questions

**Q: What should I do if uploaded PDF processing fails?**

First, check if the PDF file is complete and readable; if the file is a scanned image, ensure the "Use OCR when needed" option is checked; if the problem persists, try reducing the chunk size and re-uploading. Additionally, ensure Tesseract OCR engine is correctly installed in the system; otherwise, OCR functionality will not be available.

**Q: How do I view and manage cached documents?**

In the "DB Manager" area at the bottom of the sidebar, you can view all documents cached in the database. Each record has "Load" and "Delete" buttons next to it for loading documents into the current session and removing cache from the database respectively.

**Q: How do I restore previous conversations?**

The "My Conversations" area in the sidebar lists all historical conversation threads. Click the corresponding thread ID to load all historical messages from that conversation and continue the exchange.

**Q: Does the system support multi-user use?**

The current version uses local file storage, suitable for single-user or small team sharing use scenarios. If multi-user support is needed, it is recommended to add user authentication layer and data isolation mechanisms during deployment.

## Future Development

MARK 50, as a fully functional Agentic RAG system, can continue evolving in the following directions based on the current version: support for more document formats (such as Word, Excel, PPT, etc.) for unified processing; integration of enterprise-level knowledge graph capabilities to achieve more complex relationship reasoning; addition of multimodal understanding capabilities to support in-depth analysis of images and tables; improvement of permission control and audit log functions to meet enterprise compliance requirements. These enhancements will make MARK 50 a more comprehensive intelligent knowledge management platform.

## License

This project is provided for educational and research purposes. Please ensure compliance with relevant laws and regulations when using this system, especially regarding the processing of sensitive documents and personal information.
