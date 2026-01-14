# Quote Retrieval System with RAG Pipeline

Author: Yuvraj Singh Kushwah

## Project Overview

This project implements a semantic quote search system using Retrieval-Augmented Generation (RAG) architecture. The system processes 2,508 curated quotes from the `Abirate/english_quotes` dataset, enabling users to search for quotes based on semantic meaning, author, theme, or combinations thereof. The system leverages fine-tuned sentence embeddings, FAISS indexing for efficient retrieval, and Meta's Llama-3 language model for intelligent summarization.

## System Architecture

The project consists of three main components:

### 1. Data Processing and Analysis
- Loads and analyzes the English quotes dataset
- Performs exploratory data analysis including quote length distribution, tag analysis, and author frequency
- Cleans and preprocesses text data for optimal model performance
- Generates structured training pairs for model fine-tuning

### 2. Model Training and Indexing
- Fine-tunes a sentence transformer model (MiniLM-L6-v2) on query-quote pairs
- Creates three types of training queries: tag-based, author-based, and combined
- Implements hard negative sampling to improve model discrimination
- Generates embeddings for all quotes and builds a FAISS index for fast retrieval
- Achieves significant improvement over baseline model in retrieval metrics

### 3. RAG Pipeline
- Retrieves top-k most relevant quotes using semantic similarity search
- Uses Llama-3-8B-Instruct to generate coherent summaries from retrieved quotes
- Provides relevance scores and performance metrics
- Implements a user-friendly Streamlit web interface

## Technical Details

### Models and Technologies
- **Base Model**: sentence-transformers/all-MiniLM-L6-v2
- **Fine-tuning**: Custom training on 7,000+ query-quote pairs
- **Search Engine**: FAISS (Facebook AI Similarity Search)
- **Language Model**: Meta-Llama-3-8B-Instruct via Hugging Face Inference API
- **Web Framework**: Streamlit
- **Data Processing**: Pandas, NumPy
- **Visualization**: Matplotlib, Seaborn, WordCloud

### Training Strategy
- Generates three query types:
  - Tag-based: "quotes about {tag}"
  - Author-based: "quotes by {author}"
  - Combined: "quotes about {tag} by {author}"
- Implements hard negative mining with same-author and same-tag negatives
- Uses Multiple Negatives Ranking Loss for contrastive learning
- Trains for 3 epochs with batch size 16 and warmup steps

### Retrieval Evaluation
The system is evaluated on multiple metrics:
- Hit@k: Measures if the correct quote appears in top-k results
- MRR@k: Mean Reciprocal Rank measures rank quality
- Average rank of correct quotes
- Not found fraction for diagnostic purposes

### RAG Pipeline Components
1. **Retrieval**: Encodes user query and performs FAISS nearest neighbor search
2. **Scoring**: Converts distances to relevance scores (0-1 range)
3. **Context Formatting**: Structures retrieved quotes for LLM consumption
4. **Generation**: Llama-3 summarizes key ideas from retrieved quotes
5. **Response Packaging**: Returns structured JSON with quotes, summary, and metrics

## Project Structure

```
TASK 2/
├── Taks2.ipynb                          # Main notebook with complete pipeline
├── streamlit_app.py                     # Web application interface
├── data/
│   ├── processed/
│   │   ├── quotes_cleaned.csv           # Cleaned quote dataset
│   │   └── training_pairs.json          # Generated training pairs
│   └── raw/                             # Original data
├── models/
│   ├── fine_tuned_embedder/             # Fine-tuned sentence transformer
│   │   ├── config.json
│   │   ├── model.safetensors
│   │   ├── tokenizer files
│   │   └── ...
│   ├── faiss_index.bin                  # FAISS index for fast search
│   └── quote_metadata.pkl               # Quote metadata for retrieval
└── checkpoints/
    └── model/                           # Training checkpoints
```

## Features

### Streamlit Web Application
- Semantic search with natural language queries
- Adjustable number of results (3-10 quotes)
- AI-generated summaries of retrieved quotes
- Relevance scoring for each result
- Author attribution and tag display
- Performance metrics (retrieval and generation time)
- JSON export functionality
- Example queries for quick testing
- Responsive UI with custom styling

### Notebook Analysis
- Comprehensive exploratory data analysis
- Quote length and tag distribution visualizations
- Author frequency analysis
- Word cloud generation from tags
- Model training with progress tracking
- Retrieval performance evaluation
- Comparative analysis of base vs fine-tuned models
- Visualization of Hit@k and MRR@k metrics

## How to Run

### Prerequisites
- Python 3.8 or higher
- Hugging Face account with API token
- Required packages: streamlit, sentence-transformers, faiss-cpu, pandas, numpy, matplotlib, seaborn, huggingface-hub, datasets

### Step 1: Execute the Notebook
Run all cells in `Taks2.ipynb` sequentially. This will:
- Load and analyze the dataset
- Generate training pairs
- Fine-tune the embedding model
- Build the FAISS index
- Save all necessary artifacts

### Step 2: Launch the Streamlit Application
```powershell
$env:HF_TOKEN = "YOUR_HUGGINGFACE_TOKEN"
streamlit run streamlit_app.py
```

Replace `YOUR_HUGGINGFACE_TOKEN` with your actual Hugging Face API token.

The application will open in your default web browser, typically at `http://localhost:8501`.

## Usage Examples

### Example Queries
- "Quotes about insanity by Einstein"
- "Motivational quotes about accomplishment"
- "Oscar Wilde humor quotes"
- "Quotes about courage by women authors"
- "Life and love quotes"
- "Quotes about never giving up"
- "Philosophical quotes about the universe"

### Search Modes
The system intelligently handles:
- Author-specific searches
- Theme/topic searches
- Combined author + theme queries
- Semantic similarity searches (finding quotes with similar meaning)

## Performance

### Retrieval Metrics
- High Hit@5 rate indicating relevant quotes in top results
- Low MRR showing correct quotes typically ranked near the top
- Fast retrieval time (typically under 100ms)
- Efficient generation (200-500ms depending on summary complexity)

### System Specifications
- Dataset: 2,508 quotes from various authors
- Index size: 2,508 embeddings
- Embedding dimension: 384
- Average quote length: 15-20 words
- Coverage: 6-7 tags per quote on average

## Dataset Information

**Source**: Abirate/english_quotes from Hugging Face Datasets

**Contents**:
- Famous quotes from various authors
- Author attribution
- Multiple tags per quote (themes, topics, emotions)
- Wide range of topics: philosophy, humor, life, love, wisdom, etc.

**Top Authors**: Includes quotes from Einstein, Oscar Wilde, Marilyn Monroe, Dr. Seuss, Maya Angelou, and many more

**Top Tags**: love, inspirational, life, humor, philosophy, wisdom, truth, romance, knowledge, death

## Technical Challenges Addressed

1. **Semantic Search**: Fine-tuning ensures queries and quotes are mapped to similar embeddings
2. **Hard Negatives**: Training includes same-author and same-tag negatives to improve discrimination
3. **Scalability**: FAISS enables sub-second search across thousands of quotes
4. **Hallucination Prevention**: RAG approach constrains LLM to only use retrieved quotes
5. **Performance Tracking**: Detailed metrics for both retrieval and generation phases

## Future Enhancements

Potential improvements for the system:
- Expand dataset with more diverse quotes and authors
- Implement filtering by author, time period, or tag
- Add user feedback mechanism to improve rankings
- Support multi-language quotes
- Implement caching for frequently searched queries
- Add bookmark/favorite functionality
- Export results to various formats (PDF, markdown, etc.)

## Dependencies

Main Python packages:
- streamlit
- sentence-transformers
- faiss-cpu
- pandas
- numpy
- matplotlib
- seaborn
- huggingface-hub
- datasets
- wordcloud
- torch
- scikit-learn

## Assignment Context

This project was developed as an assignment for Vijayi WFH Technologies Private Limited. The assignment required building a semantic quote retrieval system using modern NLP techniques, demonstrating proficiency in:
- Dataset analysis and preprocessing
- Transfer learning with sentence transformers
- Vector similarity search with FAISS
- Integration of retrieval and generation models
- Building interactive web applications
- Model evaluation and performance metrics


## Notes

- The Hugging Face token is required for accessing the Llama-3 model via Inference API
- First run of the Streamlit app may take longer as it loads the models
- The fine-tuned model and FAISS index must exist before running the Streamlit app
- All file paths use forward slashes for cross-platform compatibility
