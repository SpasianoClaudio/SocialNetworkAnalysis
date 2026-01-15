# GraphDriftLab: Behavioral Drift Analysis & Simulation

A comprehensive big data pipeline that analyzes Reddit user evolution over time using NLP, graph databases, and LLMs. Detects stylistic and thematic drift in social media behavior and enables realistic user simulation through Graph Retrieval Augmented Generation.

## 🚀 Overview
GraphDriftLab processes millions of Reddit posts to model user behavioral changes, stores enriched data in a Neo4j knowledge graph, and simulates realistic user personalities using LLMs with contextual GraphRAG prompting.

## 🔧 Key Features
- **Multi-dimensional NLP Analysis**: Sentiment, toxicity, emotion, topic modeling, NER, and stance prediction
- **Drift Detection**: Automatic identification of stylistic and thematic evolution using custom thresholds
- **Graph Database**: Neo4j-based knowledge graph with User, Post, and Topic entities
- **Interactive Dashboard**: Streamlit interface for exploration and analysis
- **LLM Simulation**: GraphRAG-enhanced user personality simulation via Groq API
- **Scalable Processing**: PySpark-based pipeline handling millions of records

## 🏗️ Architecture
```
Reddit Data → PySpark Processing → NLP Enrichment → Neo4j Graph → Streamlit Dashboard → LLM Simulation
```

## 📊 Dataset
- **Source**: `fddemarco/submissions-truncated-10k` from Hugging Face
- **Initial**: ~8.6M Reddit posts/comments
- **Final**: 86,562 filtered English posts from consistently active users
- **Time Span**: 5 years of user activity

## 🛠️ Tech Stack
- **Data Processing**: PySpark, Pandas, NumPy
- **NLP**: Hugging Face Transformers, spaCy, BERTopic, Sentence Transformers
- **Database**: Neo4j, Cypher
- **Visualization**: Streamlit, Matplotlib
- **LLM**: Groq API (Llama3), GraphRAG
- **Languages**: Python

## 📁 Project Structure
```
GraphDriftLab/
├── data_processing/     # Data collection, cleaning, and NLP analysis
├── neo4j/              # Graph modeling and Cypher queries
├── dashboard/          # Streamlit application
├── simulation/         # GraphRAG and LLM integration
├── evaluation/         # Accuracy metrics and validation
└── docs/              # Documentation and reports
```

## 🚦 Quick Start
1. **Clone the repository**
```bash
git clone https://github.com/yourusername/GraphDriftLab.git
cd GraphDriftLab
```

2. **Install dependencies**
```bash
pip install -r requirements.txt
```

3. **Set up Neo4j**
- Install and run Neo4j Desktop/Server
- Configure connection in `config.yaml`

4. **Run data processing**
```bash
python data_processing/main.py
```

5. **Launch dashboard**
```bash
streamlit run dashboard/app.py
```

## 📈 Results & Metrics
- **461 topics** identified and manually labeled via BERTopic
- **Dynamic drift thresholds** with real-time Neo4j relationship creation
- **Style embeddings**: Manual (9 features) and BERT (384 dimensions)
- **Simulation accuracy**: Evaluated against real user attributes
- **Performance**: Scalable processing of 8M+ records via PySpark

## 🔮 Future Work
- Complete stance prediction on full dataset
- Automated LLM response evaluation
- Cross-platform data integration
- Enhanced visualization capabilities
- Vertical domain applications

## 📚 Documentation
Detailed project documentation is available in the `docs/` folder, including:
- Full 53-page project report (Italian)
- Technical specifications
- API documentation
- User guide for the dashboard

## 👥 Authors
- Claudio Spasiano, Ilaria Picariello
- University of Naples Federico II
- Academic Year 2024/2025
- Advisor: Prof. Vincenzo Moscato

## 📄 License
This project is licensed under the MIT License - see the LICENSE file for details.

## 🙏 Acknowledgments
- Hugging Face for the Reddit dataset
- Neo4j for graph database technology
- Groq for LLM API access
- All open-source libraries used in this project

---

**Explore user evolution through data, graphs, and AI simulation.**
