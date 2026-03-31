🇸🇦 Arabic Sentiment Analysis using AraBERT
An advanced Natural Language Processing (NLP) system designed to classify Arabic text into Positive or Negative sentiments. Built with PyTorch, Transformers, and AraBERTv2, featuring a custom offline-ready training pipeline.

🚀 Key Features
Model: Powered by asafaya/bert-base-arabic (AraBERTv2).

Custom Pipeline: Built with a manual PyTorch Training Loop for maximum control and offline compatibility.

High Efficiency: Uses Dynamic Padding and Custom Dataset Class to handle Arabic text nuances.

Web Interface: Sleek, RTL-supported dashboard built with Streamlit.

Evaluation: Detailed metrics including F1-Score, Accuracy, and Precision.

---

## 🧠 Model
The model is fine-tuned on an Arabic sentiment dataset using **AraBERTv2** from the [Hugging Face Transformers](https://huggingface.co/docs/transformers/index) library.  

---

## Installation & Usage
1. Clone the repository:
```
git clone https://github.com/Mahd1i/Arabic-Sentiment-Analysis-BERT.git
cd Arabic-Sentiment-Analysis-BERT
```
2. Create a virtual environment:
```
python -m venv venv
venv\Scripts\activate        # Windows
# or
source venv/bin/activate     # Linux / macOS
```
3. Install dependencies:
```
pip install -r requirements.txt
```
4. Run the Streamlit app:
```
streamlit run app.py
```
📁 Project Structure
```
Arabic-Sentiment-Analysis-BERT/
│
├── app.py                    # Streamlit interface
├── src/
│   └──clean_text.py
│   └── data_prep.py
│   └── split_data.py 
│   ├── train_bert.py         # Model training script
│   └── test_bert.py          # Model evaluation script
├── models/                   # Model directory (excluded from Git)
├── requirements.txt
└── README.md
```
⚙️ Technical Implementation
Unlike standard implementations, this project utilizes a Custom Dataset Class to bypass library dependencies and optimize memory usage:

Python
class ArabicSentimentDataset(Dataset):
    # Handles Arabic Tokenization & Attention Masks manually
    ...
🏗️ Setup & Installation
Clone the Repo:

Bash
git clone  https://github.com/Mahd1i/Arabic-Sentiment-Analysis-BERT.git
cd Arabic-Sentiment-Analysis-BERT
Activate Environment:

Bash
# Activate your specific nlp_dl_env
source nlp_dl_env/bin/activate
Run Pipeline:

Bash
python src/clean_text.py
python src/split_data.py
python src/train_bert.py
Launch App:

Bash
streamlit run app.py
📊 Performance Metrics
The model achieves balanced performance on Arabic social media datasets:
| Metric | Score |
| :--- | :--- |
| Accuracy | ~90% |
| F1-Score | High (Balanced) |
| Recall | Optimized for Arabic Dialects |

## 👨‍💻 Author
- [Mahdi Al-Mahdi](https://github.com/Mahd1i)








