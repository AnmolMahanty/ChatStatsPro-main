# ChatStatsPro

ChatStatsPro is a powerful tool designed to process and analyze WhatsApp chat data, helping investigators identify key patterns, sentiments, and critical conversations. When used in cases involving suicide victims, it can assist in uncovering signs of distress, identifying possible triggers, and detecting communication with relevant individuals. By leveraging sentiment analysis, keyword tracking, and behavioral patterns, this tool can provide valuable insights to support investigations and mental health assessments.

## ✨ Features

### 📊 Statistical Analysis

- Message count and statistics
- Emoji usage analysis with visualizations
- Word clouds for frequently used terms
- Activity patterns by date and time
- Day-wise message distribution
- Member contribution analysis

### 🤖 Machine Learning (NEW!)

- **LDA Topic Modeling**: Automatically discover main conversation topics
- Intelligent text preprocessing with NLTK
- Customizable topic discovery (2-10 topics)
- Topic distribution statistics
- Word probability analysis
- See `TOPIC_MODELING_GUIDE.md` for detailed usage

### 👥 Individual & Group Analysis

- Analyze entire group or individual members
- Compare conversation patterns
- Identify most active participants
- Track communication trends over time

## Getting Started

**1.** Fork [this](https://github.com/HeisenbergS10/ChatStatsPro/) repository.
Click on the <a href="https://github.com/HeisenbergS10/ChatStatsPro"><img src="https://img.icons8.com/ios/24/000000/code-fork.png"></a> symbol at the top right corner.

**2.** Clone the forked repository.

```bash
git clone https://github.com/HeisenbergS10/ChatStatsPro
```

**3.** Navigate to the project directory.

```bash
cd ChatStatsPro
```

**4.** Create a new branch.

```bash
git checkout -b <your_branch_name>
```

**5.** Make changes in source code.

**6.** Stage your changes and commit

```bash
#Add changes to Index
git add .

#Commit to the local repo
git commit -m "<your_commit_message>"
```

> CAUTION: Synch up your local repo with [original repo](https://github.com/HeisenbergS10/ChatStatsPro) (Upstream) before pushing your commits.
> This avoids unnecessary conflicts during the merge.

**7.** Push your local commits to the remote repo.

```bash
git push -u origin <your_branch_name>
```

## Run on Local System

### Quick Start

1. Install packages given in `requirements.txt` (requires **Python 3.7+**).

```bash
pip install -r requirements.txt
```

2. Run the below command to start your local server.

```bash
streamlit run app.py
```

### First-Time Setup for Topic Modeling

The new ML feature will automatically download required NLTK resources on first use. For manual setup or troubleshooting, see `INSTALLATION.md`.

To test the installation:

```bash
python test_ml_installation.py
```

## 📚 Documentation

- **`TOPIC_MODELING_GUIDE.md`** - Complete guide to using the LDA topic modeling feature
- **`INSTALLATION.md`** - Installation and setup instructions
- **`IMPLEMENTATION_SUMMARY.md`** - Technical implementation details

## 🛠️ Tech Stack

- **Streamlit** - Interactive web application framework
- **Pandas** - Data manipulation and analysis
- **Matplotlib & Plotly** - Data visualization
- **NLTK** - Natural language processing and text preprocessing
- **Gensim** - Topic modeling with LDA (Latent Dirichlet Allocation)
- **Emoji** - Emoji analysis and extraction

[![built with love](https://forthebadge.com/images/badges/built-with-love.svg)](https://www.linkedin.com/in/sarthak-mohite-95a7b2256/) [![smile please](https://forthebadge.com/images/badges/makes-people-smile.svg)](https://github.com/HeisenbergS10)
