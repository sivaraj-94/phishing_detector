# Phishing URL Detection System
### Cybersecurity ML Project — Defensive Security Tool

> **Ethical use only.** This tool detects phishing URLs to protect users.
> It performs no credential harvesting, no real phishing, no illegal activity.

---

## Project Architecture

```
phishing_detector/
│
├── feature_extractor.py   ← Core: extract 15 features from any URL
├── generate_dataset.py    ← Build labelled training dataset
├── train_model.py         ← Train & compare 3 ML models, save charts
├── app.py                 ← Flask web application
├── requirements.txt       ← Python dependencies
│
├── templates/
│   └── index.html         ← Web UI (dark theme, live analysis)
│
├── static/                ← Generated after training
│   ├── confusion_matrices.png
│   ├── model_comparison.png
│   ├── roc_curves.png
│   └── feature_importance.png
│
├── data/
│   └── phishing_dataset.csv   ← Generated after training
│
└── model/                 ← Generated after training
    ├── phishing_model.pkl
    ├── scaler.pkl
    ├── feature_cols.pkl
    └── best_model_name.txt
```

---

## How to Run

### Step 1 — Install dependencies
```bash
pip install -r requirements.txt
```

### Step 2 — Train the model
```bash
python train_model.py
```
This will:
- Generate a dataset of 3,000 URLs (1,500 legit + 1,500 phishing)
- Extract 15 URL-based features per URL
- Train and compare Logistic Regression, Random Forest, XGBoost
- Print accuracy, AUC, confusion matrix for each model
- Save the best model + 4 performance charts

### Step 3 — Launch the web app
```bash
python app.py
```
Open browser → **http://localhost:5000**

---

## The 15 URL Features Explained

| Feature | Why it matters |
|---|---|
| `url_length` | Phishing URLs are often very long to hide the real domain |
| `has_https` | Legitimate sites almost always use HTTPS |
| `num_dots` | `secure.paypal.login.attacker.com` — many dots = suspicious |
| `num_hyphens` | `paypal-secure-login.com` is a common phishing pattern |
| `num_slashes` | Deep paths indicate complex redirect chains |
| `keyword_count` | Words like "login", "verify", "prize" increase suspicion |
| `has_ip` | `http://192.168.1.1/login` — IP instead of domain is a red flag |
| `has_at_symbol` | `http://legit@attacker.com` — browser ignores everything before @ |
| `has_double_slash` | `//` in path can redirect to another domain |
| `subdomain_count` | Deep subdomains disguise the real domain |
| `domain_length` | Long random-looking domains are suspicious |
| `path_length` | Long paths often contain encoded redirect URLs |
| `query_params` | Many query parameters suggest tracking / redirect tricks |
| `domain_entropy` | Randomly generated domains have high Shannon entropy |
| `unusual_tld` | `.xyz`, `.tk`, `.top` are common in phishing campaigns |

---

## ML Models Compared

### Logistic Regression
- **How it works:** Calculates a weighted sum of features, applies sigmoid to get a probability (0–1)
- **Strength:** Fast, interpretable, good baseline
- **Weakness:** Assumes linear decision boundary

### Random Forest
- **How it works:** Builds 100 decision trees, each on a random subset of data and features, then majority votes
- **Strength:** Handles non-linear patterns, gives feature importance, robust to noise
- **Weakness:** Slower than Logistic Regression

### XGBoost
- **How it works:** Builds trees sequentially, each one correcting the errors of the last (gradient boosting)
- **Strength:** Usually the highest accuracy, excellent on tabular data
- **Weakness:** More hyperparameters to tune

---

## Phishing Attack Techniques Detected

| Attack | Example | Feature that catches it |
|---|---|---|
| IP-based URL | `http://192.168.1.1/login` | `has_ip = 1` |
| @ trick | `http://legit@evil.xyz` | `has_at_symbol = 1` |
| Subdomain abuse | `secure.login.paypal.evil.com` | `subdomain_count > 2` |
| Typosquatting | `paypa1-secure.com` | `num_hyphens`, `keyword_count` |
| Unusual TLD | `free-prize.tk` | `unusual_tld = 1` |
| Double slash redirect | `evil.com//redirect?url=legit.com` | `has_double_slash = 1` |
| No HTTPS | `http://yourbank-login.com` | `has_https = 0` |

---

## Expected Results

```
Model              Accuracy    AUC
─────────────────────────────────
Logistic Regression  ~91%     ~0.96
Random Forest        ~96%     ~0.99
XGBoost              ~97%     ~0.99
```

---

## Interview Explanation

> "I built a defensive cybersecurity tool that classifies URLs as phishing or legitimate
> using machine learning. The system extracts 15 features from the URL string itself —
> things like whether it uses HTTPS, the number of suspicious keywords, subdomain depth,
> domain entropy, and whether it contains an IP address instead of a domain name.
>
> I compared three models — Logistic Regression as a baseline, Random Forest for
> feature importance analysis, and XGBoost for best accuracy. XGBoost achieved ~97%
> accuracy with an AUC of 0.99. The most important features were keyword count, URL
> length, domain entropy, and unusual TLD.
>
> The system is deployed as a Flask web app where users can paste any URL and get an
> instant phishing risk score with a breakdown of which features triggered the alert."

---

## Real Datasets (Use Instead of Generated Data)

For production accuracy, replace the generated dataset with:

1. **UCI Phishing Websites Dataset**
   https://archive.ics.uci.edu/dataset/327/phishing+websites

2. **PhishTank** (live phishing URL feed)
   https://phishtank.org/developer_info.php

3. **Kaggle Phishing Dataset**
   https://www.kaggle.com/datasets/shashwatwork/web-page-phishing-detection-dataset

To use a real dataset:
```python
# In train_model.py, replace build_dataset() with:
df = pd.read_csv('your_dataset.csv')
# Ensure it has 'url' and 'label' columns (0=legit, 1=phishing)
```

---

## Deployment (Production)

```bash
pip install gunicorn
gunicorn -w 4 -b 0.0.0.0:5000 app:app
```

For cloud deployment (Render, Railway, Heroku):
1. Add `Procfile` with: `web: gunicorn app:app`
2. Set environment variable `PORT`
3. Push to GitHub and connect to hosting platform

---

## Limitations & Ethics

- This tool is trained on URL features only — it does NOT visit websites
- No credential harvesting, no phishing page creation, no illegal activity
- False positives are possible — always verify with multiple sources
- For professional use, combine with threat intelligence feeds (PhishTank, VirusTotal API)
