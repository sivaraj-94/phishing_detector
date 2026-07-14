"""
Dataset Generator
=================
Creates a labelled training dataset of phishing (1) and legitimate (0) URLs.
Uses realistic patterns — no real phishing pages, no credential harvesting.
This is purely for training a DEFENSIVE classifier.
"""

import pandas as pd
import random
from feature_extractor import extract_features

random.seed(42)

# ── Legitimate URL patterns ───────────────────────────────────────────────────
LEGIT_DOMAINS = [
    'google.com', 'youtube.com', 'github.com', 'stackoverflow.com',
    'wikipedia.org', 'amazon.com', 'linkedin.com', 'twitter.com',
    'reddit.com', 'bbc.co.uk', 'nytimes.com', 'microsoft.com',
    'apple.com', 'mozilla.org', 'python.org', 'numpy.org',
    'pandas.pydata.org', 'scikit-learn.org', 'kaggle.com',
    'coursera.org', 'udemy.com', 'medium.com', 'dev.to',
    'cloudflare.com', 'netlify.app', 'vercel.app', 'heroku.com',
]

LEGIT_PATHS = [
    '/', '/about', '/contact', '/products', '/services',
    '/blog/how-to-start', '/docs/api', '/faq', '/pricing',
    '/search?q=python', '/user/profile', '/news/latest',
    '/articles/machine-learning', '/support/help',
]

# ── Phishing URL patterns ─────────────────────────────────────────────────────
PHISHING_BASES = [
    'secure-login-verify', 'account-update-now', 'paypal-secure',
    'amazon-prize-winner', 'apple-id-suspended', 'netflix-billing',
    'microsoft-alert', 'instagram-verify', 'bank-secure-login',
    'confirm-your-account', 'facebook-security', 'google-reward',
]

PHISHING_TLDS = ['.xyz', '.top', '.tk', '.ml', '.ga', '.cf', '.gq', '.info', '.biz']

PHISHING_PATHS = [
    '/login/verify', '/account/update', '/secure/signin',
    '/confirm/password', '/verify/identity', '/update/credentials',
    '/login?redirect=true&session=abc123',
    '/account/suspended?action=verify&token=xyz',
]

PHISHING_SUBDOMAINS = [
    'secure.login.', 'verify.account.', 'update.billing.',
    'confirm.identity.', 'support.helpdesk.',
]


def make_legit_url() -> str:
    domain = random.choice(LEGIT_DOMAINS)
    scheme = 'https://' if random.random() > 0.05 else 'http://'
    path   = random.choice(LEGIT_PATHS)
    sub    = 'www.' if random.random() > 0.4 else ''
    return f"{scheme}{sub}{domain}{path}"


def make_phishing_url() -> str:
    style = random.randint(1, 5)

    if style == 1:
        # IP-based: http://192.168.x.x/login/verify
        ip  = f"{random.randint(1,254)}.{random.randint(1,254)}.{random.randint(1,254)}.{random.randint(1,254)}"
        return f"http://{ip}{random.choice(PHISHING_PATHS)}"

    elif style == 2:
        # Subdomain abuse: secure.login.paypal.attacker.xyz/verify
        sub    = random.choice(PHISHING_SUBDOMAINS)
        base   = random.choice(PHISHING_BASES)
        tld    = random.choice(PHISHING_TLDS)
        path   = random.choice(PHISHING_PATHS)
        return f"http://{sub}{base}{tld}{path}"

    elif style == 3:
        # @ trick: http://legit.com@attacker.xyz/login
        legit  = random.choice(LEGIT_DOMAINS).split('.')[0]
        base   = random.choice(PHISHING_BASES)
        tld    = random.choice(PHISHING_TLDS)
        return f"http://{legit}@{base}{tld}/login/verify"

    elif style == 4:
        # Long hyphenated domain
        parts  = '-'.join(random.sample(PHISHING_BASES, 2))
        tld    = random.choice(PHISHING_TLDS)
        path   = random.choice(PHISHING_PATHS)
        token  = ''.join(random.choices('abcdef0123456789', k=12))
        return f"http://{parts}{tld}{path}&token={token}"

    else:
        # Double-slash redirect trick
        base   = random.choice(PHISHING_BASES)
        tld    = random.choice(PHISHING_TLDS)
        legit  = random.choice(LEGIT_DOMAINS)
        return f"http://{base}{tld}//redirect?url={legit}/login"


def build_dataset(n_legit: int = 1500, n_phishing: int = 1500) -> pd.DataFrame:
    records = []

    print(f"Generating {n_legit} legitimate URLs...")
    for _ in range(n_legit):
        url  = make_legit_url()
        feat = extract_features(url)
        feat['url']   = url
        feat['label'] = 0          # 0 = legitimate
        records.append(feat)

    print(f"Generating {n_phishing} phishing URLs...")
    for _ in range(n_phishing):
        url  = make_phishing_url()
        feat = extract_features(url)
        feat['url']   = url
        feat['label'] = 1          # 1 = phishing
        records.append(feat)

    df = pd.DataFrame(records).sample(frac=1, random_state=42).reset_index(drop=True)
    print(f"Dataset shape: {df.shape}")
    print(f"  Legitimate : {(df['label']==0).sum()}")
    print(f"  Phishing   : {(df['label']==1).sum()}")
    return df


if __name__ == '__main__':
    df = build_dataset()
    df.to_csv('data/phishing_dataset.csv', index=False)
    print("\nSaved → data/phishing_dataset.csv")
    print(df.head(5).to_string())
