"""
Feature Extractor for Phishing URL Detection
=============================================
Extracts 15 URL-based features used to classify URLs as phishing or legitimate.
All features are derived from the URL string itself — no live HTTP requests needed.
"""

import re
import math
from urllib.parse import urlparse


# ── Suspicious keywords commonly found in phishing URLs ──────────────────────
PHISHING_KEYWORDS = [
    'login', 'signin', 'verify', 'secure', 'account', 'update',
    'banking', 'confirm', 'password', 'credential', 'suspend',
    'paypal', 'amazon', 'apple', 'microsoft', 'google', 'facebook',
    'instagram', 'netflix', 'support', 'helpdesk', 'free', 'lucky',
    'winner', 'prize', 'click', 'urgent', 'alert', 'limited',
]

# ── Top legitimate TLDs (used as a negative signal for unusual TLDs) ──────────
COMMON_TLDS = {'.com', '.org', '.net', '.edu', '.gov', '.co', '.io'}


def get_entropy(text: str) -> float:
    """Shannon entropy — phishing domains are often randomly generated (high entropy)."""
    if not text:
        return 0.0
    freq = {c: text.count(c) / len(text) for c in set(text)}
    return -sum(p * math.log2(p) for p in freq.values())


def extract_features(url: str) -> dict:
    """
    Extract 15 features from a URL string.

    Parameters
    ----------
    url : str   Raw URL string (e.g. 'https://paypa1-secure.login.xyz/verify')

    Returns
    -------
    dict        Feature name → numeric value (all ints or floats)
    """
    # Ensure scheme is present so urlparse works correctly
    if not url.startswith(('http://', 'https://')):
        url = 'http://' + url

    parsed     = urlparse(url)
    domain     = parsed.netloc.lower()
    path       = parsed.path.lower()
    full_lower = url.lower()

    # 1. URL length — phishing URLs tend to be long to hide the real domain
    url_length = len(url)

    # 2. HTTPS — legitimate sites almost always use HTTPS
    has_https = 1 if parsed.scheme == 'https' else 0

    # 3. Number of dots — e.g. 'secure.paypal.login.attacker.com' has many dots
    num_dots = url.count('.')

    # 4. Number of hyphens — 'paypal-secure-login.com' is a red flag
    num_hyphens = domain.count('-')

    # 5. Number of slashes in path
    num_slashes = path.count('/')

    # 6. Suspicious keyword count
    keyword_count = sum(1 for kw in PHISHING_KEYWORDS if kw in full_lower)

    # 7. IP address used instead of domain name — 'http://192.168.1.1/login'
    has_ip = 1 if re.match(
        r'^\d{1,3}(\.\d{1,3}){3}(:\d+)?$', domain
    ) else 0

    # 8. '@' symbol in URL — tricks the browser; everything before @ is ignored
    has_at_symbol = 1 if '@' in url else 0

    # 9. Double slash in path — '//' can redirect to another domain
    has_double_slash = 1 if '//' in path else 0

    # 10. Subdomain depth — 'a.b.c.d.attacker.com' has 4 subdomains
    parts = domain.split('.')
    subdomain_count = max(0, len(parts) - 2)

    # 11. Domain length — legitimate domains are usually short
    domain_length = len(domain)

    # 12. Path length
    path_length = len(path)

    # 13. Number of query parameters — many params can indicate tracking/redirect
    query_params = len(parsed.query.split('&')) if parsed.query else 0

    # 14. Domain entropy — randomly generated domains have high entropy
    root_domain = parts[-2] if len(parts) >= 2 else domain
    domain_entropy = round(get_entropy(root_domain), 4)

    # 15. Unusual TLD — '.xyz', '.top', '.tk' are common in phishing
    tld = '.' + parts[-1] if parts else ''
    unusual_tld = 0 if tld in COMMON_TLDS else 1

    return {
        'url_length':       url_length,
        'has_https':        has_https,
        'num_dots':         num_dots,
        'num_hyphens':      num_hyphens,
        'num_slashes':      num_slashes,
        'keyword_count':    keyword_count,
        'has_ip':           has_ip,
        'has_at_symbol':    has_at_symbol,
        'has_double_slash': has_double_slash,
        'subdomain_count':  subdomain_count,
        'domain_length':    domain_length,
        'path_length':      path_length,
        'query_params':     query_params,
        'domain_entropy':   domain_entropy,
        'unusual_tld':      unusual_tld,
    }


def features_to_list(url: str) -> list:
    """Return feature values as an ordered list (for model input)."""
    return list(extract_features(url).values())


# ── Quick test ────────────────────────────────────────────────────────────────
if __name__ == '__main__':
    test_urls = [
        'https://www.google.com',
        'http://192.168.1.1/login/verify?user=admin&pass=1234',
        'https://paypa1-secure-login.verify-account.xyz/update/credentials',
        'https://github.com/openai/gpt-4',
    ]
    print(f"{'Feature':<20} {'Google':>10} {'IP-login':>10} {'Phishing':>10} {'GitHub':>10}")
    print("-" * 62)
    feats = [extract_features(u) for u in test_urls]
    for key in feats[0]:
        row = [f.get(key, 0) for f in feats]
        print(f"{key:<20} {row[0]:>10} {row[1]:>10} {row[2]:>10} {row[3]:>10}")
