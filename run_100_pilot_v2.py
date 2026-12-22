import pandas as pd
import requests
import trafilatura
import time
from pathlib import Path
from urllib.parse import urlparse
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

folder = Path("datasets/external/fakenewsnet")

df = pd.read_csv(
    folder / "fakenewsnet_deduplicated_metadata.csv"
)

sample = (
    df.groupby(["dataset", "label"], group_keys=False)
    .sample(n=25, random_state=123)
    .reset_index(drop=True)
)

# Configure session and retries
session = requests.Session()

retry_strategy = Retry(
    total=2,
    backoff_factor=1,
    status_forcelist=[429, 500, 502, 503, 504],
    allowed_methods=["GET"]
)

adapter = HTTPAdapter(max_retries=retry_strategy)
session.mount("http://", adapter)
session.mount("https://", adapter)

session.headers.update({
    "User-Agent": (
        "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
        "AppleWebKit/537.36 Chrome/120.0 Safari/537.36"
    ),
    "Accept": "text/html,application/xhtml+xml"
})

results = []

for i, row in sample.iterrows():

    url = str(row["news_url"]).strip()

    if not url.startswith(("http://", "https://")):
        url = "https://" + url

    print(f"\n[{i+1}/100] {url}", flush=True)

    status = "FAILED"
    error_message = ""
    article_text = ""
    final_url = ""
    http_status = None
    content_type = ""

    try:
        parsed = urlparse(url)

        if parsed.path.lower().endswith(
            (".xml", ".rss", ".atom")
        ):
            status = "NON_ARTICLE_URL"
            error_message = "URL appears to point to a feed or XML file."

        else:
            response = session.get(
                url,
                timeout=(10, 25),
                allow_redirects=True
            )

            final_url = response.url
            http_status = response.status_code
            content_type = response.headers.get(
                "Content-Type", ""
            )

            final_path = urlparse(final_url).path.lower()

            if final_path.endswith(
                (".xml", ".rss", ".atom")
            ):
                status = "NON_ARTICLE_URL"
                error_message = "Redirected to XML/feed page."

            elif not response.ok:
                status = "HTTP_ERROR"
                error_message = f"HTTP {response.status_code}"

            elif "html" not in content_type.lower():
                status = "NON_HTML"
                error_message = content_type

            else:
                html = response.text

                # First extraction attempt
                article_text = trafilatura.extract(
                    html,
                    url=final_url,
                    include_comments=False,
                    include_tables=False,
                    favor_precision=True
                ) or ""

                # Second extraction attempt
                if len(article_text.strip()) < 200:
                    article_text = trafilatura.extract(
                        html,
                        url=final_url,
                        include_comments=False,
                        include_tables=False,
                        favor_recall=True
                    ) or ""

                if len(article_text.strip()) >= 200:
                    status = "SUCCESS"
                elif article_text.strip():
                    status = "TOO_SHORT"
                else:
                    status = "NO_TEXT"

    except requests.exceptions.Timeout as e:
        status = "TIMEOUT"
        error_message = str(e)

    except requests.exceptions.RequestException as e:
        status = "REQUEST_ERROR"
        error_message = str(e)

    except Exception as e:
        status = "EXCEPTION"
        error_message = str(e)

    results.append({
        "dataset": row["dataset"],
        "label": row["label"],
        "title": row["title"],
        "url": url,
        "final_url": final_url,
        "http_status": http_status,
        "content_type": content_type,
        "status": status,
        "error_message": error_message,
        "text_length": len(article_text),
        "article_text": article_text
    })

    print(
        f"{status} | HTTP: {http_status} | "
        f"Characters: {len(article_text)}"
    )

    time.sleep(1)

output = pd.DataFrame(results)

output_path = folder / "article_extraction_100_pilot_v2.csv"

output.to_csv(output_path, index=False)

print("\n========== V2 FINAL SUMMARY ==========")
print(output["status"].value_counts())

print("\n========== BY DATASET ==========")
print(pd.crosstab(output["dataset"], output["status"]))

print("\n========== BY LABEL ==========")
print(pd.crosstab(output["label"], output["status"]))

print("\n========== FAILURE REASONS ==========")
print(
    output.loc[
        output["status"] != "SUCCESS",
        ["status", "error_message"]
    ].value_counts().head(20)
)

print("\nSaved:", output_path)
