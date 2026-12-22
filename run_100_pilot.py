
import pandas as pd
import trafilatura
import time
from pathlib import Path

folder = Path("datasets/external/fakenewsnet")

df = pd.read_csv(
    folder / "fakenewsnet_deduplicated_metadata.csv"
)

sample = (
    df.groupby(["dataset", "label"], group_keys=False)
    .sample(n=25, random_state=123)
    .reset_index(drop=True)
)

results = []

for i, row in sample.iterrows():

    url = str(row["news_url"]).strip()

    if not url.startswith(("http://", "https://")):
        url = "https://" + url

    print(f"[{i+1}/100] {url}", flush=True)

    status = "FAILED"
    article_text = ""

    try:
        downloaded = trafilatura.fetch_url(url)

        if downloaded:
            article_text = trafilatura.extract(
                downloaded,
                include_comments=False,
                include_tables=False
            ) or ""

            if len(article_text.strip()) >= 200:
                status = "SUCCESS"
            elif article_text.strip():
                status = "TOO_SHORT"
            else:
                status = "NO_TEXT"

    except Exception as e:
        status = type(e).__name__

    results.append({
        "dataset": row["dataset"],
        "label": row["label"],
        "title": row["title"],
        "url": url,
        "status": status,
        "text_length": len(article_text),
        "article_text": article_text
    })

    print(status, "| Characters:", len(article_text))

    time.sleep(1)

output = pd.DataFrame(results)

output.to_csv(
    folder / "article_extraction_100_pilot.csv",
    index=False
)

print("\n========== FINAL SUMMARY ==========")
print(output["status"].value_counts())

print("\n========== BY DATASET ==========")
print(pd.crosstab(output["dataset"], output["status"]))

print("\n========== BY LABEL ==========")
print(pd.crosstab(output["label"], output["status"]))

print("\n========== AVERAGE TEXT LENGTH ==========")
print(
    output[output["status"] == "SUCCESS"]
    .groupby(["dataset", "label"])["text_length"]
    .mean()
)

print("\nSaved: article_extraction_100_pilot.csv")

