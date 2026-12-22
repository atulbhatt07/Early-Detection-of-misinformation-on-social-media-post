
import requests
import streamlit as st

def search_fact_checks(query):
    api_key = st.secrets["GOOGLE_FACTCHECK_API_KEY"]

    url = (
        "https://factchecktools.googleapis.com/"
        "v1alpha1/claims:search"
    )

    params = {
        "query": query,
        "key": api_key,
        "pageSize": 5
    }

    try:
        response = requests.get(
            url, params=params, timeout=15
        )
        response.raise_for_status()
        return response.json().get("claims", [])

    except requests.RequestException as e:
        st.warning(f"Fact-check API error: {e}")
        return []


def search_related_news(query):
    api_key = st.secrets["GNEWS_API_KEY"]

    url = "https://gnews.io/api/v4/search"

    params = {
        "q": query,
        "lang": "en",
        "max": 5,
        "apikey": api_key
    }

    try:
        response = requests.get(
            url, params=params, timeout=15
        )
        response.raise_for_status()
        return response.json().get("articles", [])

    except requests.RequestException as e:
        st.warning(f"News API error: {e}")
        return []
