
import requests
import streamlit as st

st.title("TruthGuard AI - API Test")

API_KEY = st.secrets["GOOGLE_FACTCHECK_API_KEY"]

url = "https://factchecktools.googleapis.com/v1alpha1/claims:search"

params = {
    "query": "India economy",
    "key": API_KEY,
    "pageSize": 5
}

if st.button("Test Fact Check API"):
    try:
        response = requests.get(url, params=params, timeout=20)

        st.write("Status Code:", response.status_code)

        if response.status_code == 200:
            st.success("Google Fact Check API connected successfully!")

            claims = response.json().get("claims", [])

            if claims:
                for claim in claims:
                    st.write("Claim:", claim.get("text"))

                    for review in claim.get("claimReview", []):
                        st.write(
                            "Rating:",
                            review.get("textualRating")
                        )
                        st.write("Publisher:", review.get("publisher", {}).get("name"))
                        st.write("URL:", review.get("url"))
            else:
                st.info("API works, but no matching fact-checks were found.")

        else:
            st.error(response.text)

    except requests.RequestException as e:
        st.error(str(e))
