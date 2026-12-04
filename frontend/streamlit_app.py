"""Interface. Lance avec : streamlit run frontend/streamlit_app.py"""
import requests
import streamlit as st

API = "http://localhost:8000"
st.set_page_config(page_title="CareerPilot AI", page_icon="🧭")
st.title("🧭 CareerPilot AI")
st.caption("Les agents cherchent des sujets PFE, calculent le matching et écrivent une lettre. "
           "Le score est une estimation, pas une probabilité d'être recruté.")

if "out" not in st.session_state:
    st.session_state.out = None

file = st.file_uploader("Ton CV (PDF ou DOCX)", type=["pdf", "docx"])

if st.button("Lancer les agents", disabled=not file):
    with st.spinner("Les agents travaillent (1 à 5 min en local)..."):
        up = requests.post(f"{API}/upload-cv", files={"file": (file.name, file.getvalue())})
        r = requests.post(f"{API}/start", json={"cv_text": up.json()["cv_text"]}, timeout=900)
        st.session_state.out = r.json()

out = st.session_state.out
if out and "status" in out:
    if out["status"] == "waiting_review":
        st.subheader("Proposition des agents")
        st.markdown(out["proposal"])
        st.subheader("Ta validation")
        feedback = st.text_input("Si tu refuses, dis ce qu'il faut changer")
        a, b = st.columns(2)
        for col, label, decision in [(a, "✅ Accepter", "accept"), (b, "❌ Refuser et refaire", "reject")]:
            if col.button(label):
                with st.spinner("..."):
                    r = requests.post(f"{API}/review", json={
                        "thread_id": out["thread_id"], "decision": decision, "feedback": feedback,
                    }, timeout=900)
                    st.session_state.out = r.json()
                st.rerun()
    else:
        st.success("Terminé." if out.get("decision") == "accept" else "Terminé (limite de révisions atteinte).")
        st.markdown(out["final"])
elif out:
    st.error(out.get("detail", "Erreur"))
