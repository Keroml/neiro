"""Общая тема приложений."""
import streamlit as st


def heading(title, description, number):
    st.set_page_config(page_title=title, layout="wide")
    st.title(title)
    if description:
        st.caption(description)