import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import tempfile
import os
import re
from PIL import Image
from io import BytesIO

from ocr import get_invoice_data 

st.set_page_config(page_title="Invoice OCR",layout="wide")
st.title(" Invoice OCR & Analytics")

NUM_RE = r"(?:\d+[\d,]*\.?\d*)"  # matches 12, 12.50, 1,200.30

def try_parse_qty_price(text: str):
    if not text:
        return None, None
    s = text.lower()
    m = re.search(rf"(?P<q>{NUM_RE})\s*(?:pcs|pieces|units|qty|quantity)?\s*[x×*]\s*(?P<p>{NUM_RE})", s)
    if m:
        try:
            return float(m.group("q").replace(",", "")), float(m.group("p").replace(",", ""))
        except Exception:
            pass
    mq = re.search(rf"(?:qty|quantity)\s*[:\-]?\s*(?P<q>{NUM_RE})", s)
    mp = re.search(rf"(?:unit(?:\s*price)?|price)\s*[:\-]?\s*(?P<p>{NUM_RE})", s)
    if mq and mp:
        try:
            return float(mq.group("q").replace(",", "")), float(mp.group("p").replace(",", ""))
        except Exception:
            pass
    prices = re.findall(rf"(?<![a-z]){NUM_RE}(?![a-z])", s)
    prices = [p for p in prices if len(p.replace(",", "").split("." )[0]) <= 6]
    if len(prices) == 1:
        try:
            return 1.0, float(prices[0].replace(",", ""))
        except Exception:
            pass
    return None, None

def build_items_dataframe(items):
    rows = []
    for it in items or []:
        desc = it.get("description") if isinstance(it, dict) else getattr(it, "description", "")
        taxes = it.get("taxes") if isinstance(it, dict) else getattr(it, "taxes", None)
        qty = it.get("quantity") if isinstance(it, dict) else getattr(it, "quantity", None)
        unit_price = it.get("unit_price") or it.get("price") if isinstance(it, dict) else getattr(it, "unit_price", None) or getattr(it, "price", None)
        if qty is None or unit_price is None:
            q2, p2 = try_parse_qty_price(str(desc) or "")
            qty = qty if qty is not None else q2
            unit_price = unit_price if unit_price is not None else p2
        total = None
        if qty is not None and unit_price is not None:
            try:
                total = float(qty) * float(unit_price)
            except Exception:
                total = None
        rows.append({
            "Item": desc or "—",
            "Quantity": qty,
            "Unit Price": unit_price,
            "Total Cost": total,
            "Taxes": taxes,
        })
    df = pd.DataFrame(rows, columns=["Item", "Quantity", "Unit Price", "Total Cost", "Taxes"]) if rows else pd.DataFrame(columns=["Item", "Quantity", "Unit Price", "Total Cost", "Taxes"]) 
    if not df.empty and df["Total Cost"].notna().any():
        df = df.sort_values(by="Total Cost", ascending=False, na_position="last")
    return df

# File Upload

left, right = st.columns([1, 1])
uploaded = left.file_uploader("Upload invoice image (JPG/PNG)", type=["jpg", "jpeg", "png"]) 

if uploaded:
    image = Image.open(uploaded)
    left.image(image, caption="Uploaded Invoice", use_container_width=True)

    with tempfile.TemporaryDirectory() as tmpdir:
        ext = os.path.splitext(uploaded.name)[1].lower() or ".jpg"
        img_path = os.path.join(tmpdir, f"invoice{ext}")
        image.save(img_path)
        try:
            data = get_invoice_data(img_path)
        except Exception as e:
            st.error(f"Backend error: {e}")
            st.stop()
        if hasattr(data, "model_dump"):
            data = data.model_dump()
        elif hasattr(data, "dict"):
            data = data.dict()
        elif not isinstance(data, dict):
            st.warning("Unexpected backend output format; attempting to display raw.")
            st.write(data)
            st.stop()

        buyer = data.get("buyer_Name") or data.get("buyer") or data.get("customer")
        inv_date = data.get("invoice_date") or data.get("date")
        items = data.get("items", [])

        k1, k2, k3 = st.columns(3)
        k1.metric(" Buyer", buyer or "—")
        k2.metric(" Invoice Date", inv_date or "—")

        df = build_items_dataframe(items)
        numeric_total = None
        if not df.empty and df["Total Cost"].notna().any():
            numeric_total = float(df["Total Cost"].dropna().sum())
        k3.metric("Total cost", f"{numeric_total:,.2f}" if numeric_total is not None else "—")

        tab1, tab2= st.tabs([" Invoice Details", " Visualization"])

        with tab1:
            if df.empty:
                st.info("No items parsed. You can still use the raw descriptions from your backend schema.")
            st.dataframe(df, use_container_width=True)

        with tab2:
            if not df.empty and df["Total Cost"].notna().any():
                plot_df = df.dropna(subset=["Total Cost"]).copy()
                fig, ax = plt.subplots()
                ax.bar(plot_df["Item"], plot_df["Total Cost"])
                ax.set_xlabel("Item")
                ax.set_ylabel("Total Cost")
                ax.set_title("Cost per Item")
                plt.xticks(rotation=45, ha="right")
                st.pyplot(fig, use_container_width=True)
            else:
                st.warning("Could not determine per-item totals (quantity/unit price missing). Showing raw items only.")
else:
    with right:
        st.info("Upload a clear photo or scan of the invoice. Supported: JPG/PNG.")
        st.markdown("""
            - Make sure quantities and unit prices are visible.  
            - The app will try to infer quantity & unit price from the item description when not explicitly provided by the backend.  
            - Uses your provided backend function `get_invoice_data(img_path)` under the hood.
        """)
