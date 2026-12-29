"""Streamlit dashboard (pip install .[dashboard]); uses the same service."""
def main():
    import streamlit as st, tempfile, json
    from pathlib import Path
    from .service import analyze
    from .reporting import write_pdf
    st.set_page_config(page_title="OpenDeepfake Forensics", layout="wide")
    st.title("OpenDeepfake Forensics")
    st.caption("Probabilistic evidence only - not definitive proof. Local processing by default.")
    up = st.file_uploader("Image, video or audio", type=["jpg","jpeg","png","webp","mp4","mov","mkv","webm","wav","mp3","flac","m4a","ogg"])
    if up and st.button("Analyze"):
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / up.name; p.write_bytes(up.getvalue())
            with st.spinner("Analyzing locally..."):
                report = analyze(p, heatmap_dir=td)
            d = report.to_dict()
            st.subheader(d["overall_assessment"])
            st.json(d["fusion"])
            for name, m in d["modules"].items():
                st.write(f"**{name}** score={m['score']} confidence={m['confidence']}")
                st.json(m["evidence"])
            st.write("**Provenance**"); st.json(d["provenance"])
            st.download_button("Download JSON report", report.to_json(), "report.json")
            pdf = Path(td) / "report.pdf"; write_pdf(d, pdf)
            st.download_button("Download PDF report", pdf.read_bytes(), "report.pdf")
if __name__ == "__main__":
    main()
