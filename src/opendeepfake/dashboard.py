"""Streamlit dashboard with competition pages. No mock results: every
page shows real registry/service state or an honest empty state."""
def main():
    import streamlit as st, tempfile, json, platform, sys
    from pathlib import Path
    from .service import analyze
    from .reporting import write_pdf
    from .registry import list_models
    from .common import VERSION
    st.set_page_config(page_title="OpenDeepfake Forensics",layout="wide")
    st.title("OpenDeepfake Forensics")
    st.caption("Probabilistic diagnostic evidence only - not definitive proof. "
               "DSP signals are diagnostic, not trained classifiers.")
    PAGES=["Overview","Image Analysis","Video Analysis","Audio Analysis",
        "Audio-Visual Analysis","Multimodal Analysis","Batch Analysis","Job History",
        "Forensic Reports","Model Registry","Dataset Management","Training and Fine-tuning",
        "Benchmark Results","Hardware and Resource Monitoring","Configuration","System Health"]
    page=st.sidebar.selectbox("Page",PAGES)
    if page=="Overview":
        st.metric("Version",VERSION); st.write(f"Python {sys.version.split()[0]} / {platform.system()}")
        st.write("Available models (honest status):")
        st.dataframe([{k:m.get(k) for k in ("name","modality","status","evidence_kind")}
                      for m in list_models()])
        st.info("Benchmark scope is limited to the subsampled audio evaluation in "
                "docs/competition/BENCHMARK_RESULTS.md; no image/video accuracy is claimed.")
    elif page=="Model Registry":
        for m in list_models():
            with st.expander(f"{m['name']} - {m['status']}"): st.json(m)
    elif page=="Training and Fine-tuning":
        st.write("Learned fusion is trained on in-repo synthetic fixtures only "
                 "(scripts/train_synthetic_fusion.py). Fine-tuning pretrained "
                 "architectures requires licensed datasets/checkpoints and a GPU; "
                 "see docs/models/training.md. No training is faked here.")
        ckpt=Path(__file__).resolve().parents[2]/"checkpoints"/"fusion_synthetic.json"
        if ckpt.is_file(): st.json(json.loads(ckpt.read_text()))
    elif page=="Benchmark Results":
        st.write("Upload a JSON file {scores:[...], labels:[...]} to compute metrics. "
                 "Results describe your supplied scores only.")
        up=st.file_uploader("Scores JSON",type=["json"])
        if up:
            try:
                data=json.loads(up.getvalue())
                from .evaluation import metrics, bootstrap_ci
                result=metrics(data["scores"],data["labels"])
                result["roc_auc_ci"]=bootstrap_ci(data["scores"],data["labels"])
                st.json(result)
            except Exception as e:
                st.error(f"Could not compute metrics: {type(e).__name__}: {e}. "
                         "Expected JSON {\"scores\":[...], \"labels\":[...]}.")
    elif page in ("Hardware and Resource Monitoring","System Health","Configuration"):
        from .hardware import discover
        from .providers import provider_status
        st.json({"hardware":discover(),"providers_advisory_only":provider_status()})
        st.info("Core analysis works with no provider key. Keys are never shown.")
    elif page=="Dataset Management":
        from .datasets import DATASETS
        st.json(DATASETS); st.info("Restricted datasets are never redistributed; see docs/datasets/.")
    elif page in ("Batch Analysis","Job History","Forensic Reports"):
        from .jobs import JobStore
        try: st.dataframe(JobStore().list(limit=50))
        except Exception as e: st.warning(f"Job store unavailable: {type(e).__name__}")
        st.info("Reports persist in the API job store (SQLite). Batch runs use the same "
                "service via CLI competition/analyze; no mock results.")
    else:
        kinds={"Image Analysis":["jpg","jpeg","png","webp"],
               "Multimodal Analysis":["jpg","jpeg","png","webp","mp4","mov","mkv","webm","wav","mp3","flac","m4a","ogg"],
               "Video Analysis":["mp4","mov","mkv","webm"],
               "Audio Analysis":["wav","mp3","flac","m4a","ogg"],
               "Audio-Visual Analysis":["mp4","mov","mkv","webm"]}
        up=st.file_uploader("Media file",type=kinds[page])
        if up and st.button("Analyze"):
            from .security import sanitize_filename, ValidationError
            with tempfile.TemporaryDirectory() as td:
                try:
                    p=Path(td)/sanitize_filename(up.name)
                except ValidationError as e:
                    st.error(f"Invalid filename: {e}"); return
                p.write_bytes(up.getvalue())
                try:
                    with st.spinner("Analyzing locally..."):
                        report=analyze(p,heatmap_dir=td)
                except Exception as e:
                    st.error(f"Analysis failed: {type(e).__name__}: {e}"); return
                d=report.to_dict()
                st.subheader(d["overall_assessment"]); st.json(d["fusion"])
                for name,m in d["modules"].items():
                    st.write(f"**{name}** score={m['score']} confidence={m['confidence']} "
                             f"evidence={m.get('evidence_kind')}")
                    st.json(m["evidence"])
                heatmap=Path(td)/"heatmap.png"
                if heatmap.is_file():
                    st.write("**Suspicious-region heatmap**"); st.image(str(heatmap))
                st.write("**Provenance**"); st.json(d["provenance"])
                st.download_button("Download JSON report",report.to_json(),"report.json")
                pdf=Path(td)/"report.pdf"; write_pdf(d,pdf)
                st.download_button("Download PDF report",pdf.read_bytes(),"report.pdf")
if __name__=="__main__":
    main()
